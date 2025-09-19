# Offline Training Pathway

## Overview

Offline training uses pre-computed hidden states from the target model, enabling faster training with lower memory requirements. Hidden states are generated once using `prepare_hidden_states.py` and then reused for multiple training runs.

## Architecture Diagram

```mermaid
graph TD
    subgraph "Phase 1: Preprocessing"
        A[Input Data JSON] --> C[Hidden States Generation<br/>One-time preprocessing<br/><em>prepare_hidden_states.py</em><br/>scripts/prepare_hidden_states.py]
        B[Target Model<br/>For Preprocessing] --> C
        C --> D[Pre-computed<br/>Hidden States<br/>+ Target Logits<br/>Stored as .pt files]
    end

    subgraph "Phase 2: Training"
        D --> E[Training Data<br/>Loading<br/><em>build_offline_eagle3_dataset</em><br/>specforge/data/preprocessing.py:638]

        E --> F[Target Head<br/>Processing<br/><em>TargetHead lightweight</em><br/>specforge/modeling/target/target_head.py]

        F --> G[Hidden States<br/>Projection<br/>3*D → D<br/><em>project_hidden_states</em>]

        G --> H[Test-Time Training<br/>TTT Loop 7 iterations<br/><em>TTT Loop</em><br/>specforge/core/eagle3.py:397-440]

        H --> I[Loss Computation<br/>& Backpropagation<br/><em>LogSoftmaxLoss</em><br/>specforge/core/loss.py]
    end

    style A fill:#e3f2fd
    style B fill:#e8f5e8
    style C fill:#fff3e0
    style D fill:#f0f4c3
    style F fill:#e1bee7
    style H fill:#fce4ec
    style I fill:#f3e5f5
```

## Two-Phase Process

### Phase 1: Hidden States Generation
**Script**: `scripts/prepare_hidden_states.py`

This phase runs once to extract and cache hidden states from the target model:

```python
# Key components in prepare_hidden_states.py:70-100
class SglangHiddenStatesGenerator:
    def __init__(self, args, tp_rank: int):
        # Load target model with SGLang backend
        self.model_runner, _ = load_model(self.server_args, self.port_args, tp_rank)

        # Wrap logits processors to capture hidden states
        wrap_logits_processors_in_module(self.model_runner.model)
```

The generation process:
1. **Load target model** with SGLang optimizations
2. **Process input sequences** through the model
3. **Extract hidden states** from auxiliary layers
4. **Save to disk** as `.pt` files for reuse

### Phase 2: Training with Cached States
**Script**: `scripts/train_eagle3_offline.py`

Uses the pre-computed hidden states for efficient training.

## Key Differences from Online Training

| Component | Online Training | Offline Training |
|-----------|----------------|------------------|
| **Target Model** | Full model in memory | Target head only |
| **Hidden States** | Computed on-the-fly | Pre-computed and cached |
| **Memory Usage** | High | Low |
| **Training Speed** | Slower | Faster |
| **Data Input** | `input_ids`, `attention_mask` | `hidden_states`, `target` |

## Key Components

### 1. Entry Point
**File**: `scripts/train_eagle3_offline.py`

Main differences from online training:
```python
# Line 218-226: Target Head instead of full model
target_head = TargetHead(args.target_model_path)
target_head.load_weights(
    model_path=args.target_model_path,
    lm_head_key=args.lm_head_key,
    cache_dir=args.cache_dir,
)
target_head.freeze_weights()
```

### 2. Target Head Architecture
**File**: `specforge/modeling/target/target_head.py`

A lightweight component that processes pre-computed hidden states:

```python
class TargetHead(nn.Module):
    def __init__(self, target_model_path):
        # Only loads the language modeling head, not full model

    def load_weights(self, model_path, lm_head_key="lm_head.weight", cache_dir=None):
        # Loads only the final linear layer weights

    def forward(self, hidden_states):
        # Converts hidden states to logits
        return self.lm_head(hidden_states)
```

### 3. Offline Dataset Loading
**Function**: `build_offline_eagle3_dataset()` in `specforge/data/preprocessing.py:638`

Loads pre-computed data instead of processing raw text:

```python
def build_offline_eagle3_dataset(
    hidden_states_path: str,
    max_length: int,
) -> Dataset:
    # Load pre-computed hidden states and targets
    data = torch.load(hidden_states_path, map_location="cpu", weights_only=False)

    # Expected data format:
    # {
    #   "input_ids": tensor,        # [N, seq_len]
    #   "attention_mask": tensor,   # [N, seq_len]
    #   "loss_mask": tensor,        # [N, seq_len]
    #   "hidden_state": tensor,     # [N, seq_len, 3*hidden_size]
    #   "target": tensor            # [N, seq_len, hidden_size]
    # }
```

### 4. Offline Training Forward Pass
**Function**: `forward()` in `OfflineEagle3Model` (`specforge/core/eagle3.py:309-440`)

Key differences from online training:

```python
def forward(self, input_ids, attention_mask, loss_mask, target, hidden_states, ...):
    # Process target through lightweight head
    target = self.target_head(target)  # Instead of full target model inference

    # Rest of TTT loop is identical to online training
    for idx in range(self.length):
        # 1. Project hidden states
        hidden_states = self.draft_model.project_hidden_states(hidden_states)

        # 2. Embed input tokens
        inputs_embeds = self.draft_model.embed_input_ids(input_ids)

        # 3. Run draft model backbone
        hidden_states_out = self.draft_model.backbone(...)

        # 4. Compute logits and losses (same as online)
        logits = self.draft_model.compute_logits(hidden_states)
        loss = LogSoftmaxLoss.apply(logits, target_p, position_mask)
```

## Hidden States Generation Process

### SGLang Integration
The hidden states generation uses SGLang for optimal performance:

```python
# prepare_hidden_states.py:18-35
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch

# Enable hidden states capture
server_args.enable_return_hidden_states = True
```

### Custom Logits Processor
**Class**: `LogitsProcessorForEAGLE3` in `prepare_hidden_states.py:42-60`

Wraps SGLang's logits processor to capture hidden states during inference:

```python
class LogitsProcessorForEAGLE3(torch.nn.Module):
    def forward(self, input_ids, hidden_states, lm_head, logits_metadata, aux_hidden_states=None):
        ret = self.logits_processor.forward(...)
        ret.last_hidden_states = hidden_states  # Capture hidden states
        return ret
```

### Auxiliary Layers Configuration
**Code**: `prepare_hidden_states.py:95-108`

```python
# Auto-configure auxiliary layers if not specified
if args.enable_aux_hidden_states and args.aux_hidden_states_layers is None:
    num_layers = config.num_hidden_layers
    # Default Eagle3 auxiliary layers
    aux_layers = [1, num_layers // 2, num_layers - 4]
```

## Training Configuration

### Key Parameters (Offline-Specific)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `train_hidden_states_path` | Required | Path to pre-computed hidden states |
| `eval_hidden_states_path` | Optional | Path to eval hidden states |
| `draft_attention_backend` | flex_attention | Attention implementation |

### Memory Optimization
Offline training uses significantly less memory:

```python
# FSDP configuration for offline training
eagle3_model = FSDP(
    eagle3_model,
    use_orig_params=True,
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,      # Higher precision for reductions
        keep_low_precision_grads=False,  # Better numerical stability
    ),
    sharding_strategy=ShardingStrategy.NO_SHARD,  # No sharding needed for smaller models
    ignored_modules=[],  # No target model to ignore
    process_group=get_dp_group(),
)
```

## Workflow Example

### Step 1: Generate Hidden States
```bash
python scripts/prepare_hidden_states.py \
    --model-path /path/to/target/model \
    --input-path /path/to/train_data.json \
    --output-path /path/to/hidden_states.pt \
    --max-length 2048 \
    --batch-size 4
```

### Step 2: Train with Cached States
```bash
python scripts/train_eagle3_offline.py \
    --target-model-path /path/to/target/model \
    --train-data-path /path/to/train_data.json \
    --train-hidden-states-path /path/to/hidden_states.pt \
    --output-dir /path/to/output \
    --num-epochs 10 \
    --draft-global-batch-size 16
```

## Advantages of Offline Training

1. **Lower memory usage**: No full target model in memory during training
2. **Faster training**: No live inference overhead
3. **Reproducible**: Same hidden states used across runs
4. **Scalable**: Can generate hidden states once, train multiple times
5. **Cost-effective**: Reduced GPU memory requirements

## Disadvantages of Offline Training

1. **Preprocessing overhead**: Must generate hidden states first
2. **Storage requirements**: Hidden states files can be large
3. **Less flexible**: Fixed hidden states, can't adapt target model
4. **Two-step process**: More complex workflow

## Performance Characteristics

| Metric | Online Training | Offline Training |
|--------|----------------|------------------|
| **GPU Memory** | High (target + draft) | Low (draft only) |
| **Training Speed** | Slower | Faster |
| **Preprocessing** | None | Required |
| **Storage** | Low | High (cached states) |
| **Flexibility** | High | Medium |

## Next Steps

- **Data Processing**: See [Data Processing Pipeline](./04_data_processing.md)
- **Model Components**: See [Model Components](./05_model_components.md)
- **Training Algorithms**: See [Training Algorithms](./06_training_algorithms.md)