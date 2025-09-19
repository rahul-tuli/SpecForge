# Online Training Pathway

## Overview

Online training performs live inference with the target model during training, extracting hidden states in real-time. This approach provides the most up-to-date target model behavior but requires more computational resources.

## Architecture Diagram

```mermaid
graph TD
    A[Input Data JSON] --> B[Data Loading &<br/>Preprocessing<br/><em>build_eagle3_dataset</em><br/>specforge/data/preprocessing.py:157]

    B --> C[Target Model<br/>Forward Pass<br/><em>AutoModelForCausalLM</em><br/>scripts/train_eagle3_online.py:277]

    C --> D[Hidden States<br/>Extraction<br/>3 aux layers<br/><em>_prepare_data</em><br/>specforge/core/eagle3.py:72-147]

    D --> E[Hidden States<br/>Projection<br/>3*D → D<br/><em>project_hidden_states</em><br/>specforge/modeling/draft/base.py:53]

    E --> F[Test-Time Training<br/>TTT Loop 7 iterations<br/><em>TTT Loop</em><br/>specforge/core/eagle3.py:232-285]

    F --> G[Loss Computation<br/>& Backpropagation<br/><em>LogSoftmaxLoss</em><br/>specforge/core/loss.py]

    style A fill:#e3f2fd
    style C fill:#e8f5e8
    style D fill:#fff3e0
    style F fill:#fce4ec
    style G fill:#f3e5f5
```

## Key Components

### 1. Entry Point
**File**: `scripts/train_eagle3_online.py`

Main function flow:
1. **Argument Parsing** (`parse_args()` - line 46)
2. **Distributed Setup** (`init_distributed()` - line 204)
3. **Model Loading** (lines 245-285)
4. **Data Preparation** (lines 314-362)
5. **Training Loop** (lines 471-582)

### 2. Target Model Setup

```python
# scripts/train_eagle3_online.py:245-285
if args.tp_size > 1:
    # Distributed target model for tensor parallelism
    target_model = AutoDistributedTargetModel.from_pretrained(...)
else:
    # Single GPU target model
    target_model = AutoModelForCausalLM.from_pretrained(...)

# Freeze target model parameters
for p in target_model.parameters():
    p.requires_grad = False
```

### 3. Draft Model Initialization

**Configuration**: `AutoDraftModelConfig` (auto-generated or provided)
**Implementation**: `AutoEagle3DraftModel`

```python
# scripts/train_eagle3_online.py:292-312
if draft_model_last_checkpoint:
    # Resume from checkpoint
    draft_model = AutoEagle3DraftModel.from_pretrained(checkpoint_path)
else:
    # Create new model from config
    draft_model = AutoEagle3DraftModel.from_config(draft_model_config)

# Load embeddings from target model
draft_model.load_embedding(args.target_model_path, embedding_key=args.embedding_key)
draft_model.freeze_embedding()
```

### 4. Hidden States Extraction

**Function**: `_prepare_data()` in `specforge/core/eagle3.py:72-147`

This is the core of online training - extracting hidden states from the target model:

```python
def _prepare_data(self, input_ids, attention_mask, loss_mask, device=None):
    # Forward pass through target model
    outputs = self.target_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,  # Critical: enables hidden state extraction
        use_cache=False,
    )

    # Extract 3 auxiliary layers
    aux_layer_ids = [1, num_layers // 2, num_layers - 4]  # Default layers
    hidden_states0 = outputs.hidden_states[aux_layer_ids[0] + 1]  # +1 for embedding offset
    hidden_states1 = outputs.hidden_states[aux_layer_ids[1] + 1]
    hidden_states2 = outputs.hidden_states[aux_layer_ids[2] + 1]

    # Concatenate hidden states: [B, S, D] → [B, S, 3*D]
    hidden_states = torch.cat((hidden_states0, hidden_states1, hidden_states2), dim=-1)

    return hidden_states, target_logits, loss_mask, input_ids
```

### 5. Test-Time Training Loop

**Function**: `forward()` in `OnlineEagle3Model` (`specforge/core/eagle3.py:149-285`)

The TTT loop runs for `length` iterations (default 7), refining predictions:

```python
for idx in range(self.length):  # TTT iterations
    # 1. Embed input tokens
    inputs_embeds = self.draft_model.embed_input_ids(input_ids)

    # 2. Run draft model backbone
    hidden_states_out = self.draft_model.backbone(
        input_embeds=inputs_embeds,
        hidden_states=hidden_states,  # From target model
        cache_hidden=cache_hidden,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=True,
    )

    # 3. Update hidden states for next iteration
    hidden_states = hidden_states_out

    # 4. Compute logits
    logits = self.draft_model.compute_logits(hidden_states)

    # 5. Calculate accuracy metrics
    acces.append(_compute_metric_acc(logits, target_p, position_mask, loss_mask))

    # 6. Calculate loss (in-place modifies logits!)
    loss = LogSoftmaxLoss.apply(logits, target_p, position_mask)
    plosses.append(loss)

    # 7. Prepare for next iteration (padding, mask updates)
    if not is_last:
        input_ids = padding(input_ids, left=False)
        # Update attention mask for causal relationships
```

## Training Configuration

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ttt_length` | 7 | Number of TTT iterations |
| `learning_rate` | 1e-4 | Optimizer learning rate |
| `max_length` | 2048 | Maximum sequence length |
| `draft_global_batch_size` | 8 | Global batch size for draft model |
| `attention_backend` | flex_attention | Attention implementation |

### Loss Function

**Weighted Loss**: Different TTT steps have different weights
```python
# specforge/core/eagle3.py:525-530
ploss_weight = [0.8**i for i in range(len(plosses))]  # Exponential decay
weighted_loss = sum([ploss_weight[i] * plosses[i] for i in range(len(plosses))])
```

## Data Processing

### Dataset Building
**Function**: `build_eagle3_dataset()` in `specforge/data/preprocessing.py:157`

1. **Load JSON data**: Conversations in chat format
2. **Apply chat template**: Format conversations (llama3, etc.)
3. **Tokenization**: Convert text to token IDs
4. **Loss mask creation**: Identify assistant response spans
5. **Caching**: Cache processed datasets for efficiency

### Vocabulary Mapping
**Function**: `generate_vocab_mapping_file()` in `specforge/data/utils.py`

Creates mapping between target vocabulary and draft vocabulary for efficient training.

## Training Loop Structure

```python
# Main training loop: scripts/train_eagle3_online.py:471-582
for epoch in range(start_epoch, args.num_epochs):
    for data in progress_bar:
        # Forward pass through Eagle3 model
        plosses, _, acces = eagle3_model(
            input_ids=data["input_ids"].cuda(),
            attention_mask=data["attention_mask"].cuda(),
            loss_mask=data["loss_mask"].cuda(),
        )

        # Weighted loss calculation
        ploss = sum([weight[i] * plosses[i] for i in range(len(plosses))])
        ploss.backward()

        # Gradient accumulation and optimization
        if batch_index % args.draft_accumulation_steps == 0:
            optimizer.step()

        # Logging and metrics
        if global_step % args.log_steps == 0:
            tracker.log(log_dict, step=global_step)
```

## Advantages of Online Training

1. **Real-time adaptation**: Uses current target model state
2. **No preprocessing overhead**: No need to pre-compute hidden states
3. **Dynamic behavior**: Can adapt to different target models

## Disadvantages of Online Training

1. **High memory usage**: Both target and draft models in memory
2. **Slower training**: Live inference adds latency
3. **GPU requirements**: Needs sufficient GPU memory for both models

## Performance Optimizations

1. **FSDP**: Shards draft model across GPUs while keeping target model separate
2. **Gradient accumulation**: Reduces memory pressure with smaller micro-batches
3. **Mixed precision**: Uses bfloat16 for memory efficiency
4. **Attention backends**: Supports both SDPA and FlexAttention

## Next Steps

- **Implementation Details**: See [Model Components](./05_model_components.md)
- **Training Algorithms**: See [Training Algorithms](./06_training_algorithms.md)
- **Code Navigation**: See [Code Navigation Guide](./07_code_navigation.md)