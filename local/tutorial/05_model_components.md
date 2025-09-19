# Model Components

## Overview

SpecForge's model architecture consists of several key components: the Target Model (or Target Head), the Eagle3 Draft Model, and various supporting layers. This document provides detailed analysis of each component's implementation and purpose.

## Architecture Diagram

```mermaid
graph TB
    subgraph "Target Model Components"
        TM[Target Model<br/>Full LLM]
        TH[Target Head<br/>Lightweight]

        TM -->|Extract| HS[Hidden States<br/>3 Auxiliary Layers]
        TH -->|Process| PHS[Pre-computed<br/>Hidden States]
    end

    subgraph "Eagle3 Draft Model"
        EM[Embedding Layer<br/>Frozen from Target]
        PR[Projection Layer<br/>3*D → D]
        BB[Model Backbone<br/>Transformer Layers]
        LH[LM Head<br/>Vocab Prediction]

        HS --> PR
        PHS --> PR
        EM --> BB
        PR --> BB
        BB --> LH
    end

    subgraph "Training Orchestration"
        OM[OnlineEagle3Model]
        OF[OfflineEagle3Model]

        TM -.-> OM
        TH -.-> OF
        EM -.-> OM
        EM -.-> OF
    end

    style TM fill:#e3f2fd
    style TH fill:#e8f5e8
    style EM fill:#fff3e0
    style BB fill:#fce4ec
    style OM fill:#f3e5f5
    style OF fill:#e1f5fe
```

## Target Model Components

### 1. Full Target Model (Online Training)

**Usage**: Online training pathway
**Location**: `scripts/train_eagle3_online.py:245-285`

#### Standard Model Loading
```python
# Single GPU
target_model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=args.target_model_path,
    torch_dtype=torch.bfloat16,
    cache_dir=args.cache_dir,
).eval().cuda()

# Freeze all parameters
for p in target_model.parameters():
    p.requires_grad = False
```

#### Distributed Model Loading
```python
# Tensor Parallel (multiple GPUs)
if args.tp_size > 1:
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model_path,
        tp_plan="auto",                    # Automatic tensor parallelism
        tp_size=args.tp_size,
        torch_dtype=torch.bfloat16,
        device_mesh=get_tp_device_mesh(),  # GPU device mesh
    ).eval()
```

#### Vision-Language Model Support
```python
# Qwen2.5-VL models
if args.is_vlm and draft_model_config.target_model_type == "qwen2_5_vl":
    from transformers import Qwen2_5_VLForConditionalGeneration

    target_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path=args.target_model_path,
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
```

### 2. Target Head (Offline Training)

**Usage**: Offline training pathway
**Location**: `specforge/modeling/target/target_head.py`

#### Implementation
```python
class TargetHead(nn.Module):
    def __init__(self, target_model_path: str):
        super().__init__()
        self.target_model_path = target_model_path
        self.lm_head = None

    def load_weights(self, model_path: str, lm_head_key: str = "lm_head.weight", cache_dir: Optional[str] = None):
        """Load only the language modeling head weights."""
        # Load model config to get dimensions
        config = AutoConfig.from_pretrained(model_path, cache_dir=cache_dir)

        if hasattr(config, 'hidden_size'):
            hidden_size = config.hidden_size
            vocab_size = config.vocab_size
        elif hasattr(config, 'text_config'):  # VLM models
            hidden_size = config.text_config.hidden_size
            vocab_size = config.text_config.vocab_size

        # Create linear layer
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16)

        # Load weights from checkpoint
        # Implementation handles both safetensors and pytorch formats
        with safe_open(weight_file, framework="pt") as f:
            lm_head_weight = f.get_tensor(lm_head_key)
        self.lm_head.weight.data = lm_head_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Convert hidden states to logits."""
        return self.lm_head(hidden_states)
```

## Eagle3 Draft Model

### 1. Base Architecture

**Location**: `specforge/modeling/draft/base.py:39`

#### Abstract Base Class
```python
class Eagle3DraftModel(PreTrainedModel, ABC):
    """Base class for Eagle3 draft model implementation."""

    @abstractmethod
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed the input token IDs."""
        pass

    @abstractmethod
    def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project concatenated hidden states: 3*D → D."""
        pass

    @abstractmethod
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute output logits from hidden states."""
        pass

    @abstractmethod
    def backbone(self, input_embeds, hidden_states, cache_hidden, attention_mask, position_ids, past_key_values, use_cache):
        """Run the transformer backbone."""
        pass
```

#### Common Methods
```python
def prepare_decoder_attention_mask(self, attention_mask, hidden_states, batch_size, seq_length, past_key_values_length):
    """Prepare causal attention mask for decoder."""
    # Create causal mask
    combined_attention_mask = None
    if seq_length > 1:
        combined_attention_mask = _make_causal_mask(
            (batch_size, seq_length),
            hidden_states.dtype,
            device=hidden_states.device,
            past_key_values_length=past_key_values_length,
        )

    # Combine with input attention mask
    if attention_mask is not None:
        expanded_attn_mask = _expand_mask(attention_mask, hidden_states.dtype, tgt_len=seq_length)
        combined_attention_mask = expanded_attn_mask + combined_attention_mask

    return combined_attention_mask
```

### 2. Llama3 Implementation

**Location**: `specforge/modeling/draft/llama3_eagle.py`

#### Core Components
```python
class LlamaForCausalLMEagle3(Eagle3DraftModel):
    def __init__(self, config):
        super().__init__(config)

        # Embedding layer (loaded from target model)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)

        # Hidden state projection (3*D → D)
        self.eagle_encoder = nn.Linear(
            config.eagle_config["eagle_hidden_size_layer_projection"],  # 3 * hidden_size
            config.hidden_size,
            bias=False
        )

        # Transformer backbone
        self.model = LlamaModel(config)

        # Output head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Vocabulary mapping (target → draft)
        self.register_buffer("t2d", torch.full((config.vocab_size,), -1, dtype=torch.long))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed input token IDs."""
        return self.embed_tokens(input_ids)

    def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project concatenated hidden states from 3*D to D."""
        return self.eagle_encoder(hidden_states)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute output logits."""
        return self.lm_head(hidden_states)

    def backbone(self, input_embeds, hidden_states, cache_hidden, attention_mask, position_ids, past_key_values, use_cache):
        """Run the Llama transformer backbone."""
        # Concatenate input embeddings and projected hidden states
        inputs_embeds = torch.cat([input_embeds, hidden_states], dim=-1)

        # Forward through transformer
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        return outputs.last_hidden_state
```

### 3. Configuration System

**Location**: `specforge/modeling/auto.py`

#### Draft Model Configuration
```python
@dataclass
class Eagle3DraftModelConfig:
    """Configuration for Eagle3 draft model."""

    # Model architecture
    target_model_type: str                    # e.g., "llama", "qwen2_5_vl"
    hidden_size: int                          # Hidden dimension
    num_hidden_layers: int                    # Number of transformer layers
    vocab_size: int                           # Target vocabulary size
    draft_vocab_size: int                     # Draft vocabulary size (smaller)

    # Eagle3-specific config
    eagle_config: dict = field(default_factory=dict)

    @classmethod
    def from_file(cls, config_path: str):
        """Load configuration from JSON file."""
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
```

#### Auto Model Factory
```python
class AutoEagle3DraftModel:
    """Factory for creating Eagle3 draft models."""

    _model_mapping = {
        "llama": LlamaForCausalLMEagle3,
        "qwen2_5_vl": Qwen2VLForCausalLMEagle3,
    }

    @classmethod
    def from_config(cls, config: Eagle3DraftModelConfig, attention_backend: str = "sdpa"):
        """Create model from configuration."""
        model_class = cls._model_mapping[config.target_model_type]
        return model_class(config, attention_backend=attention_backend)

    @classmethod
    def from_pretrained(cls, model_path: str, attention_backend: str = "sdpa"):
        """Load model from checkpoint."""
        config = Eagle3DraftModelConfig.from_file(os.path.join(model_path, "config.json"))
        model = cls.from_config(config, attention_backend)
        model.load_state_dict(torch.load(os.path.join(model_path, "pytorch_model.bin")))
        return model
```

## Attention Backends

### 1. SDPA (Scaled Dot-Product Attention)
Default PyTorch implementation with good compatibility.

### 2. FlexAttention
Optimized attention implementation for Eagle3:

**Location**: `specforge/modeling/draft/flex_attention.py`

```python
def eagle3_mask_fn(batch_idx, head_idx, seq_idx, kv_idx):
    """Custom attention mask for Eagle3 TTT."""
    # Implementation of causal mask with TTT-specific constraints
    return seq_idx >= kv_idx

# Register flex attention variant
flex_attention_eagle3 = flex_attention(
    score_mod=None,
    block_mask=create_block_mask(eagle3_mask_fn, ...)
)
```

## Model Utilities

### 1. Embedding Management

#### Loading Target Embeddings
```python
def load_embedding(self, target_model_path: str, embedding_key: str = "model.embed_tokens.weight"):
    """Load embedding weights from target model."""
    # Handle various checkpoint formats (safetensors, pytorch)
    embedding_weight = load_weight_from_checkpoint(target_model_path, embedding_key)
    self.embed_tokens.weight.data = embedding_weight

def freeze_embedding(self):
    """Freeze embedding layer parameters."""
    for param in self.embed_tokens.parameters():
        param.requires_grad = False
```

#### Vocabulary Mapping
```python
def load_vocab_mapping(self, vocab_mapping_path: str):
    """Load target-to-draft vocabulary mapping."""
    mapping_data = torch.load(vocab_mapping_path, map_location="cpu", weights_only=False)
    self.t2d.data = mapping_data["t2d"]
```

### 2. Weight Management

#### Model Saving
```python
def save_pretrained(self, save_directory: str, state_dict: Optional[dict] = None):
    """Save model configuration and weights."""
    # Save configuration
    config_path = os.path.join(save_directory, "config.json")
    with open(config_path, 'w') as f:
        json.dump(self.config.to_dict(), f, indent=2)

    # Save model weights
    if state_dict is None:
        state_dict = self.state_dict()

    weights_path = os.path.join(save_directory, "pytorch_model.bin")
    torch.save(state_dict, weights_path)
```

## Performance Optimizations

### 1. Memory Efficiency
- **Mixed Precision**: Uses bfloat16 throughout
- **Gradient Checkpointing**: Reduces memory during backprop
- **FSDP Integration**: Shards large models across GPUs

### 2. Computation Efficiency
- **Attention Backends**: Multiple implementations for different hardware
- **Cache Management**: Efficient KV cache handling during TTT
- **Tensor Parallelism**: Distributes computation across GPUs

## Integration with Training

### 1. FSDP Configuration
```python
# Wrap Eagle3 model with FSDP
eagle3_model = FSDP(
    eagle3_model,
    use_orig_params=True,
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    ),
    sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
    ignored_modules=[target_model],  # Don't shard target model
    process_group=get_dp_group(),
)
```

### 2. Optimizer Integration
```python
# Only optimize draft model parameters
optimizer = BF16Optimizer(
    draft_model,  # Only draft model parameters
    lr=args.learning_rate,
    max_grad_norm=args.max_grad_norm,
    warmup_ratio=args.warmup_ratio,
    total_steps=args.total_steps,
)
```

## Next Steps

- **Training Algorithms**: See [Training Algorithms](./06_training_algorithms.md)
- **Code Navigation**: See [Code Navigation Guide](./07_code_navigation.md)