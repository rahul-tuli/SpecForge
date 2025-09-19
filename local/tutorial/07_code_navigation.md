# Code Navigation Guide

## Overview

This guide provides a comprehensive file-by-file walkthrough of the SpecForge codebase with specific line references, helping you navigate and understand the implementation details of both online and offline training pathways.

## Repository Structure Map

```mermaid
graph TD
    A[SpecForge Root] --> B[scripts/]
    A --> C[specforge/]
    A --> D[configs/]
    A --> E[examples/]
    A --> F[benchmarks/]

    B --> B1[train_eagle3_online.py]
    B --> B2[train_eagle3_offline.py]
    B --> B3[prepare_hidden_states.py]
    B --> B4[prepare_data.py]

    C --> C1[core/]
    C --> C2[modeling/]
    C --> C3[data/]
    C --> C4[distributed.py]
    C --> C5[optimizer.py]
    C --> C6[tracker.py]

    C1 --> C1A[eagle3.py]
    C1 --> C1B[loss.py]

    C2 --> C2A[draft/]
    C2 --> C2B[target/]
    C2 --> C2C[auto.py]

    C3 --> C3A[preprocessing.py]
    C3 --> C3B[template.py]
    C3 --> C3C[utils.py]

    style B1 fill:#e3f2fd
    style B2 fill:#e8f5e8
    style C1A fill:#fff3e0
    style C2A fill:#fce4ec
    style C3A fill:#f3e5f5
```

## Entry Points

### 1. Online Training Script
**File**: `scripts/train_eagle3_online.py` (677 lines)

#### Key Functions and Line References

**Main Execution Flow**:
```python
# Line 200-676: main() function
def main():
    # Lines 202-216: Initialization and distributed setup
    parser, args = parse_args()
    set_seed(args.seed)
    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)

    # Lines 218-224: Tracker validation and setup
    tracker_class = get_tracker_class(args.report_to)
    tracker = create_tracker(args, args.output_dir)

    # Lines 226-242: Draft model configuration handling
    if args.draft_model_config is None:
        auto_config_path = create_draft_config_from_target(...)
        draft_model_config = AutoDraftModelConfig.from_file(auto_config_path)

    # Lines 244-289: Target model loading (distributed vs single GPU)
    if args.tp_size > 1:
        target_model = AutoDistributedTargetModel.from_pretrained(...)
    else:
        target_model = AutoModelForCausalLM.from_pretrained(...)

    # Lines 292-312: Draft model initialization
    if draft_model_last_checkpoint:
        draft_model = AutoEagle3DraftModel.from_pretrained(...)
    else:
        draft_model = AutoEagle3DraftModel.from_config(...)

    # Lines 314-362: Data loading and preprocessing
    train_dataset = load_dataset("json", data_files=args.train_data_path)["train"]
    train_eagle3_dataset = build_eagle3_dataset(...)
    train_dataloader = prepare_dp_dataloaders(...)

    # Lines 402-430: Eagle3 model setup with FSDP
    eagle3_model = OnlineEagle3Model(...)
    eagle3_model = FSDP(eagle3_model, ...)

    # Lines 471-582: Main training loop
    for epoch in range(start_epoch, args.num_epochs):
        for data in progress_bar:
            plosses, _, acces = eagle3_model(...)
            ploss = compute_weighted_loss(plosses)
            ploss.backward()
```

**Critical Line References**:
- Line 46: `parse_args()` - Command line argument parsing
- Line 204: `init_distributed()` - Multi-GPU setup
- Line 245: Target model loading logic branch
- Line 293: Draft model loading/creation
- Line 335: `build_eagle3_dataset()` - Data preprocessing
- Line 413: `OnlineEagle3Model` instantiation
- Line 420: FSDP wrapping
- Line 485: Training forward pass
- Line 525: Weighted loss calculation

### 2. Offline Training Script
**File**: `scripts/train_eagle3_offline.py` (567 lines)

#### Key Differences from Online Training

**Target Head Setup** (Lines 218-226):
```python
# Lines 218-226: Lightweight target head instead of full model
target_head = TargetHead(args.target_model_path)
target_head.load_weights(
    model_path=args.target_model_path,
    lm_head_key=args.lm_head_key,
    cache_dir=args.cache_dir,
)
target_head.freeze_weights()
```

**Offline Dataset Loading** (Lines 290-294):
```python
# Lines 290-294: Load pre-computed hidden states
train_eagle3_dataset = build_offline_eagle3_dataset(
    args.train_hidden_states_path,
    args.max_length,
)
```

**Offline Model Setup** (Lines 337-342):
```python
# Lines 337-342: OfflineEagle3Model with target head
eagle3_model = OfflineEagle3Model(
    target_head=target_head,
    draft_model=draft_model,
    length=args.ttt_length,
    attention_backend=args.draft_attention_backend,
)
```

**Training Loop Differences** (Lines 411-419):
```python
# Lines 411-419: Additional input parameters for offline training
plosses, _, acces = eagle3_model(
    input_ids=data["input_ids"].cuda(),
    attention_mask=data["attention_mask"].cuda(),
    loss_mask=data["loss_mask"].unsqueeze(-1).cuda(),  # Note: unsqueeze
    hidden_states=data["hidden_state"].cuda(),         # Pre-computed
    target=data["target"].cuda(),                      # Pre-computed
)
```

### 3. Hidden States Preparation
**File**: `scripts/prepare_hidden_states.py` (459 lines)

#### Key Components

**SGLang Integration** (Lines 70-91):
```python
# Lines 70-91: SGLang hidden states generator
class SglangHiddenStatesGenerator:
    def __init__(self, args, tp_rank: int):
        self.server_args.enable_return_hidden_states = True  # Critical setting
        self.model_runner, _ = load_model(self.server_args, self.port_args, tp_rank)
        wrap_logits_processors_in_module(self.model_runner.model)  # Line 89
```

**Custom Logits Processor** (Lines 42-60):
```python
# Lines 42-60: Capture hidden states during inference
class LogitsProcessorForEAGLE3(torch.nn.Module):
    def forward(self, input_ids, hidden_states, lm_head, logits_metadata, aux_hidden_states=None):
        ret = self.logits_processor.forward(...)
        ret.last_hidden_states = hidden_states  # Line 58: Capture hidden states
        return ret
```

## Core Training Components

### 1. Eagle3 Training Models
**File**: `specforge/core/eagle3.py` (692 lines)

#### OnlineEagle3Model Class (Lines 40-285)

**Constructor** (Lines 52-69):
```python
# Lines 52-69: OnlineEagle3Model initialization
def __init__(self, target_model, draft_model: Eagle3DraftModel, length: int = 7, attention_backend="sdpa"):
    self.target_model = target_model
    self.draft_model = draft_model
    self.length = length  # TTT iterations
    self.attention_backend = attention_backend
```

**Hidden States Preparation** (Lines 72-147):
```python
# Lines 72-147: _prepare_data() - Extract hidden states from target model
@torch.no_grad()
def _prepare_data(self, input_ids, attention_mask, loss_mask, device=None):
    # Lines 99-104: Forward pass through target model
    outputs = self.target_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,  # Critical: enables hidden state extraction
        use_cache=False,
    )

    # Lines 113-127: Extract auxiliary layers
    aux_layer_ids = [1, num_layers // 2, num_layers - 4]  # Default Eagle3 layers
    hidden_states0 = outputs.hidden_states[aux_layer_ids[0] + offset]
    hidden_states1 = outputs.hidden_states[aux_layer_ids[1] + offset]
    hidden_states2 = outputs.hidden_states[aux_layer_ids[2] + offset]

    # Lines 133-135: Concatenate hidden states
    hidden_states = torch.cat((hidden_states0, hidden_states1, hidden_states2), dim=-1)
```

**TTT Forward Pass** (Lines 149-285):
```python
# Lines 149-285: forward() - Main TTT training loop
def forward(self, input_ids, attention_mask, loss_mask, ...):
    # Lines 168-170: Prepare data
    hidden_states, target, loss_mask, input_ids = self._prepare_data(...)

    # Lines 172-178: Handle vocabulary mapping
    target_p_padded, position_mask = _compute_target_p_padded(...)

    # Lines 187: Project hidden states (3*D → D)
    hidden_states = self.draft_model.project_hidden_states(hidden_states)

    # Lines 232-285: TTT Loop
    for idx in range(self.length):
        # Lines 237-238: Embed input tokens
        inputs_embeds = self.draft_model.embed_input_ids(input_ids)

        # Lines 241-249: Run draft model backbone
        hidden_states_out = self.draft_model.backbone(...)

        # Lines 252: Update hidden states
        hidden_states = hidden_states_out

        # Lines 255: Compute logits
        logits = self.draft_model.compute_logits(hidden_states)

        # Lines 258-266: Calculate accuracy
        with torch.no_grad():
            acces.append(_compute_metric_acc(...))

        # Lines 269: Calculate loss
        loss = LogSoftmaxLoss.apply(logits, target_p, position_mask)
```

#### OfflineEagle3Model Class (Lines 288-440)

**Key Differences from Online**:
- Line 337: `target = self.target_head(target)` - Process through lightweight head
- Lines 411-419: Additional input parameters (hidden_states, target)
- No `_prepare_data()` method - uses pre-computed states

### 2. Loss Functions
**File**: `specforge/core/loss.py` (199 lines)

#### LogSoftmaxLoss Implementation (Lines 23-105)

**Forward Pass** (Lines 31-66):
```python
# Lines 31-66: LogSoftmaxLoss.forward()
@staticmethod
def forward(ctx, logits: torch.Tensor, target_p: torch.Tensor, position_mask: torch.Tensor):
    # Lines 47-48: Apply log-softmax
    log_probs = F.log_softmax(logits, dim=-1)

    # Lines 50-51: Compute cross-entropy loss
    loss = -torch.sum(target_p * log_probs, dim=-1)

    # Lines 53-54: Apply position mask
    masked_loss = loss * position_mask

    # Lines 56-59: Average over valid positions
    total_loss = masked_loss.sum()
    num_valid = position_mask.sum()
    avg_loss = total_loss / (num_valid + 1e-8)
```

**Backward Pass** (Lines 68-105):
```python
# Lines 68-105: LogSoftmaxLoss.backward()
@staticmethod
def backward(ctx, grad_output: torch.Tensor):
    # Lines 78-79: Compute gradients
    grad_logits = torch.exp(log_probs) - target_p

    # Lines 81-82: Apply masks
    grad_logits = grad_logits * position_mask.unsqueeze(-1)

    # Lines 84-85: Scale gradients
    grad_logits = grad_logits * grad_output / (num_valid + 1e-8)
```

## Model Architecture

### 1. Draft Model Base Class
**File**: `specforge/modeling/draft/base.py` (279 lines)

#### Abstract Methods (Lines 45-104)

```python
# Lines 45-50: Embedding abstraction
@abstractmethod
def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
    pass

# Lines 52-57: Hidden states projection
@abstractmethod
def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
    pass

# Lines 59-64: Logits computation
@abstractmethod
def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
    pass

# Lines 100-104: Transformer backbone
@abstractmethod
def backbone(self, input_embeds, hidden_states, cache_hidden, attention_mask, position_ids, past_key_values, use_cache):
    pass
```

#### Attention Mask Preparation (Lines 66-98):
```python
# Lines 66-98: prepare_decoder_attention_mask()
def prepare_decoder_attention_mask(self, attention_mask, hidden_states, batch_size, seq_length, past_key_values_length):
    # Lines 80-86: Create causal mask
    combined_attention_mask = _make_causal_mask(
        (batch_size, seq_length),
        hidden_states.dtype,
        device=hidden_states.device,
        past_key_values_length=past_key_values_length,
    )

    # Lines 88-97: Expand and combine attention masks
    if attention_mask is not None:
        expanded_attn_mask = _expand_mask(attention_mask, hidden_states.dtype, tgt_len=seq_length)
        combined_attention_mask = expanded_attn_mask + combined_attention_mask
```

### 2. Llama3 Eagle Implementation
**File**: `specforge/modeling/draft/llama3_eagle.py` (415 lines)

#### Key Components

**Model Architecture** (Lines 59-106):
```python
# Lines 59-106: LlamaForCausalLMEagle3.__init__()
def __init__(self, config, attention_backend="sdpa"):
    # Lines 70-72: Embedding layer
    self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)

    # Lines 74-78: Hidden states projection layer
    self.eagle_encoder = nn.Linear(
        config.eagle_config["eagle_hidden_size_layer_projection"],  # 3 * hidden_size
        config.hidden_size,
        bias=False
    )

    # Lines 80-81: Transformer model
    self.model = LlamaModel(config)

    # Lines 83-84: Output head
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    # Lines 86-87: Vocabulary mapping
    self.register_buffer("t2d", torch.full((config.vocab_size,), -1, dtype=torch.long))
```

**Method Implementations** (Lines 108-179):
```python
# Lines 108-111: embed_input_ids()
def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
    return self.embed_tokens(input_ids)

# Lines 113-116: project_hidden_states()
def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.eagle_encoder(hidden_states)

# Lines 118-121: compute_logits()
def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.lm_head(hidden_states)

# Lines 123-179: backbone() - Main transformer forward pass
def backbone(self, input_embeds, hidden_states, cache_hidden, attention_mask, position_ids, past_key_values, use_cache):
    # Lines 125-126: Concatenate inputs
    inputs_embeds = torch.cat([input_embeds, hidden_states], dim=-1)

    # Lines 128-134: Forward through transformer
    outputs = self.model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
    )
```

### 3. Target Model Components
**File**: `specforge/modeling/target/target_head.py` (164 lines)

#### TargetHead Implementation (Lines 28-164)

**Weight Loading** (Lines 42-109):
```python
# Lines 42-109: load_weights() - Load only LM head weights
def load_weights(self, model_path: str, lm_head_key: str = "lm_head.weight", cache_dir: Optional[str] = None):
    # Lines 44-55: Get model configuration
    config = AutoConfig.from_pretrained(model_path, cache_dir=cache_dir)

    # Lines 57-84: Extract dimensions from config
    if hasattr(config, 'hidden_size'):
        hidden_size = config.hidden_size
        vocab_size = config.vocab_size
    elif hasattr(config, 'text_config'):  # For VLM models
        hidden_size = config.text_config.hidden_size
        vocab_size = config.text_config.vocab_size

    # Lines 86-87: Create linear layer
    self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16)

    # Lines 89-109: Load weights from checkpoint
    # Handles both safetensors and pytorch formats
```

## Data Processing Pipeline

### 1. Dataset Preprocessing
**File**: `specforge/data/preprocessing.py` (686 lines)

#### Main Dataset Builder (Lines 157-238)

**Online Dataset Building** (Lines 157-238):
```python
# Lines 157-238: build_eagle3_dataset()
def build_eagle3_dataset(dataset, tokenizer, chat_template="llama3", max_length=2048, ...):
    # Lines 176-178: Get chat template
    template = get_chat_template(chat_template)

    # Lines 180-195: Process dataset in parallel
    processed_dataset = dataset.map(
        lambda examples: _process_conversations(
            examples,
            tokenizer=tokenizer,
            chat_template=template,
            max_length=max_length,
            is_vlm=is_vlm,
            is_preformatted=is_preformatted,
            processor=processor,
        ),
        batched=True,
        num_proc=num_proc,
        desc="Processing conversations",
    )
```

**Conversation Processing** (Lines 240-356):
```python
# Lines 240-356: _process_conversations()
def _process_conversations(examples, tokenizer, chat_template, max_length, ...):
    # Lines 259-275: Process each conversation
    for messages in examples.get("messages", []):
        if is_preformatted:
            formatted_text = examples["text"][idx]
        else:
            formatted_text = apply_chat_template(messages, chat_template)

        # Lines 277-286: Tokenize with offset mapping
        encoding = tokenizer(
            formatted_text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_length,
            padding=False,
        )

        # Lines 288-296: Create loss mask
        loss_mask = _apply_loss_mask_from_chat_template(
            formatted_text,
            encoding.offset_mapping,
            chat_template,
        )
```

#### Loss Mask Creation (Lines 56-155)

**Loss Mask Algorithm** (Lines 56-155):
```python
# Lines 56-155: _apply_loss_mask_from_chat_template()
def _apply_loss_mask_from_chat_template(text: str, offsets: torch.Tensor, chat_template: ChatTemplate):
    # Lines 72: Initialize mask
    loss_mask = torch.zeros(len(offsets), dtype=torch.long)

    # Lines 81-87: Create regex pattern for assistant responses
    assistant_pattern = (
        re.escape(assistant_message_separator)
        + r"(.*?)(?="
        + re.escape(user_message_separator)
        + "|$)"
    )

    # Lines 91-110: Mark assistant response tokens
    for match in re.finditer(assistant_pattern, text, re.DOTALL):
        assistant_start_char = match.start(1)
        assistant_end_char = match.end(1)

        # Mark tokens in assistant span
        for idx, (token_start, token_end) in enumerate(offsets):
            if token_start >= assistant_start_char and token_end <= assistant_end_char:
                loss_mask[idx] = 1
```

#### Offline Dataset Builder (Lines 638-673)

**Offline Dataset Loading** (Lines 638-673):
```python
# Lines 638-673: build_offline_eagle3_dataset()
def build_offline_eagle3_dataset(hidden_states_path: str, max_length: int):
    # Lines 653-654: Load pre-computed data
    data = torch.load(hidden_states_path, map_location="cpu", weights_only=False)

    # Lines 656-663: Create dataset dictionary
    dataset_dict = {
        "input_ids": data["input_ids"],
        "attention_mask": data["attention_mask"],
        "loss_mask": data["loss_mask"],
        "hidden_state": data["hidden_state"],  # [B, S, 3*D]
        "target": data["target"],              # [B, S, D]
    }

    # Lines 665: Return HuggingFace dataset
    return Dataset.from_dict(dataset_dict)
```

### 2. Chat Templates
**File**: `specforge/data/template.py` (198 lines)

#### Template Definitions (Lines 51-118)

**Llama3 Template** (Lines 51-67):
```python
# Lines 51-67: LLAMA3_TEMPLATE
LLAMA3_TEMPLATE = ChatTemplate(
    user_header="<|start_header_id|>user<|end_header_id|>\n\n",
    assistant_header="<|start_header_id|>assistant<|end_header_id|>\n\n",
    end_of_turn_token="<|eot_id|>",
    bos_token="<|begin_of_text|>",
    eos_token="<|end_of_text|>",
)
```

**Template Application** (Lines 120-156):
```python
# Lines 120-156: apply_chat_template()
def apply_chat_template(messages: List[Dict[str, str]], template: ChatTemplate) -> str:
    # Lines 134: Start with BOS token
    formatted_text = template.bos_token

    # Lines 136-144: Process each message
    for message in messages:
        if message["role"] == "user":
            formatted_text += template.user_header + message["content"] + template.end_of_turn_token
        elif message["role"] == "assistant":
            formatted_text += template.assistant_header + message["content"] + template.end_of_turn_token

    return formatted_text
```

## Utilities and Infrastructure

### 1. Distributed Training
**File**: `specforge/distributed.py` (104 lines)

#### Key Functions

**Initialization** (Lines 17-44):
```python
# Lines 17-44: init_distributed()
def init_distributed(timeout: int = 20, tp_size: int = 1):
    # Lines 21-22: Check if already initialized
    if dist.is_initialized():
        return

    # Lines 24-36: Setup distributed backend
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=timeout),
    )

    # Lines 38-44: Setup device and tensor parallelism
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if tp_size > 1:
        setup_tp_device_mesh(tp_size)
```

**Device Mesh Setup** (Lines 46-66):
```python
# Lines 46-66: setup_tp_device_mesh()
def setup_tp_device_mesh(tp_size: int):
    # Lines 50-57: Create device mesh for tensor parallelism
    world_size = dist.get_world_size()
    dp_size = world_size // tp_size

    device_mesh = init_device_mesh(
        "cuda",
        (dp_size, tp_size),
        mesh_dim_names=("dp", "tp"),
    )
```

### 2. Optimization
**File**: `specforge/optimizer.py` (64 lines)

#### BF16Optimizer Implementation (Lines 15-64)

**Constructor** (Lines 21-39):
```python
# Lines 21-39: BF16Optimizer.__init__()
def __init__(self, model, lr: float, max_grad_norm: float, warmup_ratio: float, total_steps: int):
    # Lines 23-26: Filter trainable parameters
    param_groups = [
        {"params": [p for p in model.parameters() if p.requires_grad]}
    ]

    # Lines 28-29: Create AdamW optimizer
    self.optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.01)

    # Lines 31-35: Setup learning rate scheduler
    self.scheduler = CosineAnnealingWarmupLR(
        self.optimizer,
        warmup_steps=int(warmup_ratio * total_steps),
        total_steps=total_steps,
    )
```

**Optimization Step** (Lines 41-64):
```python
# Lines 41-64: step()
def step(self):
    # Lines 43-48: Gradient clipping
    if self.max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(
            [p for group in self.optimizer.param_groups for p in group["params"]],
            self.max_grad_norm
        )

    # Lines 50-51: Parameter update
    self.optimizer.step()
    self.optimizer.zero_grad()

    # Lines 53-56: Learning rate update
    self.step_count += 1
    current_lr = self.scheduler.get_lr(self.step_count)
    for param_group in self.optimizer.param_groups:
        param_group['lr'] = current_lr
```

### 3. Model Factory
**File**: `specforge/modeling/auto.py` (148 lines)

#### AutoEagle3DraftModel Factory (Lines 84-148)

**Model Creation** (Lines 103-123):
```python
# Lines 103-123: from_config()
@classmethod
def from_config(cls, config: Eagle3DraftModelConfig, attention_backend: str = "sdpa"):
    # Lines 108-109: Get model class from mapping
    model_class = cls._model_mapping.get(config.target_model_type)
    if model_class is None:
        raise ValueError(f"Unsupported model type: {config.target_model_type}")

    # Lines 111-112: Create model instance
    return model_class(config, attention_backend=attention_backend)
```

**Model Loading** (Lines 125-148):
```python
# Lines 125-148: from_pretrained()
@classmethod
def from_pretrained(cls, model_path: str, attention_backend: str = "sdpa"):
    # Lines 131-132: Load configuration
    config_path = os.path.join(model_path, "config.json")
    config = Eagle3DraftModelConfig.from_file(config_path)

    # Lines 134-135: Create model
    model = cls.from_config(config, attention_backend)

    # Lines 137-148: Load state dict
    state_dict_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(state_dict_path):
        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=False)
```

## Configuration Files

### Example Configurations
**Directory**: `configs/`

The `configs/` directory contains example configuration files for different model types and training scenarios. Each configuration specifies model architecture parameters, training hyperparameters, and Eagle3-specific settings.

## Navigation Tips

### 1. Finding Key Functions

**For Online Training Flow**:
1. Start at `scripts/train_eagle3_online.py:main()` (line 200)
2. Follow to `specforge/core/eagle3.py:OnlineEagle3Model.forward()` (line 149)
3. Examine `specforge/core/eagle3.py:_prepare_data()` (line 72)

**For Offline Training Flow**:
1. Start at `scripts/train_eagle3_offline.py:main()` (line 183)
2. Follow to `specforge/core/eagle3.py:OfflineEagle3Model.forward()` (line 309)
3. Examine `specforge/modeling/target/target_head.py` (line 28)

**For Data Processing**:
1. Start at `specforge/data/preprocessing.py:build_eagle3_dataset()` (line 157)
2. Follow to `specforge/data/preprocessing.py:_process_conversations()` (line 240)
3. Examine `specforge/data/template.py:apply_chat_template()` (line 120)

### 2. Key Search Terms

When searching the codebase, use these terms to find specific functionality:

- `TTT` or `ttt_length` - Test-Time Training logic
- `target_p_padded` - Vocabulary mapping and target preparation
- `project_hidden_states` - Hidden state projection (3*D → D)
- `backbone` - Transformer forward pass
- `LogSoftmaxLoss` - Loss computation
- `FSDP` - Distributed training setup
- `build_eagle3_dataset` - Data preprocessing
- `_prepare_data` - Hidden states extraction

### 3. Debug Entry Points

For debugging specific issues:

- **Model Loading**: `specforge/modeling/auto.py:from_pretrained()` (line 125)
- **Data Loading**: `specforge/data/utils.py:prepare_dp_dataloaders()` (line 102)
- **Loss Computation**: `specforge/core/loss.py:LogSoftmaxLoss.forward()` (line 31)
- **Distributed Setup**: `specforge/distributed.py:init_distributed()` (line 17)
- **Hidden States**: `specforge/core/eagle3.py:_prepare_data()` (line 72)

This navigation guide provides the foundation for understanding and modifying the SpecForge codebase. Each line reference points to specific implementation details that you can explore based on your interests and needs.