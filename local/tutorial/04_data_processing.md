# Data Processing Pipeline

## Overview

SpecForge's data processing pipeline handles conversation data in JSON format, applies chat templates, tokenizes text, and creates appropriate training targets for the Eagle3 model. The pipeline differs between online and offline training modes.

## Data Flow Diagram

```mermaid
graph TD
    A[Input JSON Data<br/>Conversations] --> B[Chat Template<br/>Application<br/><em>apply_chat_template</em><br/>specforge/data/template.py]

    B --> C[Tokenization<br/><em>AutoTokenizer</em><br/>transformers]

    C --> D[Loss Mask<br/>Creation<br/><em>_apply_loss_mask_from_chat_template</em><br/>specforge/data/preprocessing.py:56]

    D --> E{Training Mode}

    E -->|Online| F[Online Eagle3<br/>Dataset<br/><em>build_eagle3_dataset</em><br/>specforge/data/preprocessing.py:157]

    E -->|Offline| G[Hidden States<br/>Generation<br/><em>prepare_hidden_states.py</em>]

    G --> H[Offline Eagle3<br/>Dataset<br/><em>build_offline_eagle3_dataset</em><br/>specforge/data/preprocessing.py:638]

    F --> I[DataLoader<br/><em>prepare_dp_dataloaders</em><br/>specforge/data/utils.py]

    H --> I

    style A fill:#e3f2fd
    style B fill:#e8f5e8
    style D fill:#fff3e0
    style F fill:#fce4ec
    style H fill:#f3e5f5
```

## Input Data Format

### Expected JSON Structure
```json
[
    {
        "messages": [
            {"role": "user", "content": "What is machine learning?"},
            {"role": "assistant", "content": "Machine learning is a subset of AI..."}
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Explain neural networks"},
            {"role": "assistant", "content": "Neural networks are computing systems..."}
        ]
    }
]
```

### Pre-formatted Text (Alternative)
If using `--is-preformatted` flag:
```json
[
    {"text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat is machine learning?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nMachine learning is..."},
    {"text": "Another pre-formatted conversation..."}
]
```

## Chat Template System

### Template Registry
**File**: `specforge/data/template.py`

Supported templates:
- `llama3` - Llama 3 chat format
- `llama2` - Llama 2 chat format
- `mistral` - Mistral chat format
- `custom` - Custom template definitions

### Chat Template Structure
```python
# specforge/data/template.py:28-50
@dataclass
class ChatTemplate:
    user_header: str = "<|start_header_id|>user<|end_header_id|>\n\n"
    assistant_header: str = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    end_of_turn_token: str = "<|eot_id|>"
    bos_token: str = "<|begin_of_text|>"
    eos_token: str = "<|end_of_text|>"
```

### Template Application
**Function**: `apply_chat_template()` in `specforge/data/template.py:109`

```python
def apply_chat_template(messages: List[Dict[str, str]], template: ChatTemplate) -> str:
    formatted_text = template.bos_token

    for message in messages:
        if message["role"] == "user":
            formatted_text += template.user_header + message["content"] + template.end_of_turn_token
        elif message["role"] == "assistant":
            formatted_text += template.assistant_header + message["content"] + template.end_of_turn_token

    return formatted_text
```

## Tokenization Process

### Tokenizer Setup
```python
# From training scripts
tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)

# Tokenize with offset mapping for loss mask creation
encoding = tokenizer(
    text,
    return_offsets_mapping=True,  # Critical for loss masking
    truncation=True,
    max_length=args.max_length,
    padding=False,
)
```

### Token Processing
**Function**: `_process_conversation_text()` in `specforge/data/preprocessing.py:103`

1. **Apply chat template** to conversation
2. **Tokenize text** with offset mapping
3. **Create loss mask** to identify assistant spans
4. **Truncate if needed** to max_length
5. **Add padding** if required

## Loss Mask Creation

### Purpose
Loss masks ensure the model only learns from assistant responses, not user inputs or special tokens.

### Implementation
**Function**: `_apply_loss_mask_from_chat_template()` in `specforge/data/preprocessing.py:56`

```python
def _apply_loss_mask_from_chat_template(
    text: str,
    offsets: torch.Tensor,
    chat_template: ChatTemplate,
) -> torch.Tensor:
    loss_mask = torch.zeros(len(offsets), dtype=torch.long)

    # Find assistant response patterns
    assistant_pattern = (
        re.escape(chat_template.end_of_turn_token + chat_template.assistant_header)
        + r"(.*?)(?="
        + re.escape(chat_template.end_of_turn_token + chat_template.user_header)
        + "|$)"
    )

    # Mark tokens in assistant responses
    for match in re.finditer(assistant_pattern, text, re.DOTALL):
        assistant_start_char = match.start(1)
        assistant_end_char = match.end(1)

        for idx, (token_start, token_end) in enumerate(offsets):
            if token_start >= assistant_start_char and token_end <= assistant_end_char:
                loss_mask[idx] = 1

    return loss_mask
```

## Dataset Building

### Online Dataset Building
**Function**: `build_eagle3_dataset()` in `specforge/data/preprocessing.py:157`

```python
def build_eagle3_dataset(
    dataset: HFDataset,
    tokenizer: PreTrainedTokenizer,
    chat_template: str = "llama3",
    max_length: int = 2048,
    cache_dir: Optional[str] = None,
    cache_key: Optional[str] = None,
    is_vlm: bool = False,
    is_preformatted: bool = False,
    processor: Optional[ImageProcessingMixin] = None,
    num_proc: int = 8,
) -> HFDataset:
    # Process each conversation
    processed_dataset = dataset.map(
        lambda examples: _process_conversations(
            examples,
            tokenizer=tokenizer,
            chat_template=get_chat_template(chat_template),
            max_length=max_length,
            is_vlm=is_vlm,
            is_preformatted=is_preformatted,
            processor=processor,
        ),
        batched=True,
        num_proc=num_proc,
        desc="Processing conversations",
    )

    return processed_dataset
```

### Offline Dataset Building
**Function**: `build_offline_eagle3_dataset()` in `specforge/data/preprocessing.py:638`

```python
def build_offline_eagle3_dataset(
    hidden_states_path: str,
    max_length: int,
) -> Dataset:
    # Load pre-computed data
    data = torch.load(hidden_states_path, map_location="cpu", weights_only=False)

    # Expected keys: input_ids, attention_mask, loss_mask, hidden_state, target
    dataset_dict = {
        "input_ids": data["input_ids"],
        "attention_mask": data["attention_mask"],
        "loss_mask": data["loss_mask"],
        "hidden_state": data["hidden_state"],
        "target": data["target"],
    }

    return Dataset.from_dict(dataset_dict)
```

## Vocabulary Mapping

### Purpose
Maps between target model vocabulary and draft model vocabulary to handle different tokenizers.

### Implementation
**Function**: `generate_vocab_mapping_file()` in `specforge/data/utils.py:11`

```python
def generate_vocab_mapping_file(
    dataset: HFDataset,
    target_vocab_size: int,
    draft_vocab_size: int,
    cache_dir: str,
    cache_key: str,
) -> str:
    # Count token frequencies in dataset
    token_counts = Counter()
    for batch in dataset:
        token_counts.update(batch["input_ids"])

    # Create mapping for most frequent tokens
    most_common_tokens = token_counts.most_common(draft_vocab_size)

    # Target to draft mapping
    t2d = torch.full((target_vocab_size,), -1, dtype=torch.long)
    for draft_id, (target_id, _) in enumerate(most_common_tokens):
        t2d[target_id] = draft_id

    # Save mapping
    mapping_path = os.path.join(cache_dir, f"vocab_mapping_{cache_key}.pt")
    torch.save({"t2d": t2d}, mapping_path)

    return mapping_path
```

## Data Loading and Batching

### DataLoader Creation
**Function**: `prepare_dp_dataloaders()` in `specforge/data/utils.py:102`

```python
def prepare_dp_dataloaders(
    dataset: HFDataset,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = True,
    process_group: Optional[dist.ProcessGroup] = None,
    pin_memory: bool = False,
    is_vlm: bool = False,
) -> DataLoader:
    # Convert HuggingFace dataset to PyTorch dataset
    torch_dataset = HFTorchDataset(dataset, is_vlm=is_vlm)

    # Distributed sampler for multi-GPU training
    if process_group is not None:
        sampler = DistributedSampler(
            torch_dataset,
            shuffle=shuffle,
            process_group=process_group,
        )
    else:
        sampler = None

    # Create DataLoader
    dataloader = DataLoader(
        torch_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate_fn_vlm if is_vlm else _collate_fn,
    )

    return dataloader
```

## Caching System

### Dataset Caching
Processed datasets are cached to avoid reprocessing:

```python
# Cache key generation
cache_params_string = (
    f"{args.train_data_path}-"
    f"{args.max_length}-"
    f"{args.chat_template}-"
    f"{args.target_model_path}"
)
cache_key = hashlib.md5(cache_params_string.encode()).hexdigest()

# Cache directory structure
cache_dir/
├── processed_dataset/
│   └── {cache_key}/
└── vocab_mapping/
    └── vocab_mapping_{cache_key}.pt
```

### Hidden States Caching
For offline training, hidden states are cached as `.pt` files:

```python
# Data structure in cached files
{
    "input_ids": torch.Tensor,        # [N, seq_len]
    "attention_mask": torch.Tensor,   # [N, seq_len]
    "loss_mask": torch.Tensor,        # [N, seq_len]
    "hidden_state": torch.Tensor,     # [N, seq_len, 3*hidden_size]
    "target": torch.Tensor            # [N, seq_len, hidden_size]
}
```

## Vision-Language Model Support

### VLM Data Processing
For vision-language models (e.g., Qwen2.5-VL):

```python
# Additional processing for VLM
if is_vlm and processor is not None:
    # Process vision information
    vision_info = process_vision_info(messages)

    # Apply processor
    processed = processor(
        text=formatted_text,
        images=vision_info.get("images", []),
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
```

## Performance Optimizations

### Parallel Processing
- **num_proc**: Parallel processing during dataset building
- **num_workers**: Multi-threaded data loading
- **pin_memory**: GPU memory pinning for faster transfer

### Memory Efficiency
- **Streaming**: Process data in chunks for large datasets
- **Lazy loading**: Load data only when needed
- **Caching**: Avoid reprocessing with intelligent caching

## Configuration Examples

### Online Training Data Config
```bash
python scripts/train_eagle3_online.py \
    --train-data-path /path/to/conversations.json \
    --chat-template llama3 \
    --max-length 2048 \
    --build-dataset-num-proc 8
```

### Offline Training Data Config
```bash
# Step 1: Generate hidden states
python scripts/prepare_hidden_states.py \
    --input-path /path/to/conversations.json \
    --output-path /path/to/hidden_states.pt

# Step 2: Train with cached states
python scripts/train_eagle3_offline.py \
    --train-hidden-states-path /path/to/hidden_states.pt
```

## Next Steps

- **Model Components**: See [Model Components](./05_model_components.md)
- **Training Algorithms**: See [Training Algorithms](./06_training_algorithms.md)
- **Code Navigation**: See [Code Navigation Guide](./07_code_navigation.md)