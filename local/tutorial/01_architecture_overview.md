# SpecForge Architecture Overview

## System Architecture

SpecForge is a framework for training speculative decoding models with two primary training pathways: **Online Training** and **Offline Training**. Both pathways implement the Eagle3 algorithm with Test-Time Training (TTT).

```mermaid
graph TB
    subgraph "SpecForge System"
        subgraph "Online Training"
            TM1[Target Model<br/>Live Inference]
            HSE[Hidden States<br/>Extraction]
            DM1[Eagle3 Draft<br/>Model Training]

            TM1 --> HSE
            HSE --> DM1
        end

        subgraph "Offline Training"
            PHS[Pre-computed<br/>Hidden States]
            TH[Target Head<br/>Lightweight]
            DM2[Eagle3 Draft<br/>Model Training]

            PHS --> TH
            TH --> DM2
        end
    end

    style TM1 fill:#e1f5fe
    style PHS fill:#e8f5e8
    style DM1 fill:#fff3e0
    style DM2 fill:#fff3e0
```

## Core Components

### 1. **Target Model** (Online) / **Target Head** (Offline)
- **Online**: Full target model (`AutoModelForCausalLM` or distributed variants)
- **Offline**: Lightweight target head (`TargetHead`) that processes pre-computed hidden states
- Located in: `specforge/modeling/target/`

### 2. **Eagle3 Draft Model**
- Small, efficient model trained to mimic target model behavior
- Implements Test-Time Training (TTT) for iterative refinement
- Base class: `Eagle3DraftModel` in `specforge/modeling/draft/base.py:39`
- Implementation: `LlamaForCausalLMEagle3` in `specforge/modeling/draft/llama3_eagle.py`

### 3. **Training Orchestrators**
- **OnlineEagle3Model** in `specforge/core/eagle3.py:40` - Handles live target model inference
- **OfflineEagle3Model** in `specforge/core/eagle3.py:288` - Processes pre-computed data

## Key Algorithms

### Test-Time Training (TTT)
TTT is the core training algorithm that unrolls predictions multiple times to improve the draft model:

```
for step in range(ttt_length):  # Default: 7 steps
    1. Extract/Load hidden states from target model
    2. Project concatenated hidden states (3 aux layers → target hidden size)
    3. Embed input tokens
    4. Run draft model backbone with attention
    5. Compute logits and losses
    6. Update hidden states for next iteration
```

Implementation: `specforge/core/eagle3.py:232-285` (Online) and `397-440` (Offline)

### Hidden States Extraction
Eagle3 uses hidden states from 3 auxiliary layers of the target model:
- Layer 1 (low-level features)
- Layer num_layers//2 (mid-level features)
- Layer num_layers-4 (high-level features)

Code reference: `specforge/core/eagle3.py:113-135`

## Training Pathways Comparison

| Aspect | Online Training | Offline Training |
|--------|----------------|------------------|
| **Target Model** | Full model loaded in memory | Only target head |
| **Memory Usage** | High (target + draft model) | Low (pre-computed states) |
| **Training Speed** | Slower (live inference) | Faster (cached data) |
| **Flexibility** | Real-time adaptation | Fixed hidden states |
| **Use Case** | Interactive training | Batch training |
| **Entry Point** | `scripts/train_eagle3_online.py` | `scripts/train_eagle3_offline.py` |

## Data Flow

### Online Training Data Flow
```
Input Data → Target Model → Hidden States Extraction →
Eagle3 Training → Loss Computation → Model Updates
```

### Offline Training Data Flow
```
Input Data → Pre-computed Hidden States → Target Head →
Eagle3 Training → Loss Computation → Model Updates
```

## File Structure Overview

```
specforge/
├── core/                    # Training orchestrators
│   ├── eagle3.py           # OnlineEagle3Model, OfflineEagle3Model
│   └── loss.py             # Loss functions
├── modeling/               # Model architectures
│   ├── draft/              # Draft model implementations
│   ├── target/             # Target model wrappers
│   └── auto.py             # Auto model factories
├── data/                   # Data processing
│   ├── preprocessing.py    # Dataset building and formatting
│   ├── template.py         # Chat templates
│   └── utils.py            # Data utilities
└── scripts/                # Training entry points
    ├── train_eagle3_online.py
    ├── train_eagle3_offline.py
    └── prepare_hidden_states.py
```

## Distributed Training Support

SpecForge supports distributed training through:
- **FSDP** (Fully Sharded Data Parallel) for large model training
- **Tensor Parallelism** for splitting model weights across GPUs
- **Data Parallelism** for batching across multiple processes

Configuration in: `specforge/distributed.py`

## Next Steps

- **Online Training**: See [Online Training Pathway](./02_online_training.md)
- **Offline Training**: See [Offline Training Pathway](./03_offline_training.md)
- **Data Processing**: See [Data Processing Pipeline](./04_data_processing.md)