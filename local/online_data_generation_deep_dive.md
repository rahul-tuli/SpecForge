# SpecForge Online Data Generation: Deep Dive Analysis

## Overview

SpecForge implements a sophisticated **online data generation** system for training Eagle3 speculative decoding models. Unlike traditional approaches that pre-compute and queue data, SpecForge generates training data **in real-time during the training loop** by extracting hidden states directly from the target model.

## Key Finding: No Traditional Queuing System

**Important**: SpecForge does NOT use a traditional message queuing system (like Redis, RabbitMQ, or Kafka). Instead, it uses a **direct, real-time computation approach** where:

1. Data is processed through PyTorch DataLoaders with distributed sampling
2. Hidden states are extracted from the target model on-the-fly during training
3. Multiple training steps (TTT - Test Time Training) are performed per batch

## Architecture Overview

```mermaid
graph TB
    subgraph "SpecForge Online Training Architecture"
        subgraph "Data Input"
            RD[Raw Dataset<br/>• JSON files<br/>• Conversations<br/>• Images VLM]
        end

        subgraph "Data Pipeline"
            DP[Data Processing<br/>• Tokenization<br/>• Chat template<br/>• Loss masking<br/>• Padding]
        end

        subgraph "Training Loop"
            subgraph "OnlineEagle3Model"
                TM[Target Model Forward<br/>• Extract hidden states<br/>• From 3 auxiliary layers<br/>• Generate target logits]
                TTT[Test Time Training<br/>• 7 steps by default<br/>• Draft model training<br/>• Iterative refinement]
                TM --> TTT
            end
        end

        RD --> DP
        DP --> TM

        subgraph "Distributed Training"
            GPU1[GPU 1<br/>TP Group]
            GPU2[GPU 2<br/>TP Group]
            GPU3[GPU N<br/>DP Group]
        end

        TTT --> GPU1
        TTT --> GPU2
        TTT --> GPU3
    end
```

## Data Flow Architecture

### 1. Data Loading and Distribution

**File**: [../specforge/data/utils.py#L218-L262](../specforge/data/utils.py#L218-L262)

```python
def prepare_dp_dataloaders(
    dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
    process_group: Optional[dist.ProcessGroup] = None,
    # ... other args
) -> DataLoader:
```

**Distribution Strategy**:
- Uses PyTorch's `DistributedSampler` for data distribution across GPUs
- Each GPU processes different batches simultaneously
- No central queue - data is distributed at the sampler level

**Code Pointer**: [../specforge/data/utils.py#L244-L248](../specforge/data/utils.py#L244-L248)

### 2. Real-Time Data Processing Pipeline

**File**: [../specforge/data/preprocessing.py#L277-L406](../specforge/data/preprocessing.py#L277-L406)

```python
def build_eagle3_dataset(
    dataset: HFDataset,
    tokenizer: PreTrainedTokenizer,
    chat_template: Optional[str] = None,
    # ... other parameters
) -> HFDataset:
```

**Processing Steps**:
1. **Tokenization**: Convert conversations to tokens
2. **Chat Template Application**: Format using templates (Llama3, etc.)
3. **Loss Mask Generation**: Identify assistant response spans
4. **Caching**: Disk-based caching with MD5 keys, not in-memory queues

**Code Pointer**: [../specforge/data/preprocessing.py#L334-L370](../specforge/data/preprocessing.py#L334-L370)

### 3. Online Data Generation During Training

**File**: [../specforge/core/eagle3.py#L40-L285](../specforge/core/eagle3.py#L40-L285)

The core innovation is the `OnlineEagle3Model` class:

```python
class OnlineEagle3Model(Eagle3Model):
    def forward(self, input_ids, attention_mask, loss_mask, ...):
        # Step 1: Extract hidden states from target model
        hidden_states, target, loss_mask, input_ids = self._prepare_data(...)

        # Step 2: Run Test Time Training (TTT) loop
        for idx in range(self.length):  # Default: 7 iterations
            # Generate training targets for this step
            # Train draft model for one step
            # Update hidden states for next iteration
```

**Key Innovation**: Data generation happens **inside the training loop**, not beforehand.

**Code Pointer**: [../specforge/core/eagle3.py#L149-L285](../specforge/core/eagle3.py#L149-L285)

## Detailed Component Analysis

### Target Model Hidden State Extraction

**File**: [../specforge/core/eagle3.py#L71-L147](../specforge/core/eagle3.py#L71-L147)

```python
@torch.no_grad()
def _prepare_data(self, input_ids, attention_mask, loss_mask, device=None):
    # Run target model to get hidden states
    outputs = self.target_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )

    # Extract from 3 auxiliary layers
    aux_layer_ids = [1, num_layers // 2, num_layers - 4]
    hidden_states = torch.cat((
        outputs.hidden_states[aux_layer_ids[0]],
        outputs.hidden_states[aux_layer_ids[1]],
        outputs.hidden_states[aux_layer_ids[2]]
    ), dim=-1)
```

**Architecture Details**:
- **3 Auxiliary Layers**: Early, middle, and late layer representations
- **Concatenation**: Creates rich multi-layer features
- **No Storage**: States are computed and used immediately

**Code Pointer**: [../specforge/core/eagle3.py#L96-L147](../specforge/core/eagle3.py#L96-L147)

### Test Time Training (TTT) Loop

**File**: [../specforge/core/eagle3.py#L222-L285](../specforge/core/eagle3.py#L222-L285)

The TTT loop is the heart of online data generation:

```python
for idx in range(self.length):  # Typically 7 steps
    # Step 1: Get target probabilities for this iteration
    target_p = target_p_padded[:, idx : idx + seq_length, :]

    # Step 2: Embed input tokens
    inputs_embeds = self.draft_model.embed_input_ids(input_ids)

    # Step 3: Run draft model forward pass
    hidden_states_out = self.draft_model.backbone(
        input_embeds=inputs_embeds,
        hidden_states=hidden_states,
        cache_hidden=cache_hidden,
        # ... other args
    )

    # Step 4: Compute loss and update
    logits = self.draft_model.compute_logits(hidden_states_out)
    loss = LogSoftmaxLoss.apply(logits, target_p, position_mask)

    # Step 5: Prepare for next iteration
    hidden_states = hidden_states_out
    # Update masks and attention for next step
```

**Why This Approach**:
- **Memory Efficient**: No large data queues in memory
- **Dynamic**: Adapts to current model state
- **Distributed**: Works seamlessly with multi-GPU training

**Code Pointer**: [../specforge/core/eagle3.py#L232-L285](../specforge/core/eagle3.py#L232-L285)

### Test Time Training (TTT) Flow Diagram

```mermaid
flowchart TD
    Start([Batch Input]) --> TM[Target Model Forward<br/>Extract Hidden States]
    TM --> Prep[Prepare TTT Data<br/>• target_p_padded<br/>• position_mask<br/>• vocab mapping]

    Prep --> Init[Initialize TTT Loop<br/>length = 7 steps]

    Init --> Loop{TTT Step i < 7?}

    Loop -->|Yes| GetTarget[Get Target for Step i<br/>target_p = target_p_padded slice]

    GetTarget --> Embed[Embed Input IDs<br/>inputs_embeds = draft_model.embed_input_ids]

    Embed --> DraftForward[Draft Model Forward<br/>hidden_states_out = draft_model.backbone]

    DraftForward --> Logits[Compute Logits<br/>logits = draft_model.compute_logits]

    Logits --> Metrics[Record Metrics<br/>accuracy calculation]

    Metrics --> Loss[Calculate Loss<br/>LogSoftmaxLoss.apply]

    Loss --> UpdateState[Update Hidden States<br/>hidden_states = hidden_states_out]

    UpdateState --> CheckLast{Last step?}

    CheckLast -->|No| UpdateMasks[Update Masks & Attention<br/>for next iteration]
    UpdateMasks --> Loop

    CheckLast -->|Yes| Complete[Complete TTT<br/>Return losses & accuracies]

    Loop -->|No| Complete

    Complete --> End([End Batch])

    style Start fill:#e1f5fe
    style End fill:#e8f5e8
    style Loop fill:#fff3e0
    style Loss fill:#ffebee
    style TM fill:#f3e5f5
    style DraftForward fill:#e0f2f1
```

### Distributed Training Coordination

**File**: [../specforge/distributed.py#L34-L63](../specforge/distributed.py#L34-L63)

```python
def init_distributed(timeout: int = 10, tp_size: int = 1):
    # Initialize NCCL backend
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=timeout))

    # Create 2D device mesh: [data_parallel, tensor_parallel]
    device_mesh = dist.device_mesh.init_device_mesh(
        "cuda", (dp_size, tp_size), mesh_dim_names=["dp", "tp"]
    )
```

**Coordination Strategy**:
- **2D Mesh**: Data parallel + Tensor parallel
- **Process Groups**: Separate communication for DP and TP
- **Synchronization**: NCCL backend for efficient GPU communication

**Code Pointer**: [../specforge/distributed.py#L49-L54](../specforge/distributed.py#L49-L54)

### Distributed Training Architecture

```mermaid
graph TB
    subgraph "SpecForge Distributed Training"
        subgraph "2D Device Mesh"
            subgraph "Data Parallel Dimension (DP)"
                subgraph "DP Group 0"
                    GPU0[GPU 0<br/>Rank 0<br/>TP Rank 0]
                    GPU1[GPU 1<br/>Rank 1<br/>TP Rank 1]
                end

                subgraph "DP Group 1"
                    GPU2[GPU 2<br/>Rank 2<br/>TP Rank 0]
                    GPU3[GPU 3<br/>Rank 3<br/>TP Rank 1]
                end
            end
        end

        subgraph "Communication Patterns"
            TP_COMM[Tensor Parallel<br/>Communication<br/>• Model sharding<br/>• All-gather/reduce-scatter]
            DP_COMM[Data Parallel<br/>Communication<br/>• Gradient all-reduce<br/>• Parameter sync]
        end

        subgraph "Data Distribution"
            DS[Dataset]
            DL0[DataLoader 0<br/>DistributedSampler]
            DL1[DataLoader 1<br/>DistributedSampler]
        end

        DS --> DL0
        DS --> DL1
        DL0 --> GPU0
        DL0 --> GPU1
        DL1 --> GPU2
        DL1 --> GPU3

        GPU0 <--> GPU1
        GPU2 <--> GPU3
        GPU0 <--> GPU2
        GPU1 <--> GPU3

        GPU0 -.-> TP_COMM
        GPU1 -.-> TP_COMM
        GPU2 -.-> DP_COMM
        GPU3 -.-> DP_COMM
    end

    style GPU0 fill:#e3f2fd
    style GPU1 fill:#e3f2fd
    style GPU2 fill:#f1f8e9
    style GPU3 fill:#f1f8e9
    style TP_COMM fill:#fff3e0
    style DP_COMM fill:#fce4ec
```

## Data Flow Sequence Diagram

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant GPU0 as GPU 0
    participant GPU1 as GPU 1
    participant TM as Target Model
    participant DM as Draft Model

    Note over DL,DM: Online Training Data Flow

    DL->>GPU0: Load batch (DistributedSampler)
    DL->>GPU1: Load batch (DistributedSampler)

    GPU0->>TM: Forward pass (input_ids, attention_mask)
    GPU1->>TM: Forward pass (input_ids, attention_mask)

    TM->>GPU0: Hidden states (3 aux layers)
    TM->>GPU1: Hidden states (3 aux layers)

    Note over GPU0,DM: Test Time Training Loop (7 steps)

    loop TTT Steps 1-7
        GPU0->>DM: TTT Step (hidden_states, embeddings)
        GPU1->>DM: TTT Step (hidden_states, embeddings)
        DM->>GPU0: Loss & gradients
        DM->>GPU1: Loss & gradients
    end

    Note over GPU0,GPU1: AllReduce (gradient synchronization)

    Note over DL,DM: Next batch iteration
    DL->>GPU0: Next batch
    DL->>GPU1: Next batch
```

## Performance Characteristics

### Memory Usage

**Advantages**:
- **No Queue Storage**: No large in-memory data structures
- **On-Demand**: Hidden states computed only when needed
- **Garbage Collection**: Intermediate tensors freed after use

**Trade-offs**:
- **Compute Cost**: Target model inference for every batch
- **GPU Memory**: Temporary storage for hidden states during TTT

### Throughput

**Bottlenecks**:
1. **Target Model Inference**: Largest computational cost
2. **TTT Loop**: 7x draft model forward passes per batch
3. **Data Loading**: I/O bound for large datasets

**Optimizations**:
- **Mixed Precision**: BF16 for memory efficiency
- **Gradient Accumulation**: Larger effective batch sizes
- **Distributed Sampling**: Parallel data loading

## Comparison with Traditional Queuing Systems

| Aspect | SpecForge Approach | Traditional Queue |
|--------|-------------------|-------------------|
| **Data Storage** | On-demand computation | Pre-computed, stored |
| **Memory Usage** | Low (no persistent queue) | High (queue buffer) |
| **Latency** | Higher (compute per batch) | Lower (pre-computed) |
| **Flexibility** | High (adapts to model state) | Low (static data) |
| **Distribution** | PyTorch native | Custom queue management |
| **Fault Tolerance** | Built-in (PyTorch DDP) | Requires queue persistence |

## Key Files and Code Pointers

### Core Training Loop
- **Main script**: [../scripts/train_eagle3_online.py#L200-L676](../scripts/train_eagle3_online.py#L200-L676)
- **Eagle3 model**: [../specforge/core/eagle3.py#L40-L285](../specforge/core/eagle3.py#L40-L285)
- **TTT implementation**: [../specforge/core/eagle3.py#L232-L285](../specforge/core/eagle3.py#L232-L285)

### Data Pipeline
- **Dataset building**: [../specforge/data/preprocessing.py#L277-L406](../specforge/data/preprocessing.py#L277-L406)
- **Data loading**: [../specforge/data/utils.py#L218-L262](../specforge/data/utils.py#L218-L262)
- **Tokenization**: [../specforge/data/preprocessing.py#L113-L158](../specforge/data/preprocessing.py#L113-L158)

### Distribution
- **Distributed setup**: [../specforge/distributed.py#L34-L63](../specforge/distributed.py#L34-L63)
- **Process groups**: [../specforge/distributed.py#L14-L31](../specforge/distributed.py#L14-L31)

### VLM Support
- **VLM Eagle3**: [../specforge/core/eagle3.py#L453-L748](../specforge/core/eagle3.py#L453-L748)
- **Image processing**: [../specforge/data/preprocessing.py#L161-L274](../specforge/data/preprocessing.py#L161-L274)

## Configuration Examples

### Basic Online Training
```bash
python scripts/train_eagle3_online.py \
    --target-model-path /path/to/llama \
    --train-data-path /path/to/conversations.json \
    --output-dir /path/to/output \
    --batch-size 4 \
    --ttt-length 7 \
    --max-length 2048
```

### Multi-GPU Training
```bash
torchrun --nproc_per_node=8 scripts/train_eagle3_online.py \
    --target-model-path /path/to/llama \
    --train-data-path /path/to/conversations.json \
    --output-dir /path/to/output \
    --tp-size 2 \
    --draft-global-batch-size 32
```

## Summary

SpecForge's online data generation is a **real-time, distributed computation system** rather than a traditional queuing architecture. The key innovations are:

1. **In-Training Generation**: Data is generated during the training loop, not beforehand
2. **Test Time Training**: Multiple training steps per batch with iterative refinement
3. **Distributed Coordination**: Uses PyTorch's native distributed training capabilities
4. **Memory Efficiency**: No persistent data queues, computation on-demand
5. **Target Model Integration**: Direct extraction of hidden states from the target model

This approach enables efficient training of speculative decoding models while maintaining compatibility with SGLang's serving framework.

---

## Distributed Training Fundamentals

If you're new to distributed/multi-GPU training, this section provides essential background on the concepts and techniques used throughout SpecForge.

### What is Distributed Training?

**Distributed training** is a method of training machine learning models across multiple GPUs or machines to:
- **Speed up training**: Parallel computation reduces wall-clock time
- **Handle larger models**: Split models that don't fit on single GPU
- **Process larger batches**: Increase effective batch size for better convergence

### Core Distributed Training Strategies

#### 1. Data Parallel (DP) Training
[📖 Data Parallel Concepts](#data-parallel-concepts)

**What it is**: Each GPU gets a copy of the full model and processes different data batches.

**How it works**:
```
GPU 0: Model Copy A → Batch 1 → Gradients A
GPU 1: Model Copy B → Batch 2 → Gradients B
GPU 2: Model Copy C → Batch 3 → Gradients C
        ↓
   AllReduce (Average gradients)
        ↓
   Update all model copies with averaged gradients
```

**SpecForge Implementation**: [../specforge/distributed.py#L49-L54](../specforge/distributed.py#L49-L54)

#### 2. Tensor Parallel (TP) Training
[📖 Tensor Parallel Concepts](#tensor-parallel-concepts)

**What it is**: Split the model across multiple GPUs, each GPU handles part of the computation.

**How it works**:
```
Input → [GPU 0: Layers 1-4] → [GPU 1: Layers 5-8] → Output
        ↕ Communication    ↕ Communication
```

**SpecForge Implementation**: [specforge/modeling/target/](../specforge/modeling/target/)

#### 3. 2D Device Mesh (DP + TP Combined)
[📖 2D Device Mesh Concepts](#2d-device-mesh-concepts)

**What it is**: Combine both strategies - split model AND data across GPUs.

**SpecForge's 2D Mesh**: [Distributed Training Architecture](#distributed-training-architecture)

### Communication Patterns

#### AllReduce Operation
[📖 AllReduce Explained](#allreduce-explained)

**Purpose**: Synchronize gradients across all GPUs in data parallel training.

**Process**:
1. Each GPU computes gradients on its batch
2. AllReduce sums/averages gradients across all GPUs
3. Each GPU gets the same averaged gradient
4. All GPUs update their model copy identically

**SpecForge Usage**: After each [TTT loop](#test-time-training-ttt-loop), gradients are synchronized.

#### AllGather/ReduceScatter
[📖 TP Communication Patterns](#tp-communication-patterns)

**Purpose**: Handle tensor parallel communication.
- **AllGather**: Collect partial results from all GPUs
- **ReduceScatter**: Distribute computation across GPUs

---

## Detailed Concept Explanations

### Data Parallel Concepts

**Single GPU Training Problem**:
```python
# This is slow for large datasets
for batch in dataloader:  # 1000 batches
    loss = model(batch)   # Takes 1 second per batch
    loss.backward()       # Total: 1000 seconds
    optimizer.step()
```

**Data Parallel Solution**:
```python
# With 4 GPUs, each processes 250 batches
# GPU 0: batches 0-249
# GPU 1: batches 250-499
# GPU 2: batches 500-749
# GPU 3: batches 750-999
# Total time: ~250 seconds (4x speedup)
```

**SpecForge Implementation**:
- **DistributedSampler**: [../specforge/data/utils.py#L246-L248](../specforge/data/utils.py#L246-L248) splits dataset across GPUs
- **Process Groups**: [../specforge/distributed.py#L54](../specforge/distributed.py#L54) manages DP communication
- **FSDP**: [../scripts/train_eagle3_online.py#L420-L430](../scripts/train_eagle3_online.py#L420-L430) for memory-efficient data parallelism

### Tensor Parallel Concepts

**Single GPU Memory Problem**:
```
Large Model (100GB) → Single GPU (40GB) = Out of Memory ❌
```

**Tensor Parallel Solution**:
```
Large Model Split:
GPU 0: Layers 1-8  (25GB)  ✅
GPU 1: Layers 9-16 (25GB)  ✅
GPU 2: Layers 17-24 (25GB) ✅
GPU 3: Layers 25-32 (25GB) ✅
```

**SpecForge TP Implementation**:
- **Model Sharding**: [../specforge/modeling/target/base.py](../specforge/modeling/target/base.py) automatic tensor parallel plans
- **TP Device Mesh**: [../specforge/distributed.py#L57](../specforge/distributed.py#L57) creates 1D submesh for TP
- **Communication**: Models handle AllGather/ReduceScatter automatically

### 2D Device Mesh Concepts

**Why 2D Mesh?**
- **Scale Beyond Memory**: TP handles model size, DP handles data size
- **Optimal Communication**: Separate DP and TP process groups
- **Flexibility**: Adjust DP/TP ratios based on model and data requirements

**SpecForge 2D Mesh Example** (8 GPUs, TP=2, DP=4):
```
     TP Dimension →
DP  [GPU0 ↔ GPU1]  ← TP Group 0
↓   [GPU2 ↔ GPU3]  ← TP Group 1
    [GPU4 ↔ GPU5]  ← TP Group 2
    [GPU6 ↔ GPU7]  ← TP Group 3
      ↕     ↕
   DP Groups (AllReduce gradients)
```

**Configuration**: [../scripts/train_eagle3_online.py#L101-L102](../scripts/train_eagle3_online.py#L101-L102)

### AllReduce Explained

**Mathematical Operation**:
```python
# Before AllReduce
GPU0_gradients = [1.0, 2.0, 3.0]
GPU1_gradients = [0.5, 1.5, 2.5]
GPU2_gradients = [1.5, 1.0, 2.0]

# After AllReduce (average)
all_gradients = [1.0, 1.5, 2.5]  # Each GPU gets same result
```

**Communication Pattern**:
```
Round 1: GPU0↔GPU1, GPU2↔GPU3 (pair-wise exchange)
Round 2: GPU0↔GPU2, GPU1↔GPU3 (cross exchange)
Result:  All GPUs have identical averaged gradients
```

**SpecForge Usage**:
- **FSDP AllReduce**: [../scripts/train_eagle3_online.py#L420-L430](../scripts/train_eagle3_online.py#L420-L430) handles gradient synchronization
- **Custom DP Groups**: [../specforge/distributed.py#L54](../specforge/distributed.py#L54) defines which GPUs participate

### TP Communication Patterns

**AllGather Example** (Attention layer):
```python
# Each GPU has partial attention weights
GPU0: attention_weights[0:hidden_size//2]    # First half
GPU1: attention_weights[hidden_size//2:]     # Second half

# AllGather: Each GPU gets complete attention weights
After AllGather:
GPU0: attention_weights[0:hidden_size]       # Full weights
GPU1: attention_weights[0:hidden_size]       # Full weights
```

**ReduceScatter Example** (FFN layer):
```python
# All GPUs compute full FFN output
GPU0: ffn_output[0:hidden_size]
GPU1: ffn_output[0:hidden_size]

# ReduceScatter: Sum and distribute
After ReduceScatter:
GPU0: sum(ffn_output)[0:hidden_size//2]      # First half of sum
GPU1: sum(ffn_output)[hidden_size//2:]       # Second half of sum
```

---

## How to Set Up Distributed Training

### 1. Single Machine, Multiple GPUs

**Basic Setup** (4 GPUs, DP only):
```bash
# Set environment
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Launch with torchrun
torchrun --nproc_per_node=4 scripts/train_eagle3_online.py \
    --target-model-path /path/to/model \
    --train-data-path /path/to/data.json \
    --output-dir /path/to/output \
    --tp-size 1 \
    --draft-global-batch-size 32
```

**With Tensor Parallel** (4 GPUs, TP=2, DP=2):
```bash
torchrun --nproc_per_node=4 scripts/train_eagle3_online.py \
    --target-model-path /path/to/large-model \
    --train-data-path /path/to/data.json \
    --output-dir /path/to/output \
    --tp-size 2 \
    --draft-global-batch-size 16
```

### 2. Multiple Machines

**Machine 0** (master):
```bash
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
    --master_addr="192.168.1.100" --master_port=12345 \
    scripts/train_eagle3_online.py [args...]
```

**Machine 1** (worker):
```bash
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 \
    --master_addr="192.168.1.100" --master_port=12345 \
    scripts/train_eagle3_online.py [args...]
```

### 3. Batch Size Calculations

**Understanding Global vs Micro Batch Sizes**:

```python
# Global batch size: Total samples processed before gradient update
global_batch_size = 32

# Micro batch size: Samples per GPU per forward pass
micro_batch_size = 2

# Number of GPUs in data parallel group
dp_size = 4

# Accumulation steps: How many micro-batches to accumulate
accumulation_steps = global_batch_size // (dp_size * micro_batch_size)
# = 32 // (4 * 2) = 4 steps

# Each GPU processes: 4 steps × 2 samples = 8 samples total
# All GPUs together: 4 × 8 = 32 samples (matches global_batch_size)
```

**SpecForge Automatic Calculation**: [../scripts/train_eagle3_online.py#L207-L216](../scripts/train_eagle3_online.py#L207-L216)

### 4. Memory Optimization Techniques

#### Gradient Accumulation
**Purpose**: Simulate larger batch sizes without OOM
```python
# Instead of processing 32 samples at once (OOM)
# Process 4 batches of 8 samples each
for i in range(4):  # accumulation_steps
    loss = model(batch_8_samples) / 4  # Scale loss
    loss.backward()  # Accumulate gradients
optimizer.step()  # Update after all 4 batches
```

#### Mixed Precision (BF16)
**Purpose**: Reduce memory usage and increase speed
```python
# SpecForge uses BF16 throughout
model = model.to(torch.bfloat16)  # Model weights in BF16
optimizer = BF16Optimizer(...)   # BF16-aware optimizer
```
**Implementation**: [../specforge/optimizer.py](../specforge/optimizer.py)

#### FSDP (Fully Sharded Data Parallel)
**Purpose**: Shard model parameters across GPUs to save memory
```python
# Traditional DP: Each GPU holds full model (high memory)
# FSDP: Each GPU holds 1/N of model parameters (low memory)
model = FSDP(model,
    sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
    mixed_precision=MixedPrecision(param_dtype=torch.bfloat16)
)
```
**SpecForge FSDP**: [../scripts/train_eagle3_online.py#L420-L430](../scripts/train_eagle3_online.py#L420-L430)

---

## Common Issues and Solutions

### 1. Out of Memory (OOM)
**Symptoms**: CUDA out of memory errors
**Solutions**:
- Reduce `--draft-micro-batch-size`
- Increase `--tp-size` for model sharding
- Enable gradient checkpointing
- Use smaller `--max-length`

### 2. Slow Training
**Symptoms**: Low GPU utilization, long iteration times
**Solutions**:
- Increase `--num-workers` for data loading
- Use `--draft-global-batch-size` that's multiple of GPU count
- Check network bandwidth between machines
- Profile with `--profile` flag

### 3. Communication Hangs
**Symptoms**: Training freezes during AllReduce
**Solutions**:
- Check NCCL environment: `export NCCL_DEBUG=INFO`
- Verify network connectivity between GPUs/nodes
- Increase `--dist-timeout`
- Use InfiniBand if available

### 4. Gradient Explosion/Vanishing
**Symptoms**: Loss becomes NaN or doesn't decrease
**Solutions**:
- Adjust `--learning-rate`
- Tune `--max-grad-norm` (gradient clipping)
- Check `--warmup-ratio`
- Verify data preprocessing

### 5. Memory Fragmentation
**Symptoms**: OOM despite apparent memory availability
**Solutions**:
- Set `torch.backends.cuda.matmul.allow_tf32 = True`
- Use `torch.cuda.empty_cache()` periodically
- Restart training with smaller batch size

---

## Performance Monitoring

### 1. Training Metrics
**Monitor these values**: [../scripts/train_eagle3_online.py#L541-L543](../scripts/train_eagle3_online.py#L541-L543)
- **Loss trends**: Should decrease steadily
- **Accuracy per position**: Each TTT step should improve
- **Learning rate**: Should follow warmup schedule
- **Gradient norms**: Should be stable, not exploding

### 2. System Metrics
**GPU Utilization**:
```bash
nvidia-smi dmon -s puct -i 0,1,2,3  # Monitor all GPUs
```

**Memory Usage**:
```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

**Network Usage** (for multi-node):
```bash
iftop -i eth0  # Monitor network interface
```

### 3. Profiling
**Enable SpecForge Profiling**: [../scripts/train_eagle3_online.py#L190-L193](../scripts/train_eagle3_online.py#L190-L193)
```bash
export SGLANG_TORCH_PROFILER_DIR=/path/to/profiles
python scripts/train_eagle3_online.py \
    --profile \
    --profile-start-step 30 \
    --profile-num-steps 4 \
    [other args...]
```

**Analyze Profiles**:
```python
import torch
trace = torch.profiler.load("/path/to/trace.json.gz")
print(trace.key_averages().table(sort_by="cuda_time_total"))
```

This comprehensive guide should help you understand and successfully implement distributed training with SpecForge!