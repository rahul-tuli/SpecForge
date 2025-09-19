# Training Algorithms

## Overview

SpecForge implements the Eagle3 algorithm with Test-Time Training (TTT) for speculative decoding. This document details the core training algorithms, loss functions, and optimization strategies used in both online and offline training pathways.

## Test-Time Training (TTT) Algorithm

### Conceptual Flow

```mermaid
graph TD
    A[Input Sequence] --> B[Extract/Load<br/>Hidden States<br/>3 Auxiliary Layers]

    B --> C[Project Hidden States<br/>3*D → D]

    C --> D[TTT Loop<br/>7 Iterations]

    subgraph "TTT Iteration"
        E[Embed Input Tokens]
        F[Concatenate<br/>Embeddings + Hidden States]
        G[Transformer<br/>Backbone Forward]
        H[Compute Logits]
        I[Calculate Loss<br/>& Accuracy]
        J[Update Hidden States]

        E --> F
        F --> G
        G --> H
        H --> I
        I --> J
    end

    D --> E
    J -->|Next Iteration| E
    J -->|Final| K[Aggregate Losses<br/>Weighted Sum]

    style B fill:#e3f2fd
    style D fill:#fff3e0
    style H fill:#fce4ec
    style K fill:#f3e5f5
```

### Core TTT Implementation

**Location**: `specforge/core/eagle3.py:232-285` (Online) and `397-440` (Offline)

```python
def forward(self, input_ids, attention_mask, loss_mask, ...):
    # Step 1: Prepare hidden states (from target model or pre-computed)
    hidden_states, target, loss_mask, input_ids = self._prepare_data(...)

    # Step 2: Handle vocabulary mapping
    target_p_padded, position_mask = _compute_target_p_padded(
        target=target,
        t2d=self.draft_model.t2d,
        loss_mask=loss_mask,
        length=self.length,
    )

    # Step 3: Project hidden states (3*D → D)
    hidden_states = self.draft_model.project_hidden_states(hidden_states)

    # Step 4: Setup attention and position
    if position_ids is None:
        position_ids = torch.arange(0, seq_length, device=hidden_states.device)
        position_ids = position_ids.unsqueeze(0).view(-1, seq_length)

    # Step 5: TTT Loop
    plosses = []
    acces = []
    cache_hidden = [[], []] if self.attention_backend == "sdpa" else None
    past_key_values = DynamicCache() if self.attention_backend == "flex_attention" else None

    for idx in range(self.length):  # Default: 7 iterations
        # 5.1: Get target for current step
        target_p = target_p_padded[:, idx : idx + seq_length, :]
        is_last = idx == self.length - 1

        # 5.2: Embed input tokens
        inputs_embeds = self.draft_model.embed_input_ids(input_ids)
        inputs_embeds = inputs_embeds.to(hidden_states.dtype)

        # 5.3: Run transformer backbone
        hidden_states_out = self.draft_model.backbone(
            input_embeds=inputs_embeds,
            hidden_states=hidden_states,
            cache_hidden=cache_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )

        # 5.4: Update hidden states for next iteration
        hidden_states = hidden_states_out

        # 5.5: Compute logits
        logits = self.draft_model.compute_logits(hidden_states)

        # 5.6: Calculate accuracy metrics
        with torch.no_grad():
            acces.append(
                _compute_metric_acc(
                    logits=logits,
                    target_p=target_p,
                    position_mask=position_mask,
                    loss_mask=loss_mask,
                )
            )

        # 5.7: Calculate loss (modifies logits in-place!)
        loss = LogSoftmaxLoss.apply(logits, target_p, position_mask)
        plosses.append(loss)

        # 5.8: Prepare for next iteration
        if not is_last:
            input_ids = padding(input_ids, left=False)
            position_mask = padding(position_mask, left=False)
            loss_mask = padding(loss_mask, left=False)

            # Update attention mask for causal relationships
            if self.attention_backend == "sdpa":
                self._update_attention_mask(attention_mask, seq_length, idx)

    return plosses, [], acces  # [] for vlosses (not used)
```

## Loss Functions

### 1. LogSoftmaxLoss

**Location**: `specforge/core/loss.py`

This is the core loss function for Eagle3 training, implementing efficient log-softmax computation:

```python
class LogSoftmaxLoss(torch.autograd.Function):
    """Custom autograd function for log-softmax loss with better memory efficiency."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, target_p: torch.Tensor, position_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of log-softmax loss.

        Args:
            logits: [batch_size, seq_len, vocab_size] - Model predictions
            target_p: [batch_size, seq_len, vocab_size] - Target probabilities (one-hot)
            position_mask: [batch_size, seq_len] - Valid positions mask

        Returns:
            loss: Scalar loss value
        """
        # Apply log-softmax to logits
        log_probs = F.log_softmax(logits, dim=-1)

        # Compute loss: -sum(target * log_prob)
        loss = -torch.sum(target_p * log_probs, dim=-1)

        # Apply position mask to exclude padding/invalid positions
        masked_loss = loss * position_mask

        # Average over valid positions
        total_loss = masked_loss.sum()
        num_valid = position_mask.sum()

        avg_loss = total_loss / (num_valid + 1e-8)  # Avoid division by zero

        # Save for backward pass
        ctx.save_for_backward(log_probs, target_p, position_mask)

        return avg_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        """
        Backward pass of log-softmax loss.

        Returns:
            grad_logits: Gradients with respect to logits
            None: No gradients for target_p and position_mask
        """
        log_probs, target_p, position_mask = ctx.saved_tensors

        # Compute gradients: d_loss/d_logits
        grad_logits = torch.exp(log_probs) - target_p

        # Apply position mask
        grad_logits = grad_logits * position_mask.unsqueeze(-1)

        # Scale by gradient from upstream
        num_valid = position_mask.sum()
        grad_logits = grad_logits * grad_output / (num_valid + 1e-8)

        return grad_logits, None, None
```

### 2. Weighted Loss Combination

TTT produces multiple losses (one per iteration), which are combined using exponential weighting:

```python
# specforge/core/eagle3.py:525-530 (Online training example)
def compute_weighted_loss(plosses: List[torch.Tensor]) -> torch.Tensor:
    """Combine TTT losses with exponential decay weighting."""
    ploss_weight = [0.8**i for i in range(len(plosses))]

    weighted_loss = sum([
        ploss_weight[i] * plosses[i]
        for i in range(len(plosses))
    ]) / args.draft_accumulation_steps

    return weighted_loss

# Example weights for 7 iterations:
# [1.0, 0.8, 0.64, 0.512, 0.4096, 0.32768, 0.262144]
# Early iterations weighted more heavily
```

## Vocabulary Mapping

### Target-to-Draft Mapping

The vocabulary mapping handles different vocabulary sizes between target and draft models:

```python
def _compute_target_p_padded(
    target: torch.Tensor,           # [B, S, target_vocab_size]
    t2d: torch.Tensor,              # [target_vocab_size] mapping
    loss_mask: torch.Tensor,        # [B, S] or [B, S, 1]
    length: int,                    # TTT length
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert target probabilities to draft vocabulary and create position masks.

    Returns:
        target_p_padded: [B, length+S-1, draft_vocab_size]
        position_mask: [B, length+S-1]
    """
    batch_size, seq_len, target_vocab_size = target.shape

    # Get unique draft tokens and create mapping
    draft_tokens = t2d[t2d >= 0]
    unique_draft_tokens, inverse_indices = torch.unique(draft_tokens, return_inverse=True)
    draft_vocab_size = len(unique_draft_tokens)

    # Map target logits to draft vocabulary
    target_mapped = target[..., t2d[t2d >= 0]]  # [B, S, num_mapped_tokens]

    # Aggregate probabilities for tokens that map to same draft token
    target_p = torch.zeros(batch_size, seq_len, draft_vocab_size, device=target.device)
    target_p.scatter_add_(dim=-1, index=inverse_indices.expand(batch_size, seq_len, -1), src=target_mapped)

    # Create padded targets for TTT iterations
    target_p_padded = torch.zeros(batch_size, length + seq_len - 1, draft_vocab_size, device=target.device)

    for i in range(length):
        target_p_padded[:, i:i+seq_len, :] = target_p

    # Create position mask
    if loss_mask.dim() == 3:
        loss_mask = loss_mask.squeeze(-1)  # [B, S, 1] → [B, S]

    position_mask = torch.zeros(batch_size, length + seq_len - 1, device=target.device)
    for i in range(length):
        position_mask[:, i:i+seq_len] = loss_mask

    return target_p_padded, position_mask
```

## Attention Mechanisms

### 1. SDPA Attention with TTT

For SDPA backend, attention masks are dynamically updated during TTT:

```python
def _update_attention_mask(self, attention_mask: torch.Tensor, seq_length: int, idx: int):
    """Update attention mask for TTT iteration."""
    # Create indices for current iteration
    ind = torch.arange(seq_length, device=attention_mask.device)
    ind0 = ind[idx:]      # Positions from current step onward
    ind1 = ind[:seq_length - idx]  # Positions from beginning

    # Mask future positions to maintain causality
    attention_mask[:, :, ind0, ind1] = torch.finfo(attention_mask.dtype).min
```

### 2. FlexAttention Integration

FlexAttention provides optimized attention for TTT patterns:

```python
# specforge/modeling/draft/flex_attention.py
def create_eagle3_attention_mask(seq_length: int, ttt_length: int):
    """Create attention mask optimized for Eagle3 TTT."""
    def eagle3_mask_fn(batch_idx, head_idx, seq_idx, kv_idx):
        # Implement causal mask with TTT-specific constraints
        return seq_idx >= kv_idx

    return create_block_mask(eagle3_mask_fn, seq_length, seq_length)
```

## Accuracy Metrics

### Position-wise Accuracy Calculation

```python
def _compute_metric_acc(
    logits: torch.Tensor,           # [B, S, V] - Model predictions
    target_p: torch.Tensor,         # [B, S, V] - Target probabilities
    position_mask: torch.Tensor,    # [B, S] - Valid positions
    loss_mask: torch.Tensor,        # [B, S] - Loss computation mask
) -> float:
    """Compute accuracy for current TTT iteration."""
    # Get predicted tokens
    pred_tokens = torch.argmax(logits, dim=-1)  # [B, S]

    # Get target tokens
    target_tokens = torch.argmax(target_p, dim=-1)  # [B, S]

    # Compute correct predictions
    correct = (pred_tokens == target_tokens).float()  # [B, S]

    # Apply masks
    if loss_mask.dim() == 3:
        loss_mask = loss_mask.squeeze(-1)

    valid_mask = position_mask * loss_mask  # [B, S]
    masked_correct = correct * valid_mask

    # Calculate accuracy
    num_correct = masked_correct.sum()
    num_total = valid_mask.sum()

    accuracy = (num_correct / (num_total + 1e-8)).item()

    return accuracy
```

## Optimization Strategy

### 1. Learning Rate Scheduling

**Location**: `specforge/lr_scheduler.py`

```python
class CosineAnnealingWarmupLR:
    """Cosine annealing with warmup for Eagle3 training."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lr = optimizer.param_groups[0]['lr']

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            # Linear warmup
            return self.base_lr * step / self.warmup_steps
        else:
            # Cosine annealing
            cosine_steps = step - self.warmup_steps
            cosine_total = self.total_steps - self.warmup_steps

            cosine_factor = 0.5 * (1 + math.cos(math.pi * cosine_steps / cosine_total))
            return self.base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * cosine_factor)
```

### 2. BF16 Optimizer

**Location**: `specforge/optimizer.py`

```python
class BF16Optimizer:
    """Optimizer with bfloat16 support and gradient clipping."""

    def __init__(self, model, lr: float, max_grad_norm: float, warmup_ratio: float, total_steps: int):
        # Filter parameters that require gradients
        param_groups = [
            {"params": [p for p in model.parameters() if p.requires_grad]}
        ]

        self.optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.01)
        self.scheduler = CosineAnnealingWarmupLR(
            self.optimizer,
            warmup_steps=int(warmup_ratio * total_steps),
            total_steps=total_steps,
        )
        self.max_grad_norm = max_grad_norm
        self.step_count = 0

    def step(self):
        """Perform optimization step with gradient clipping."""
        # Clip gradients
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for group in self.optimizer.param_groups for p in group["params"]],
                self.max_grad_norm
            )

        # Update parameters
        self.optimizer.step()
        self.optimizer.zero_grad()

        # Update learning rate
        self.step_count += 1
        current_lr = self.scheduler.get_lr(self.step_count)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_lr
```

## Training Loop Integration

### Gradient Accumulation with TTT

```python
# Training loop with gradient accumulation
for epoch in range(num_epochs):
    for batch_idx, data in enumerate(dataloader):
        # Forward pass through Eagle3 (returns multiple losses)
        plosses, _, acces = eagle3_model(
            input_ids=data["input_ids"],
            attention_mask=data["attention_mask"],
            loss_mask=data["loss_mask"],
        )

        # Compute weighted loss
        ploss_weight = [0.8**i for i in range(len(plosses))]
        weighted_loss = sum([
            ploss_weight[i] * plosses[i]
            for i in range(len(plosses))
        ]) / accumulation_steps

        # Backward pass
        weighted_loss.backward()

        # Step optimizer every accumulation_steps
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()

        # Log metrics
        for i, (loss, acc) in enumerate(zip(plosses, acces)):
            log_dict[f"train/ploss_{i}"] += loss.item() / accumulation_steps
            log_dict[f"train/acc_{i}"] += acc / accumulation_steps
```

## Performance Characteristics

### Memory Usage Patterns

1. **Peak Memory**: During forward pass when all TTT states are active
2. **Gradient Memory**: Proportional to TTT length × model size
3. **KV Cache**: Grows with sequence length and TTT iterations

### Computational Complexity

- **Time Complexity**: O(TTT_length × seq_length² × hidden_size)
- **Memory Complexity**: O(TTT_length × seq_length × hidden_size)
- **Scaling**: Linear with TTT length, quadratic with sequence length

## Hyperparameter Guidance

### Critical Parameters

| Parameter | Typical Range | Impact |
|-----------|---------------|---------|
| `ttt_length` | 5-10 | Training quality vs. speed |
| `learning_rate` | 1e-5 to 5e-4 | Convergence speed |
| `max_grad_norm` | 0.5-2.0 | Training stability |
| `warmup_ratio` | 0.01-0.05 | Initial stability |

### TTT Length Selection

```python
# Rule of thumb for TTT length selection
def suggest_ttt_length(model_size: str) -> int:
    """Suggest TTT length based on model size."""
    size_map = {
        "small": 5,   # < 1B parameters
        "medium": 7,  # 1B-10B parameters
        "large": 10,  # > 10B parameters
    }
    return size_map.get(model_size, 7)
```

## Next Steps

- **Code Navigation**: See [Code Navigation Guide](./07_code_navigation.md) for detailed file-by-file exploration