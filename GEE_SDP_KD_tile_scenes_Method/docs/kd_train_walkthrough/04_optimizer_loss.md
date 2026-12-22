# Phase 4 — Learning Machinery (Sections 10 – 11)

## The Story

The student is built, the data is loaded. Now we set up the **learning mechanics**:

- **The optimizer** decides HOW the student's weights change after every batch
  (which direction to move each weight, and by how much).
- **The LR schedule** decides HOW FAST the student learns: very slowly at first
  (warmup), then at full speed, then gradually slowing down toward the end
  (cosine annealing).
- **The loss function** measures HOW WRONG the student is on each batch —
  the number that the optimizer tries to minimize.

---

## Section 10 — Optimizer and LR Scheduler (Lines 400 – 418)

### Files involved

```
kd_train.py   (optimizer and schedule are built here, in-line, no extra file)
configs/kd_sdp.yaml → optimizer section
```

### The Optimizer — AdamW

```
Line 400  optimizer = torch.optim.AdamW(
Line 401      student.parameters(),            → only student params (not teacher!)
Line 402      lr           = OPT["lr"],         → peak learning rate (default 0.0001)
Line 403      weight_decay = OPT.get(..., 0.05),→ L2 penalty on weights (regularization)
Line 404      betas        = tuple(OPT.get(..., [0.9, 0.95])),
Line 405  )
```

**What AdamW does:**
- Keeps an exponential moving average of the gradient (momentum, controlled by `betas[0]`)
- Keeps an exponential moving average of the squared gradient (adaptive scale, `betas[1]`)
- Divides the gradient by its own recent magnitude → big gradient = small step
- Adds weight decay DIRECTLY to the weights (not mixed with the gradient like Adam)

```
update rule per parameter:
  m_t = 0.9 * m_{t-1} + 0.1 * grad          # momentum
  v_t = 0.95 * v_{t-1} + 0.05 * grad²       # adaptive scale
  param = param - lr * m_t / sqrt(v_t + ε) - lr * weight_decay * param
```

**Why AdamW for transformers?**
Transformers have many parameters with very different gradient scales (e.g., the
first Linear layer vs the final LayerNorm). AdamW adapts the step size per parameter,
which makes it much more stable than SGD for these models.

---

### The LR Schedule — Cosine with Linear Warmup

This is **not** a PyTorch scheduler object — it is computed manually inside
the batch loop (Section 13) using the `step` counter. Here in Section 10 we
only compute the constants.

```
Line 407  total_steps  = TR["epochs"] * len(train_loader)
          → e.g. 50 epochs × 312 steps/epoch = 15600 total steps

Line 408  warmup_steps = max(1, int(TR.get("warmup_frac", 0.05) * total_steps))
          → warmup_frac=0.05 → 5% of total steps = 780 warmup steps
          → max(1, ...) ensures at least 1 warmup step

Line 409  CLIP_GRAD = OPT.get("clip_grad_norm", 1.0)
          → stored here, applied in the batch loop
```

### LR Schedule Diagram

```
LR
▲
│         ╭──────────────────────────────╮
│        /                               ╲
│       /                                 ╲
│      /                                   ╲
│     /                                     ╲
│    /                                       ╲──────
│   /                                                ╲
│──/                                                  ╲──
└───────────────────────────────────────────────────────► step
  0     warmup   peak                           total
        steps    LR                             steps

Phase 1: LINEAR WARMUP (steps 0 → warmup_steps)
  lr_scale = (step + 1) / warmup_steps
  LR grows from ~0 to OPT["lr"]

Phase 2: COSINE DECAY (steps warmup_steps → total_steps)
  progress = (step - warmup_steps) / (total_steps - warmup_steps)
  lr_scale = 0.5 * (1 + cos(π × progress))
  LR decreases from OPT["lr"] to ~0

Applied every batch step (not every epoch):
  for g in optimizer.param_groups:
      g["lr"] = OPT["lr"] * lr_scale
```

**Why warmup?**
When the student's weights are freshly initialized (even from teacher weights +
SDP data), the initial gradients can be large and noisy. Starting with a tiny LR
and ramping up prevents the first few steps from overshooting and destabilizing
the learned weights.

**Why cosine decay?**
As training progresses, the loss surface near the minimum becomes flatter.
A smaller LR makes finer adjustments possible, reducing overfitting to the
last few batches.

### Gradient Clipping

```
Line 409  CLIP_GRAD = OPT.get("clip_grad_norm", 1.0)
```

Applied in the batch loop (Section 13):
```
grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), CLIP_GRAD)
```

If the total gradient norm exceeds `CLIP_GRAD`, all gradients are scaled down
proportionally so the norm equals exactly `CLIP_GRAD`. This prevents "gradient
explosions" (a single bad batch sending the weights far off course).

---

## Section 11 — Loss Function (Lines 424 – 434)

### Files involved

```
kd_train.py
└── kd_loss.py   ← KDLoss class
```

### What `KDLoss` does (kd_loss.py)

```
Line 428  kd_loss_fn = KDLoss(
Line 429      loss_type     = LSS.get("type", "cosine"),          → "cosine"
Line 430      cosine_weight = LSS.get("cosine_weight", 1.0),
Line 431      mse_weight    = LSS.get("mse_weight", 0.0),
Line 432  )
```

The `KDLoss.__call__` method (called as `kd_loss_fn(student_emb, teacher_emb)`) does:

```
Step 1  t = teacher_emb.detach()    → cut teacher from gradient graph
        (even if teacher is already frozen, this double-protects)

Step 2  if loss_type == "cosine":
            return cosine_distillation_loss(student_emb, t)
        elif loss_type == "mse":
            return mse_distillation_loss(student_emb, t)
        else:   # "combined"
            return cosine_weight * cosine_loss + mse_weight * mse_loss
```

---

### The Three Loss Functions

#### Cosine Distillation Loss (DEFAULT — recommended)

```
loss = mean(1 - cosine_similarity(student_emb, teacher_emb))

Where cosine_similarity between two vectors A and B:
  = dot(A, B) / (|A| × |B|)
  = 1  when A and B point in EXACTLY the same direction
  = 0  when A and B are perpendicular
  = -1 when A and B point in OPPOSITE directions

So:
  loss = 1 - cosine_sim
  = 0 when student and teacher embeddings align perfectly
  = 2 when they are perfectly anti-aligned (worst case)

Range: [0, 2]
```

**Why cosine over MSE?**
The student's embedding SCALE (how long the vector is) may naturally drift
from the teacher's as training adapts it to SDP data. That's fine — only the
DIRECTION matters for downstream tasks like similarity search.
Cosine loss ignores magnitude. MSE loss punishes magnitude differences.

#### MSE Distillation Loss (alternative)

```
loss = mean((student_emb - teacher_emb)²)
     = mean squared L2 distance in 128-d embedding space

Range: [0, ∞)
Problem: If student has teacher weights AND identical input → loss = 0 → no gradient.
         SDP ≠ GEE preprocessing means this doesn't happen in practice, but it's
         riskier than cosine.
```

#### Combined Loss (optional)

```
loss = cosine_weight × cosine_loss + mse_weight × mse_loss
     = 1.0 × cosine + 0.0 × mse   (default: same as cosine)
```

---

### Loss Value Interpretation

```
Value                What it means
──────────────────────────────────────────────────────────────────
0.000000             Perfect — student embedding == teacher direction
0.000001–0.001       Excellent alignment (typical early training with warm start)
0.001–0.01           Good alignment (typical mid-training)
0.01–0.1             Partial alignment (early training, random init)
0.5–2.0              Poor alignment (bad init, wrong preprocessing, bugs)

cos_sim shown in logs = 1 - loss_value
  cos_sim = 0.9999  → loss ≈ 0.0001  (excellent)
  cos_sim = 0.99    → loss ≈ 0.01    (good)
  cos_sim = 0.5     → loss ≈ 0.5     (poor)
```

---

## Phase 4 — Complete Flowchart

```
PHASE 3 complete (dataset loaded, train_loader ready)
  │
  ▼
[S10] Build AdamW optimizer
      └── student.parameters() only  (teacher excluded)
      │
      Compute schedule constants:
      ├── total_steps  = epochs × steps_per_epoch
      ├── warmup_steps = int(warmup_frac × total_steps)
      └── CLIP_GRAD    = clip_grad_norm from config
  │
  ▼
[S11] Build KDLoss
      └── loss_type = "cosine"  (from config)
      │
      kd_loss_fn(student_emb, teacher_emb) will compute:
      └── mean(1 - cosine_similarity(student_emb, teacher_emb.detach()))

  → PHASE 5 (resume + baseline)
```
