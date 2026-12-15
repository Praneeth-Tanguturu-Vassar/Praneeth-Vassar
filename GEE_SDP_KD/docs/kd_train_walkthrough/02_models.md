# Phase 2 — Assembling the Masters (Sections 7 – 8)

## The Story

Now the lab is ready. The scientist brings in two people:

1. **The Master Geographer (Teacher)** — has spent years studying satellite images
   from Google Earth Engine. He is an expert. We will NOT let him learn anything
   new during this session. He is frozen — a read-only oracle who answers one
   question: "What is the 128-number embedding for this patch of land?"

2. **The Apprentice (Student)** — has the same brain architecture as the teacher,
   and starts with the teacher's exact knowledge (warm start). But he will be
   trained to understand SDP satellite data, which looks slightly different from
   GEE data. His weights change every training step.

Both share the same VGE-2 Encoder architecture, defined in `vge/model.py`.
The difference is **who can update their weights**.

---

## Section 7 — Teacher Model (Lines 309 – 327)

### Files involved

```
kd_train.py
└── teacher_model.py        ← TeacherModel class
    └── vge/model.py        ← Backbone class (the actual network)
```

### What `TeacherModel.__init__` does (teacher_model.py, in order)

```
Step 1  Resolve device  ("auto" → cuda / mps / cpu)
Step 2  Check checkpoint file exists  → FileNotFoundError if missing
Step 3  Build Backbone(max_sequence_length=36)
Step 4  Call backbone.load_base(checkpoint_path, strict=True)
           → reads "backbone" key from the .pt dict
           → loads all encoder + decoder weights
Step 5  Extract only the encoder:
           self.encoder = backbone.encoder   (decoder discarded)
Step 6  Freeze every parameter:
           for param in self.encoder.parameters():
               param.requires_grad_(False)
Step 7  Verify freeze:
           trainable = [n for n, p if p.requires_grad]
           → raises RuntimeError if ANY parameter is trainable
Step 8  Move to device + eval() mode
Step 9  Print total parameter count
```

### What `TeacherModel.forward` does

```
Input:   x (B,T,17), dw (B,T), latlons (B,2), months (B,T), band_mask (B,T,17)
         │
         ▼
@torch.no_grad()           ← even if caller forgets no_grad, teacher never builds graph
         │
         ▼
self.encoder(x, dw, latlons, months, band_mask)
         │
         ▼
Output:  teacher_emb (B, 128)   float32   DETACHED from computation graph
```

### The frozen-train() safety guard (teacher_model.py, lines 139-147)

```python
def train(self, mode=True):
    if mode:
        raise RuntimeError("Cannot set teacher to train mode ...")
    return super().train(False)
```

If any code accidentally calls `teacher.train()`, it raises immediately.
This prevents silent bugs where the teacher's BatchNorm/Dropout behavior changes.

### Line-by-line in kd_train.py (Section 7)

```
Line 313  teacher = TeacherModel(
Line 314      checkpoint_path = P["teacher_checkpoint"],   → "weights/base_weights.pt"
Line 315      device          = str(DEVICE),               → "cuda" or "cpu"
Line 316      max_sequence_length = TR.get("max_sequence_length", 36),
Line 317  )

Line 320  trainable_teacher = sum(1 for p in teacher.parameters() if p.requires_grad)
          → Count how many tensors still have requires_grad=True
Line 321-325  if trainable_teacher > 0: raise RuntimeError(...)
              → Fail fast if the teacher is not fully frozen
Line 326  print(f"Teacher trainable parameters: {trainable_teacher} (expected 0) ✓")
```

---

## Section 8 — Student Model (Lines 330 – 360)

### Files involved

```
kd_train.py
└── student_model.py        ← StudentModel class
    └── vge/model.py        ← Backbone class (same as teacher)
```

### What `StudentModel.__init__` does (student_model.py, in order)

```
Step 1  Resolve device
Step 2  Build Backbone(max_sequence_length=36, drop=0.0)
Step 3  Initialize weights:
           if teacher_checkpoint is not None:
               backbone.load_base(teacher_checkpoint, strict=True)
               → Student COPIES teacher weights exactly (warm start)
           else:
               Backbone already has Xavier random init from __init__
Step 4  Extract only the encoder:
           self.encoder = backbone.encoder   (decoder discarded)
Step 5  Count trainable vs frozen-by-design tensors:
           → trainable: all Linear/LayerNorm weights & biases
           → frozen by design: pos_embed (sinusoid table), month_embed
Step 6  Move to device + train() mode
Step 7  Print total and learnable parameter counts
```

### Warm start vs random start

```
student.init = "teacher"  (default, recommended)
─────────────────────────────────────────────────────
Student starts with teacher weights.
Both teacher and student produce IDENTICAL embeddings at step 0
IF they receive identical input. But SDP ≠ GEE preprocessing
(different cloud masking, different boxcar smoothing on S1),
so the same geographic pixel has DIFFERENT values → loss > 0 at step 0.

After training: student adjusts to SDP input distribution while
keeping embedding directions aligned with teacher.

student.init = "random"
─────────────────────────────────────────────────────
Student starts from Xavier random weights.
Loss at step 0 is large → strong gradient → fast early learning.
Takes longer to converge but avoids any concern about cold-start.
```

### Line-by-line in kd_train.py (Section 8)

```
Line 337  student_init = STU.get("init", "teacher")
          → Read "teacher" or "random" from config

Line 338-340  teacher_ckpt_for_student = (
                  P["teacher_checkpoint"] if student_init == "teacher" else None
              )
              → If warm start: pass the checkpoint path
              → If random start: pass None

Line 342  student = StudentModel(
Line 343      teacher_checkpoint = teacher_ckpt_for_student,
Line 344      device             = str(DEVICE),
Line 345      max_sequence_length = TR.get("max_sequence_length", 36),
Line 346  )

Line 358  trainable_student = sum(p.numel() for p in student.parameters()
                                  if p.requires_grad)
          → Count total trainable SCALAR values (not tensors — numel())
Line 359  print(f"Student trainable parameters: {trainable_student:,}")
```

---

## Teacher vs Student — Side-by-Side Comparison

```
                    TEACHER                      STUDENT
                    ───────────────────────────────────────────────────
Architecture        VGE-2 Encoder (128-d)        VGE-2 Encoder (128-d)
Weights loaded      best_weights_epoch_508.pt     Same checkpoint (warm start)
                                                   OR Xavier random
requires_grad       ALL False (frozen)             ALL True (trainable)
Mode                eval() — always               train() — always
Forward pass        @torch.no_grad()              Normal (builds comp. graph)
Gradients           None — never updated          Computed every step
Purpose             Produce TARGET embeddings     Learn to match teacher
```

---

## Checkpoint Loading — What's Inside `best_weights_epoch_508.pt`

```python
# The .pt file is a dict:
{
  "backbone": {
    "encoder.eo_patch_embed.S1.weight":   Tensor(128, 2),
    "encoder.eo_patch_embed.S1.bias":     Tensor(128,),
    "encoder.eo_patch_embed.S2_RGB.weight": Tensor(128, 3),
    # ... all encoder Linear/LayerNorm weights ...
    "decoder.decoder_embed.weight":       Tensor(128, 128),
    # ... all decoder weights ...
  },
  "max_sequence_length": 36,
  "epoch": 508,
}
```

`backbone.load_base()` reads the `"backbone"` key,
strips the `"encoder."` prefix, and loads only encoder weights.
The decoder weights are loaded into the Backbone but then discarded
when we do `self.encoder = backbone.encoder`.

---

## Phase 2 — Complete Flowchart

```
PHASE 1 complete (device=DEVICE, config=C)
  │
  ▼
[S7] Build TeacherModel
     │
     ├── Build Backbone(max_sequence_length=36)
     │   └── vge/model.py → Encoder + Decoder architecture
     │
     ├── Load "weights/base_weights.pt" into Backbone
     │   └── backbone.load_base(checkpoint_path, strict=True)
     │
     ├── Extract self.encoder = backbone.encoder
     │   (decoder discarded)
     │
     ├── Freeze: param.requires_grad_(False) for all params
     │
     ├── Verify: 0 trainable params (RuntimeError if not)
     │
     └── .to(DEVICE), .eval()
         ✓ teacher ready

[S8] Build StudentModel
     │
     ├── Build Backbone(max_sequence_length=36)
     │   └── vge/model.py → same architecture
     │
     ├── If student.init == "teacher":
     │       backbone.load_base(checkpoint_path, strict=True)
     │       → copies teacher weights exactly
     │   Else:
     │       Backbone already has Xavier random weights
     │
     ├── Extract self.encoder = backbone.encoder
     │   (decoder discarded)
     │
     ├── All params stay requires_grad=True (default)
     │
     └── .to(DEVICE), .train()
         ✓ student ready

  → PHASE 3 (data loading)
```
