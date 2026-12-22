# Why Noise Is Needed and How to Introduce It

## 1. The Core Problem

The teacher model was trained to **epoch 508** with MAE-style self-supervised
learning on GEE data. It is a sharp, stable, well-converged model.
Its internal manifold is a tight, well-organized 128-d embedding space.

When the student is warm-started from teacher weights:

```
Student weights = Teacher weights (identical copy)

Teacher(SDP_pixel) → 128-d vector A
Student(SDP_pixel) → 128-d vector B

Since weights are identical and inputs are very similar:
  cosine_similarity(A, B) ≈ 0.9999

KD loss = 1 - 0.9999 = 0.0001   ← extremely small

Gradient of loss w.r.t. student weights ∝ loss magnitude

Tiny loss → tiny gradients → student barely updates → NO real domain adaptation
```

The student is sitting in the **exact same basin of attraction** as the teacher.
It can achieve near-zero loss WITHOUT ever truly adapting to the SDP distribution.
It just acts as a copy of the teacher, which defeats the purpose of KD.

---

## 2. What "Adapting to SDP" Actually Means

The student needs to learn:

```
GEE-processed pixel (Cloud Score+ masked, Sentinel-2 BOA ×10000)
              → Teacher embedding direction D

SDP-processed pixel (SCL masked, same location, same date)
              → Should also map to direction D (or very close)

The two pixel values DIFFER because:
  - Different cloud masking (SCL reject classes vs cs_cdf ≥ 0.6)
  - Different compositing timing within the dekad
  - Possible BOA offset differences
  - Different boxcar smoothing for S1

The student's EO patch embed Linear layers must SHIFT
to map from SDP pixel values → same embedding space as GEE pixel values.

But if the student starts at teacher weights and loss is 0.0001,
the EO embed layers barely move → student never learns the SDP mapping.
```

---

## 3. Why Noise Creates the Learning Signal

When we perturb the student's weights away from the teacher's weights:

```
Student weights = Teacher weights + small noise

Student(SDP_pixel) → 128-d vector B'   (now DIFFERENT from teacher's A)

cosine_similarity(A, B') ≈ 0.95   ← meaningful loss!

KD loss = 1 - 0.95 = 0.05

Gradient is now 500× larger → student actually updates its weights.

The gradient DIRECTION pulls the student toward:
  "produce the same embedding as the teacher for SDP inputs"

This is exactly the domain adaptation we want.
```

---

## 4. The Four Methods — Comparison

```
Method              Where noise is added     When it acts       Risk      Power
────────────────────────────────────────────────────────────────────────────────
A. Dropout          Student forward pass     Every training     Low       Medium
                    (hidden states)          step (ongoing)
B. Weight           Student parameters       Once at init       Low-Med   High
   perturbation     (after weight copy)
C. EO layer         Only the first Linear    Once at init       Medium    Very high
   re-init          per band group (9 layers)
D. Temporal         Student input            Every training     Med-High  High
   masking          (mask random timesteps)  step (ongoing)
```

---

## 5. Each Method Explained

### Method A — Dropout (drop parameter, already in architecture)

```
The Encoder and Block classes already accept a `drop` parameter (default 0.0).
Teacher runs at eval() → no dropout → deterministic output.
Student runs at train() with drop=0.1 → 10% of hidden states randomly zeroed → stochastic output.

Effect:
  Teacher(x) → fixed vector A   (always the same)
  Student(x) → random vector B  (different each forward pass)
  → loss is non-zero even with identical weights + identical input
  → gradient is non-zero from step 0

What drop does inside the model:
  Mlp.forward():    fc1 → GELU → Dropout(0.1) → fc2 → Dropout(0.1)
  Attention.forward(): proj_drop → Dropout(0.1) on output projection

Advantage: Already supported. Zero code change — just pass drop=0.1 to StudentModel.
Risk: Low. Well-understood regularization technique.
Recommended value: 0.1 (10%). Max 0.3 — beyond that, training becomes too noisy.
```

### Method B — Gaussian Weight Perturbation

```
After copying teacher weights into student:
  for each learnable parameter p in student:
      std_p = p.data.std()           → standard deviation of this param tensor
      p.data += σ × std_p × randn()  → add Gaussian noise proportional to param scale

This pushes each parameter slightly away from the teacher's value.
The perturbation is proportional to each parameter's own scale (σ × std),
so it is "fair" across layers with very different magnitudes.

Effect:
  Initial cosine loss jumps from 0.0001 → ~0.01 to 0.05
  → 100–500× larger gradient at step 0

σ values and their effects:
  σ = 0.001  → loss ≈ 0.001  (barely noticeable, too small)
  σ = 0.01   → loss ≈ 0.01   (small but meaningful)
  σ = 0.02   → loss ≈ 0.02-0.05  (recommended sweet spot)
  σ = 0.05   → loss ≈ 0.05-0.10  (aggressive, risk of slow convergence)
  σ = 0.1    → loss ≈ 0.1-0.5   (too large — same as random init)

Advantage: Clean, one-time, controlled. No architectural change needed.
Risk: Low-Medium. σ=0.02 is safe.
Where to add: student_model.py, after backbone.load_base(), before encoder extraction.
```

### Method C — EO Embed Layer Re-initialization

```
The EO patch embed layers are the FIRST layers the student applies to the raw
band values. They are the most responsible for the GEE↔SDP distribution gap:
  eo_patch_embed["S1"]          Linear(2 → 128)
  eo_patch_embed["S2_RGB"]      Linear(3 → 128)
  eo_patch_embed["S2_Red_Edge"] Linear(3 → 128)
  eo_patch_embed["S2_NIR_10m"]  Linear(1 → 128)
  eo_patch_embed["S2_NIR_20m"]  Linear(1 → 128)
  eo_patch_embed["S2_SWIR"]     Linear(2 → 128)
  eo_patch_embed["ERA5"]        Linear(2 → 128)
  eo_patch_embed["SRTM"]        Linear(2 → 128)
  eo_patch_embed["NDVI"]        Linear(1 → 128)

Strategy: Reset ONLY these 9 layers to Xavier random initialization.
Keep all attention, MLP, LayerNorm, and embedding layers from the teacher.

Rationale:
  Attention/MLP layers encode the STRUCTURAL patterns (temporal dynamics,
  cross-band relationships). These are domain-agnostic — they're the same
  for GEE and SDP data.

  EO embed layers encode the VALUE MAPPING from raw band values → token space.
  These are domain-specific — they learned GEE-distributed values and need to
  re-learn SDP-distributed values.

Effect:
  Very large initial loss (0.3–0.8) on the EO bands
  But attention/transformer structure is preserved → converges faster than random init
  Student MUST learn the SDP value mapping from scratch → true domain adaptation

Risk: Medium. The EO embed layers are the most impactful layers.
  If the SDP and GEE distributions are VERY different, this is the right choice.
  If they are similar (< 10% value difference on average), this is too aggressive.
```

### Method D — Temporal Masking (MAE-style input noise)

```
During student training, randomly mask P% of timesteps:
  mask_prob = 0.3   (mask 30% of T timesteps)
  For each training step, randomly select ~0.3 × T timestep indices.
  Set x[:, masked_timesteps, :] = 0.0
  Set band_mask[:, masked_timesteps, :] = 1.0  (mark as hidden)

Effect:
  Teacher sees FULL input → produces complete embedding
  Student sees PARTIAL input → must produce same 128-d embedding
  → Larger gap → larger loss → stronger gradient

This is exactly the same idea as the original MAE pretraining of VGE-2.
The model was trained to produce meaningful embeddings from incomplete inputs.
Applying masking to the student during KD reinforces this.

Bonus: Temporal masking also trains the student to handle missing data better,
which is realistic for SDP data (some dekads may have no cloud-free S2 images).

Risk: Medium-High. Masking too many timesteps (>50%) degrades quality.
Recommended: 20–35% masking rate.
Where to add: a custom collate function in data/pixel_store.py
              OR in the training loop in kd_train.py before the student forward pass.
```

---

## 6. The Recommended Plan

### Tier 1 — Safe, Start Here (Minimal Code Change)

**Implement Method A + Method B together.**

This is the recommended first experiment:

```
student.drop: 0.1          → dropout noise during every training step
student.noise_scale: 0.02  → weight perturbation at initialization
```

Expected initial loss: ~0.02–0.05 (vs 0.0001 without noise)
Expected final loss: same target (< 0.001) but reached with real weight updates

### Tier 2 — If Tier 1 Is Not Enough

If after 50 epochs the student eval metrics (bacc, eff_rank) are still far
below the teacher baseline:

**Add Method C: Re-initialize EO embed layers.**

This forces the student to truly relearn the SDP value mapping.

### Tier 3 — If You Want the Strongest Signal

**Add Method D: Temporal masking (30% rate)** to Tier 1 or Tier 2.

---

## 7. Where Each Change Happens in the Codebase

### Change 1: configs/kd_sdp.yaml — Add two new config keys

```yaml
student:
  init:        "teacher"
  drop:        0.1          ← NEW: dropout rate for student transformer blocks
  noise_scale: 0.02         ← NEW: Gaussian weight perturbation σ
  reinit_eo:   false        ← NEW: set true for Method C (EO layer re-init)
```

### Change 2: student_model.py — Apply perturbation after weight copy

```
In StudentModel.__init__, after backbone.load_base(...):

  if noise_scale > 0.0:
      for name, param in backbone.encoder.named_parameters():
          if param.requires_grad:
              std = param.data.std()
              param.data.add_(noise_scale * std * torch.randn_like(param.data))
      print(f"  Applied weight perturbation σ={noise_scale} ✓")

  if reinit_eo:
      for g in backbone.encoder.eo_patch_embed.values():
          nn.init.xavier_uniform_(g.weight)
          nn.init.zeros_(g.bias)
      print(f"  Re-initialized all EO embed layers (Xavier) ✓")
```

### Change 3: student_model.py — Pass drop from config

```
In StudentModel.__init__:
  backbone = Backbone(max_sequence_length=max_sequence_length, drop=drop)
                                                               ↑
                                                  Already a parameter, just pass it.
                                                  Currently hardcoded to 0.0.
```

### Change 4: kd_train.py — Read new config keys and pass to StudentModel

```
In Section 8 (Student Model Setup):
  student = StudentModel(
      teacher_checkpoint = teacher_ckpt_for_student,
      device             = str(DEVICE),
      max_sequence_length = TR.get("max_sequence_length", 36),
      drop               = STU.get("drop", 0.0),         ← NEW
      noise_scale        = STU.get("noise_scale", 0.0),  ← NEW
      reinit_eo          = STU.get("reinit_eo", False),  ← NEW
  )
```

### Optional Change 5: kd_train.py — Temporal masking in the training batch loop

```
In Section 13, inside the batch loop, before the student forward pass:

  if mask_prob > 0:
      T = x.shape[1]
      n_mask = max(1, int(mask_prob * T))
      for b in range(x.shape[0]):                      # per pixel
          mask_idx = torch.randperm(T)[:n_mask]
          x[b, mask_idx, :]         = 0.0
          band_mask[b, mask_idx, :] = 1.0

  student_emb = student(x, dw, latlon, months, band_mask)
  # Note: teacher STILL gets the ORIGINAL unmasked x (teacher_emb computed before)
```

Add `mask_prob` to config under `student:`:
```yaml
student:
  mask_prob: 0.30   ← optional temporal masking (0.0 = disabled)
```

---

## 8. Expected Behavior After Each Tier

### Without noise (current)
```
Epoch 0:  loss = 0.0001,  cos_sim = 0.9999
Epoch 50: loss = 0.00005, cos_sim = 0.99995  ← barely moved
Result:   Student ≈ Teacher (no real domain adaptation)
eff_rank: may be HIGHER than teacher baseline (student = teacher, good structure)
bacc:     close to teacher baseline
Problem:  Student can't generalize to new SDP tiles the teacher never saw
```

### With Tier 1 (drop=0.1 + noise_scale=0.02)
```
Epoch 0:  loss = 0.03,   cos_sim = 0.97
Epoch 10: loss = 0.005,  cos_sim = 0.995  ← meaningful learning
Epoch 50: loss = 0.0005, cos_sim = 0.9995 ← well-converged
Result:   Student has genuinely adapted EO embed weights to SDP distribution
eff_rank: close to teacher (good)
bacc:     close to or above teacher
```

### With Tier 2 (+ reinit_eo=true)
```
Epoch 0:  loss = 0.4–0.6,  cos_sim = 0.5–0.6  ← large gap
Epoch 10: loss = 0.05,     cos_sim = 0.95
Epoch 50: loss = 0.002,    cos_sim = 0.998
Result:   EO embed layers fully retrained for SDP. Strongest domain adaptation.
Need more epochs (80–150) to fully converge.
```

---

## 9. What NOT to Add as Noise

```
DO NOT add noise to the TEACHER.
  Teacher must stay frozen and deterministic.
  Any randomness in teacher output makes the target embedding noisy → training diverges.

DO NOT perturb pos_embed or month_embed.
  These are fixed sinusoidal tables (requires_grad=False).
  They define the temporal positional structure — perturbing them breaks the
  model's ability to encode time correctly.

DO NOT add input noise to x (raw band values) without masking band_mask too.
  If you add random noise to x but don't update band_mask, the model treats
  noise-contaminated values as valid observations. Use temporal masking (Method D)
  which correctly updates band_mask along with x.

DO NOT use very large noise (σ > 0.1 or drop > 0.3).
  Defeats the warm-start benefit entirely.
  Student ends up in the same situation as random initialization but with
  worse behavior because the random noise is not Xavier-calibrated.
```

---

## 10. Summary Table

| Method | Config key | Default | Recommended | Acts at |
|---|---|---|---|---|
| A: Dropout | `student.drop` | 0.0 | 0.1 | Every training step |
| B: Weight perturbation | `student.noise_scale` | 0.0 | 0.02 | Initialization only |
| C: EO layer re-init | `student.reinit_eo` | false | false (try if A+B not enough) | Initialization only |
| D: Temporal masking | `student.mask_prob` | 0.0 | 0.0 (optional, add if needed) | Every training step |

**Start with A + B. Add C or D only if eval metrics don't improve.**

---

## 11. How to Verify Noise Is Working

After adding noise, check the first few lines of training output:

```
# GOOD — with noise:
EPOCH 0000:
  ep=0000 | batch=0000 | loss=0.031422 | cos_sim=0.9686  ← meaningful initial loss

# BAD — without noise (original problem):
EPOCH 0000:
  ep=0000 | batch=0000 | loss=0.000089 | cos_sim=0.9999  ← near-zero, no learning
```

Also check `base_eval.json` after 50 epochs by comparing:
- Student eff_rank vs Teacher eff_rank → should be within 20% of teacher
- Student bacc vs Teacher bacc → should be within 10% of teacher

If student bacc is MUCH lower than teacher, the student hasn't adapted → try Tier 2.
