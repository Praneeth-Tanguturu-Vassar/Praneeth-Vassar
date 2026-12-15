# Fine-Tuning Guide — What to Change, What Not to Change, and Why

This is the most important document if you are adjusting the training or
adapting the pipeline to new data or a new region.

---

## 1. The Three Rules Before You Change Anything

```
RULE 1: NEVER change vge/model.py or vge/constants.py.
        The teacher checkpoint encodes these architectures and statistics.
        Any change breaks checkpoint loading or produces silently wrong embeddings.

RULE 2: Keep T consistent.
        T = n_months × 3 (dekad passes per month).
        GEE extraction and SDP preparation must produce the SAME T.
        kd_train.py uses max_sequence_length ≥ T in the config.

RULE 3: Save config.yaml inside every run_dir.
        kd_train.py copies the config automatically.
        Always check runs/<run_name>/config.yaml to know what produced a checkpoint.
```

---

## 2. What to Tune for Better Training — Priority Order

### Priority 1 — Learning Rate (optimizer.lr)

The single most impactful parameter. Start at the default and adjust based on:

```
Symptom → Diagnosis → Fix

Loss spikes or oscillates badly in first 10 epochs:
  → LR too high
  → Reduce to 1e-5 (divide by 10)

Loss barely decreases over 20 epochs (stuck > 0.01):
  → LR too low OR not enough data
  → Increase to 5e-4 (multiply by 5)
  → Also check: is batch_size too small causing noise?

Loss decreases fast in first 10 epochs, then plateaus:
  → Normal. This is what cosine annealing handles.
  → Run more epochs if still improving slowly.

grad_norm always = exactly 1.0 (always clipped):
  → Gradients are exploding. LR too high.
  → Reduce LR to 1e-5.
  → Also increase warmup_frac to 0.10.

grad_norm always < 0.01 (tiny gradients):
  → Learning very slowly. LR too low OR loss near minimum already.
  → If cos_sim > 0.999, training is essentially done.
  → If cos_sim < 0.99, increase LR.
```

### Priority 2 — Number of Epochs (training.epochs)

```
How to decide: watch the cos_sim_mean column in train_log.jsonl.

Stop when: delta cos_sim < 0.0001 for 10 consecutive epochs.

Practical schedule:
  Run 50 epochs → check cos_sim_mean trend.
  If still improving: resume with --resume and run 50 more.
  If plateaued: stop.

Minimum meaningful training: ~20 epochs with warm start.
Maximum useful: rarely more than 150 epochs.
```

### Priority 3 — Batch Size (training.batch_size)

```
Current default: 128

Increase to 256 or 512 if:
  → You have a GPU with ≥ 16 GB VRAM
  → Training is noisy (loss curve has big spikes)
  → Adjust: lr = old_lr × sqrt(new_batch / old_batch)
            128 → 512: lr = 1e-4 × sqrt(4) = 2e-4

Decrease to 64 if:
  → CUDA OOM error
  → Adjust: lr = 1e-4 × sqrt(0.5) = 7e-5

The relationship between batch size and learning rate is called "linear scaling rule":
  larger batch → less noisy gradient → can afford higher LR.
```

### Priority 4 — Loss Type (loss.type)

```
Default: "cosine" — almost always the right choice.

Switch to "combined" (cosine_weight=1.0, mse_weight=0.5) if:
  → mean_norm in evaluate_encoder is collapsing toward 0
  → (embedding vectors are shrinking in magnitude)
  → MSE loss penalizes magnitude drift and prevents this.

Switch to "mse" only if:
  → cosine loss = 0.000000 from step 0 AND never changes
  → (this means inputs are identical on both sides — no domain gap)
  → MSE will be non-zero because magnitudes may differ.
```

### Priority 5 — Student Initialization (student.init)

```
Default: "teacher" (warm start)

Switch to "random" if:
  → loss = 0.000000 from step 0 AND it stays 0 (zero gradient)
    → This means your SDP and GEE preprocessing are IDENTICAL.
    → Random init forces the student to learn from scratch → non-zero loss.

Keep "teacher" if:
  → loss > 0.000001 from step 0 (expected with SDP ≠ GEE preprocessing)
  → Warm start is always better when there IS a domain gap.
```

---

## 3. Data Quality Checks Before Training

### Check 1 — Number of shards

```bash
ls data/sdp_shards/*.npz | wc -l
```
If < 10 shards, training is likely to overfit badly. Aim for 50+ shards.

### Check 2 — Nodata contamination

```bash
python check_nodata.py
```
If any shard has -9999 values in `x`: your SDP GeoTIFFs have nodata bleeding through.
Fix: add explicit nodata masking in `file_io.py` (note: SCL_REJECT is now `{8,9}` only, so -9999 nodata must be caught via `src_nodata` in `read_to_grid`, not via SCL_REJECT).

### Check 3 — T consistency

```bash
python -c "
import numpy as np, glob
Ts = {np.load(f)['x'].shape[1] for f in glob.glob('data/sdp_shards/**/*.npz', recursive=True)}
print('T values in sdp_shards:', Ts)
Ts = {np.load(f)['x'].shape[1] for f in glob.glob('data/gee_shards/**/*.npz', recursive=True)}
print('T values in gee_shards:', Ts)
"
```
Both must have the SAME single T value.
If sdp_shards has T=18 but gee_shards has T=36, there is a mismatch in the number of months extracted.

### Check 4 — Normalization sanity

```bash
python -c "
import numpy as np
z = np.load('data/sdp_shards/<any_shard>.npz')
x = z['x']
print('x min:', x.min(), 'x max:', x.max())
print('VV min:', x[:,:,0].min(), 'VV max:', x[:,:,0].max())
"
```
VV values should be in dB range (roughly -30 to 0).
If you see values like -1 to 1, the shard has already been normalized → double normalize bug.

---

## 4. Monitoring Training — What to Watch

### During Training (terminal output)

```
Per-batch:
  loss     → should decrease over time (target < 0.001 after warm-up)
  cos_sim  → should increase toward 1.0
  lr       → verify schedule is working (warmup phase then decay)
  grad_norm → should be < 1.0 most of the time (if always = 1.0, LR too high)

Per-epoch:
  Mean loss    → smoothed loss; look for monotonic decrease
  Mean cos_sim → smoothed; look for increase toward 1.0
```

### Encoder Quality Eval (every eval_every epochs)

```
eff_rank  → How many dimensions being used (max=128)
            Good: close to teacher baseline (e.g. 40–60)
            Bad: much lower than teacher (e.g. <10) → embedding collapse

bacc      → Balanced accuracy of 5-NN using DW class as proxy label
            Good: close to or above teacher baseline
            Bad: much lower → embeddings don't cluster by land cover

eta2      → Fraction of variance explained by DW class
            Good: close to teacher
            Bad: near 0 → random embeddings (no land-cover structure)

mean_norm → Average L2 norm of embedding vectors
            Good: stable and close to teacher baseline
            Warn: → 0 (norm collapse), or >> teacher (magnitude explosion)
```

### After Training (train_log.jsonl)

```bash
# Plot loss curve
python -c "
import json
records = [json.loads(l) for l in open('runs/kd_sdp_run1/train_log.jsonl')]
for r in records:
    print(f\"epoch={r['epoch']:03d} loss={r['loss']:.6f} cos_sim={r['cos_sim_mean']:.4f}\")
"
```

---

## 5. What NOT to Change — Hard Constraints

### Architecture (vge/model.py)

```
DO NOT change:
  embedding_size = 128      → dimension of all linear layers
  depth = 2                 → number of transformer blocks
  num_heads = 8             → attention heads
  mlp_ratio = 4             → MLP hidden size = 128 × 4 = 512
  channel_embed_ratio = 0.25 → 32-d channel embedding
  month_embed_ratio = 0.25   → 32-d month encoding
  max_sequence_length = 36   → positional table size

If you change any of these, the teacher checkpoint cannot load
(key mismatch or shape mismatch in load_state_dict).
```

### Normalization (vge/constants.py)

```
DO NOT change:
  BAND_MEAN, BAND_STD, BAND_GROUPS

These are the exact statistics used to train the teacher.
The teacher's Linear layers encode these statistics in their weights.
If you change BAND_MEAN by even a tiny amount:
  normalized_input ≠ teacher's expected input
  → teacher produces wrong embeddings
  → KD loss does not reflect actual quality
```

### max_sequence_length

```
training.max_sequence_length in config: can only be DECREASED, not increased.

The checkpoint was trained with max_sequence_length=36.
The positional table (pos_embed) has 36 rows.
Setting max_sequence_length=48 would require a 48-row table → load fails.

You CAN set max_sequence_length=12 (use only 12 rows of the 36-row table).
This is fine as long as T in your shards is ≤ 12.
```

---

## 6. Adapting to a New Region or New Time Window

### New Region (e.g. Telangana instead of Andhra Pradesh)

```
1. Edit configs/kd_sdp.yaml → region.bbox or region.vector
   → new bounding box or new shapefile

2. Edit sdp.district: "telangana"

3. Re-run gee_extract.py with the new bbox → new gee_shards/

4. Re-run prepare_sdp_geotiff.py with new s2_root/s1_root
   pointing to Telangana data → new sdp_shards/

5. Re-run kd_train.py with new run_dir
   → new student checkpoint

Nothing in vge/ needs to change.
```

### New Time Window (e.g. 6-month Rabi instead of 12-month)

```
1. Edit gee.start_month, gee.n_months:
   start_month: 10   # October
   n_months:    6    # October → March
   → T = 6 × 3 = 18 timesteps

2. Run gee_extract.py → produces shards with T=18

3. Run prepare_sdp_geotiff.py for the same window
   (plan_slots will produce 18 slots for the same date range)
   → produces shards with T=18

4. Edit training.max_sequence_length: 18  (or leave at 36 — model handles T < max fine)

5. Run kd_train.py → student trained for 18-timestep sequences
```

### New Sensor or Band (e.g. adding Landsat)

```
This requires changing vge/constants.py and vge/model.py.
The teacher checkpoint will NOT be compatible.
You would need to train a new teacher from scratch.

This is a major architectural change — not covered by the KD pipeline.
```

---

## 7. Common Failure Modes and Fixes

| Symptom | Likely Cause | Fix |
|---|---|---|
| `loss = 0.000000` from step 0, never changes | SDP inputs == GEE inputs exactly | Switch `student.init: "random"` |
| `loss` explodes (goes to 2.0+) | LR too high | Reduce `optimizer.lr` by 10× |
| `eff_rank` much lower than teacher baseline | Embedding collapse | Use `loss.type: "combined"` with `mse_weight: 0.5` |
| `mean_norm → 0` | Same as above | Same fix |
| `bacc` much lower than teacher after training | Student not adapting well | Increase epochs; check data quality |
| CUDA OOM during training | Batch too large | Reduce `training.batch_size` to 64 |
| CUDA OOM during inference | Batch too large | Reduce `--batch-size` in kd_infer.py |
| `FileNotFoundError: No .npz shards found` | Wrong path | Check `paths.sdp_data_dir` matches `sdp.out_dir` |
| `ValueError: T mismatch` during data loading | GEE and SDP shards have different T | Re-extract one side with matching n_months |
| `RuntimeError: Checkpoint load failed` | Architecture mismatch | Do NOT modify vge/model.py |
| Checkpoint `has no 'student' key` | Loading teacher ckpt as student ckpt | Pass `runs/.../best.pt` not `weights/base_weights.pt` |
| `grad_norm = 1.0` every step | Gradient explosion; LR too high | Reduce LR; increase warmup_frac |
| `NaN loss` | Numerical instability | Reduce LR; check for NaN in input data |
