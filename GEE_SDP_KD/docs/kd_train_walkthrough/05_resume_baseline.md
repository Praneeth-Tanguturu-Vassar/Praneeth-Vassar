# Phase 5 — Memory and Baseline (Sections 12 – 12b)

## The Story

Before training begins, two important things happen:

**Section 12 — Did we already start?**
The script checks whether a previous training run was interrupted. If you pass
`--resume`, it loads the last saved checkpoint and picks up exactly where it
left off — same epoch, same optimizer momentum, same best loss so far.

**Section 12b — What can the teacher do?**
The script runs the frozen teacher over the training data once, before training
starts. This gives us a "gold standard" score: how good the teacher's embeddings
are at separating land-cover classes. The student must beat (or at least match)
these numbers by the end of training.

---

## Section 12 — Resume from Checkpoint (Lines 440 – 465)

### What happens

```
Line 444  start_epoch = 0        → will be overwritten if resuming
Line 445  best_loss   = inf      → worst possible (will be overwritten if resuming)
Line 446  global_step = 0        → batch counter across all epochs

Line 448  last_ckpt = ckpt_dir / "last.pt"   → always the most recent checkpoint

Line 449  if args.resume and last_ckpt.exists():
              → User passed --resume AND the file exists → resume

Line 451  ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
          → Load checkpoint entirely on CPU first (safe regardless of original device)

Line 452  student.encoder.load_state_dict(ck["student"])
          → Restore student weights exactly as they were at the saved epoch

Line 453  optimizer.load_state_dict(ck["optimizer"])
          → Restore Adam's momentum buffers and step counters
          → This is critical — without it, Adam restarts cold
            and the LR schedule is wrong for the first few steps

Line 454  start_epoch = ck["epoch"] + 1
          → If we saved at epoch 10, resume from epoch 11

Line 455  best_loss   = ck.get("best_loss", float("inf"))
          → Restore the best loss seen so far (so best.pt isn't overwritten prematurely)

Line 456  global_step = ck.get("global_step", 0)
          → Restore step counter (so LR schedule continues correctly)
```

### What's inside a saved checkpoint (`last.pt`)

```python
{
  "student":               student.encoder.state_dict(),  # all weights
  "optimizer":             optimizer.state_dict(),         # Adam momentum etc.
  "epoch":                 int,          # e.g. 10
  "loss":                  float,        # epoch mean loss
  "best_loss":             float,        # best seen so far across all epochs
  "global_step":           int,          # total batch steps done
  "max_sequence_length":   int,          # 36
  "config":                dict,         # full YAML config (for reference)
}
```

### Three resume scenarios

```
Scenario A: --resume AND last.pt EXISTS
  → Load weights, optimizer, epoch, best_loss, global_step
  → Training continues from start_epoch

Scenario B: --resume BUT last.pt MISSING
  → Print warning
  → start_epoch = 0, best_loss = inf
  → Training starts fresh (doesn't crash)

Scenario C: NO --resume flag
  → start_epoch = 0, best_loss = inf
  → Fresh training start
```

---

## Section 12b — Teacher Baseline Evaluation (Lines 470 – 506)

### What happens

Before the student has seen a single batch, we ask: **How well do the TEACHER's
embeddings cluster the land?** This gives us the target scores the student must reach.

The evaluation is done by `evaluate_encoder()` — a function defined at the top
of `kd_train.py` (before Section 2).

### `evaluate_encoder()` — Line-by-line (Lines 73 – 172)

```
Input:
  model      — either teacher or student encoder (called twice total:
                once here for baseline, then every eval_every epochs for student)
  dataloader — the training DataLoader (we evaluate on training data,
               not a separate val set — this is label-free KD)
  device     — cuda / cpu / mps
  max_pixels — stop collecting after this many pixels (default 5000)

Step 1  model.eval()     → switch to eval mode (deterministic dropout/batchnorm)

Step 2  Collect embeddings loop (no_grad):
          for batch in dataloader:
              if n_collected >= max_pixels: break
              emb = model(x, dw, latlon, months, band_mask)   → (B, 128)
              all_emb.append(emb.cpu().numpy())
              # DW majority class per pixel (as proxy label for clustering quality)
              for each pixel in dw:
                  valid = row[row < 9]            → exclude class 9 (missing)
                  label = argmax(bincount(valid))  → most frequent class
                  all_lbl.append(label)

Step 3  Stack and trim:
          embs = np.concatenate(all_emb)[:max_pixels]   → (N, 128)
          lbls = np.array(all_lbl[:max_pixels])          → (N,)
          ok   = lbls >= 0
          embs, lbls = embs[ok], lbls[ok]                → drop pixels with no DW

Step 4  mean_norm:
          mean L2 norm of embeddings across all pixels
          watch for collapse toward 0 (embedding dying)

Step 5  Effective Rank (Roy & Vetterli 2007):
          → "How many dimensions is the model actually using?"
          _, sv, _ = np.linalg.svd(embs - embs.mean(axis=0))
          sv_pos = sv[sv > 0]
          p      = sv_pos / sv_pos.sum()
          eff_rank = exp(-sum(p × log(p)))
          Range: [1, 128]
          High eff_rank → model uses many embedding dimensions (good, no collapse)
          Low eff_rank  → all embeddings are on a 1-D line (collapsed, bad)

Step 6  Balanced Accuracy (5-NN, 80/20 split) — requires scikit-learn:
          → "Do embeddings cluster by DW land-cover class?"
          80% of pixels → train KNN
          20% of pixels → test KNN
          balanced_accuracy_score(y_true, y_pred)
          Range: [0, 1]  → 1 = perfect separation by class

Step 7  Eta-squared (η²) — requires scikit-learn:
          → "What fraction of embedding variance is explained by DW class?"
          ss_between = sum_over_classes( count × |class_mean - grand_mean|² )
          ss_total   = sum( |emb - grand_mean|² )
          eta2 = ss_between / ss_total
          Range: [0, 1]  → 1 = class is a perfect predictor of embedding position

Output: dict {n_pixels, mean_norm, eff_rank, bacc, eta2}
```

### In kd_train.py Section 12b

```
Line 477  eval_every      = LOG.get("eval_every", 5)
Line 478  eval_max_pixels = LOG.get("eval_max_pixels", 5000)

Line 482  if eval_every > 0:    → skip entirely if logging.eval_every=0
Line 483-484  base_eval = evaluate_encoder(teacher, train_loader, DEVICE,
                                           max_pixels=eval_max_pixels)
              → Run teacher over training data, collect 5000 pixel embeddings

Line 485-495  Print the four metrics with explanations

Line 498-500  Save to base_eval.json:
              json.dump({"teacher_baseline": base_eval}, _bf)
              → Stored in run_dir/base_eval.json for later reference
```

### What the baseline tells you

```
Metric       Teacher baseline   Student must reach
──────────────────────────────────────────────────────
eff_rank     e.g. 42.3          Close to or above baseline
bacc         e.g. 0.63          Close to or above baseline
eta2         e.g. 0.18          Close to or above baseline
mean_norm    e.g. 12.7          Not too far from baseline (not collapsing to 0)
```

During training (every `eval_every` epochs), student metrics are compared to these
baseline values and shown with ▲ (better) ▼ (worse) = (same) arrows.

---

## Phase 5 — Complete Flowchart

```
PHASE 4 complete (optimizer, schedule, loss ready)
  │
  ▼
[S12] Resume check
  │
  ├── --resume AND last.pt exists?
  │     YES → load student weights, optimizer state, epoch, best_loss, step
  │            start_epoch = saved_epoch + 1
  │     NO  → start_epoch = 0, best_loss = inf, global_step = 0
  │
  ▼
[S12b] Teacher baseline evaluation
  │
  ├── eval_every > 0?
  │     NO  → skip
  │     YES → evaluate_encoder(teacher, train_loader, device, max_pixels=5000)
  │                │
  │                ├── Collect up to 5000 pixel embeddings (teacher, no_grad)
  │                ├── DW majority class → proxy labels
  │                ├── Compute: mean_norm, eff_rank, bacc (5-NN), eta2
  │                └── Return dict
  │
  ├── Print baseline scores
  └── Save to run_dir/base_eval.json

  → PHASE 6 (training loop)
```
