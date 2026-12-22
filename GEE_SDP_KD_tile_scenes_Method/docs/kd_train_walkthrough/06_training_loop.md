# Phase 6 & 7 — The Training Battle and Victory (Sections 13 – 14)

## The Story

Everything so far was preparation. Now the actual learning happens.

The training loop is two nested loops:
- **Outer loop — Epochs**: One full pass through all the training data.
- **Inner loop — Batches**: One mini-batch of 128 pixels at a time.

For each batch, the student looks at the same satellite pixels as the teacher
and tries to produce the same 128-number embedding. It doesn't know if that
pixel is farmland or forest — it just tries to match the teacher's output.
The mismatch is measured by the cosine loss, the student's weights are adjusted,
and the process repeats for millions of batches.

After each epoch, the script saves a checkpoint, compares the loss to the best
seen so far, and periodically evaluates the quality of the student's embeddings
against the teacher baseline.

---

## Section 13 — Training Loop (Lines 512 – 670)

### Top-level structure

```
log_file = open("runs/.../train_log.jsonl", "a")   # append mode (safe for resume)

for epoch in range(start_epoch, TR["epochs"]):      # outer loop

    student.encoder.train()     # set student to train mode (dropout active)
    epoch_losses  = []          # collect loss per batch
    epoch_cos_sim = []          # collect cos_sim per batch

    for batch_idx, batch in enumerate(train_loader):   # inner loop

        [LR schedule update]
        [Move batch to device]
        [Teacher forward — no_grad]
        [Student forward — with grad]
        [Compute KD loss]
        [Backpropagate]
        [Log batch metrics]

    [Epoch summary]
    [Per-epoch encoder eval (optional)]
    [Write to train_log.jsonl]
    [Save checkpoints]
```

---

### Inner Loop — Step by Step (Lines 535 – 586)

#### Step A: LR Schedule Update (Lines 538 – 545)

```
Line 538  step = global_step          → current total batch count

Line 539-540  if step < warmup_steps:
                  lr_scale = (step + 1) / warmup_steps
              → Linear warmup: LR grows from 0 to peak
              → At step=0: lr_scale = 1/warmup_steps (very small)
              → At step=warmup_steps: lr_scale = 1.0 (peak)

Line 541-543  else:
                  progress = (step - warmup_steps) / (total_steps - warmup_steps)
                  lr_scale = 0.5 * (1.0 + cos(π × progress))
              → Cosine decay from 1.0 to ~0
              → progress goes from 0 (start of decay) to 1 (last step)

Line 544-545  for g in optimizer.param_groups:
                  g["lr"] = OPT["lr"] * lr_scale
              → Apply to ALL parameter groups (there is only one here)
```

#### Step B: Move Batch to Device (Lines 548 – 552)

```
Line 548  x         = batch["x"].to(DEVICE)        → (B, T, 17) float32
Line 549  dw        = batch["dw"].to(DEVICE)        → (B, T)     int64
Line 550  latlon    = batch["latlon"].to(DEVICE)    → (B, 2)     float32
Line 551  months    = batch["months"].to(DEVICE)    → (B, T)     float32
Line 552  band_mask = batch["band_mask"].to(DEVICE) → (B, T, 17) float32

→ .to(DEVICE) copies from CPU RAM to GPU VRAM (or stays on CPU if no GPU)
→ With pin_memory=True, this copy is faster (data was pinned in page-locked memory)
```

#### Step C: Teacher Forward Pass (Lines 555 – 556)

```
Line 555  with torch.no_grad():
              → Inside this block, PyTorch does NOT build a computation graph
              → No memory allocated for backward pass
              → Teacher weights do NOT get gradients

Line 556      teacher_emb = teacher(x, dw, latlon, months, band_mask)
              → Passes the SAME batch through the FROZEN teacher
              → Output: (B, 128) float32
              → This is the TARGET the student must match
```

**Why `torch.no_grad()` for teacher even though teacher has `requires_grad=False`?**
Two reasons:
1. Safety: even if someone accidentally unfroze a teacher layer, no_grad prevents gradients.
2. Performance: no_grad disables gradient tracking entirely, saving memory and compute.

#### Step D: Student Forward Pass (Lines 559)

```
Line 559  student_emb = student(x, dw, latlon, months, band_mask)
          → Passes the SAME batch through the TRAINABLE student
          → PyTorch builds a computation graph as it runs
          → Every operation records "this output came from these inputs"
          → Output: (B, 128) float32   WITH gradient attached
```

**The same batch goes through both models.** This is essential: teacher and student
see IDENTICAL input, so the only reason their outputs differ is the difference
in their weights (and the inherent domain gap from SDP vs GEE preprocessing).

#### Step E: Compute KD Loss (Lines 562)

```
Line 562  loss = kd_loss_fn(student_emb, teacher_emb)
          → Calls KDLoss.__call__(student_emb, teacher_emb)
          → Inside: t = teacher_emb.detach()      (cut from graph)
          → loss = mean(1 - cosine_similarity(student_emb, t, dim=-1))
          → Result: scalar tensor, e.g. tensor(0.000234, grad_fn=<MeanBackward0>)
```

#### Step F: Backpropagate (Lines 565 – 570)

```
Line 565  optimizer.zero_grad(set_to_none=True)
          → Clear all gradients from the previous batch
          → set_to_none=True: sets grad to None instead of zeros → slightly faster

Line 566  loss.backward()
          → Traverse the computation graph BACKWARD from loss
          → For each student parameter p:
              p.grad += ∂loss/∂p  (accumulated, but we zero'd above)
          → Teacher parameters: no .grad because:
              (a) teacher_emb was detached before loss
              (b) teacher params have requires_grad=False

Line 567-569  grad_norm = torch.nn.utils.clip_grad_norm_(
                  student.parameters(), CLIP_GRAD
              )
              → Compute total gradient norm across all student parameters
              → If > CLIP_GRAD (1.0): scale all grads down proportionally
              → Returns the CLIPPED norm (what it was before clipping if ≤ 1.0)

Line 570  optimizer.step()
          → Update student parameters using Adam rule:
              m = 0.9*m + 0.1*grad
              v = 0.95*v + 0.05*grad²
              param -= lr * m / sqrt(v + ε) + lr * wd * param
```

#### Step G: Track Metrics (Lines 573 – 579)

```
Line 573  loss_val = float(loss.detach())
          → Detach and convert to Python float (removes from graph, frees memory)

Line 574  epoch_losses.append(loss_val)

Line 575-578  cos_sim = float(
                  F.cosine_similarity(student_emb.detach(), teacher_emb.detach(), dim=-1).mean()
              )
              → Compute mean cosine similarity for this batch (for display only)
              → Both detached — this doesn't affect the backward pass
              → cos_sim = 1 - loss_val (for cosine loss type)

Line 579  epoch_cos_sim.append(cos_sim)
          global_step += 1              → increment global batch counter
```

#### Step H: Per-Batch Print (Lines 582 – 586)

```
Line 582  if batch_idx % LOG.get("print_every", 20) == 0:
              → Print every 20 batches (not every batch — avoids log spam)

Line 583-586  print(f"  ep={epoch} | batch={batch_idx}/{N} |
                      loss={loss_val:.6f} | cos_sim={cos_sim:.4f} |
                      lr={lr:.2e} | grad_norm={grad_norm:.3f}")
```

---

### After the Inner Loop — Epoch Summary (Lines 589 – 620)

```
Line 589  epoch_loss    = float(np.mean(epoch_losses))    → mean loss over all batches
Line 590  epoch_cos_avg = float(np.mean(epoch_cos_sim))   → mean cos_sim this epoch
Line 591  elapsed       = time.time() - t0                → wall-clock seconds
Line 592  is_best       = epoch_loss < best_loss          → new best?

Line 594-597  Print epoch summary (loss, cos_sim, time, global_step)
Line 600-601  if is_best: best_loss = epoch_loss

Line 604-619  PER-EPOCH ENCODER EVAL:
              if eval_every > 0 and (epoch + 1) % eval_every == 0:
                  ep_eval = evaluate_encoder(student, train_loader, DEVICE, max_pixels)
                  student.encoder.train()   → restore train mode after eval()
                  → Print eff_rank, bacc, eta2, mean_norm with ▲▼= vs baseline
```

The `_cmp()` helper (lines 610-615) formats each metric with an arrow:
- `▲` = student beats the teacher baseline
- `▼` = student is below teacher baseline
- `=` = same as teacher baseline

---

### Checkpoint Saving (Lines 638 – 670)

```
ckpt_payload = {
    "student":             student.encoder.state_dict(),  # all weights
    "optimizer":           optimizer.state_dict(),         # Adam momentum
    "epoch":               epoch,
    "loss":                epoch_loss,
    "best_loss":           best_loss,
    "global_step":         global_step,
    "max_sequence_length": student.encoder.max_sequence_length,
    "config":              C,                              # full YAML
}

Always save → last.pt        (overwritten every epoch, always latest)
If is_best  → best.pt        (overwritten when loss improves)
If (epoch+1) % save_every == 0 → epoch_NNNN.pt  (periodic snapshot)
                                  then delete oldest if > keep_last files
```

**The three checkpoint files:**

```
last.pt    — Latest checkpoint. Used by --resume. Always up to date.
             If training crashes, you lose at most 1 epoch.

best.pt    — Lowest-loss checkpoint ever seen. Use this for inference.
             It's what you pass to kd_infer.py.

epoch_NNNN.pt — Every save_every=5 epochs, an extra snapshot is kept.
                keep_last=3 means only the 3 most recent are kept.
                Purpose: if best.pt turns out to be an outlier, you can
                roll back to a slightly earlier checkpoint.
```

---

## Section 14 — Training Complete (Lines 676 – 692)

```
Line 679  print best_loss, total_epochs, total_steps, checkpoint path, log path
Line 686-688  print the kd_infer.py command to run next
Line 691  log_file.close()     → flush and close the .jsonl file
Line 692  print("Done.")
```

---

## Complete Training Loop Flowchart

```
PHASE 5 complete
  │
  ▼
open train_log.jsonl in APPEND mode

for epoch in range(start_epoch, total_epochs):
  │
  ├── Print epoch header
  ├── student.encoder.train()
  ├── t0 = time.time()
  │
  │   for batch in train_loader:
  │   │
  │   ├── [A] Update LR (cosine-warmup schedule, per step)
  │   │
  │   ├── [B] batch → .to(DEVICE)
  │   │       x (B,T,17), dw (B,T), latlon (B,2), months (B,T), band_mask (B,T,17)
  │   │
  │   ├── [C] with no_grad:
  │   │       teacher_emb = teacher(x, dw, latlon, months, band_mask)  → (B,128)
  │   │
  │   ├── [D] student_emb = student(x, dw, latlon, months, band_mask)  → (B,128)
  │   │       (builds computation graph)
  │   │
  │   ├── [E] loss = kd_loss_fn(student_emb, teacher_emb)
  │   │       = mean(1 - cosine_similarity(student_emb, teacher_emb.detach()))
  │   │
  │   ├── [F] optimizer.zero_grad(set_to_none=True)
  │   │       loss.backward()           → grad flows through student only
  │   │       clip_grad_norm_(...)      → prevent gradient explosion
  │   │       optimizer.step()          → update student weights
  │   │
  │   ├── [G] epoch_losses.append(loss_val)
  │   │       epoch_cos_sim.append(cos_sim)
  │   │       global_step += 1
  │   │
  │   └── [H] if batch_idx % print_every == 0: print batch stats
  │
  ├── Epoch summary:
  │     epoch_loss = mean(epoch_losses)
  │     is_best    = epoch_loss < best_loss
  │
  ├── Encoder eval (every eval_every epochs):
  │     evaluate_encoder(student, ...) → eff_rank, bacc, eta2, mean_norm
  │     Compare vs teacher baseline (▲▼=)
  │     student.encoder.train()   ← restore train mode
  │
  ├── Write JSON record → train_log.jsonl
  │
  └── Checkpoints:
        torch.save(...) → last.pt        (always)
        torch.save(...) → best.pt        (if is_best)
        torch.save(...) → epoch_NNNN.pt  (if epoch % save_every == 0)
        Delete old epoch_*.pt beyond keep_last

TRAINING COMPLETE
  │
  ▼
[S14] Print final stats + next command
      log_file.close()
      print("Done.")
```

---

## What to Check During Training

| Metric | Good sign | Bad sign |
|---|---|---|
| loss decreasing | ✓ | flat or increasing |
| cos_sim → 1.0 | ✓ | stuck at < 0.5 |
| eff_rank ≈ teacher | ✓ | much lower (collapse) |
| mean_norm stable | ✓ | → 0 (dying), → ∞ (explosion) |
| grad_norm ≤ 1.0 | ✓ | always clipped, every step |
| bacc ≈ teacher | ✓ | much lower (not clustering) |

## Output Files After Training

```
runs/kd_sdp_run1/
├── config.yaml            ← copy of your YAML (for reproducibility)
├── train_log.jsonl        ← one JSON record per epoch
├── base_eval.json         ← teacher baseline metrics (before training)
└── checkpoints/
    ├── best.pt            ← USE THIS for inference (kd_infer.py)
    ├── last.pt            ← USE THIS for --resume
    └── epoch_0045.pt      ← (and 1-2 others, depending on keep_last)
```
