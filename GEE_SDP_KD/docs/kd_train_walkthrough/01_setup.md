# Phase 1 — Awakening (Sections 1 – 6)

## The Story

Before any training begins, the script wakes up and prepares its environment.
Think of it as a scientist arriving at the lab in the morning:
first she turns on the lights (imports), reads the experiment protocol (config),
sets up the instruments (device, directories), and makes sure everything will
be reproducible the next time she runs the same experiment (random seeds).

---

## Section 1 — Imports (Lines 28 – 67)

### What happens
The script loads every library it needs. Each import is wrapped in a `try/except`
so that if something is missing, you get a clear error message with the install
command rather than a confusing Python traceback.

### Line-by-line

```
Line 28-30  Print the section header to the terminal so you can see progress.

Line 32-38  Standard library imports (no install needed):
              argparse  — parse command-line flags (--config, --resume)
              copy      — deep-copy objects (used later for teacher weights)
              json      — read/write .jsonl log file
              math      — cos(), pi for the LR schedule
              random    — Python random seed
              time      — measure epoch wall-clock time
              pathlib   — Path() for cross-platform file paths

Line 40-44  numpy: multi-dimensional arrays for all numeric data
Line 46-52  torch: PyTorch — the entire ML framework
              torch.nn.functional as F — cosine_similarity used in logging
              DataLoader — batches the dataset for training
Line 54-58  yaml — read the kd_sdp.yaml config file

Line 60-64  Local module imports:
              Backbone      ← vge/model.py         — the actual network class
              TeacherModel  ← teacher_model.py      — frozen teacher wrapper
              StudentModel  ← student_model.py      — trainable student wrapper
              KDLoss        ← kd_loss.py            — cosine distillation loss
              embedding_stats ← kd_loss.py          — batch diagnostic stats
              SDPPixelDataset ← data/pixel_store.py — dataset class
              sdp_collate_fn  ← data/pixel_store.py — batch assembler
```

### What comes from which file

```
vge/model.py        →  Backbone (the neural net)
teacher_model.py    →  TeacherModel
student_model.py    →  StudentModel
kd_loss.py          →  KDLoss, embedding_stats
data/pixel_store.py →  SDPPixelDataset, sdp_collate_fn
```

---

## Section 2 — Argument Parsing (Lines 178 – 201)

### What happens
Reads the three command-line flags. This is what you type after `python kd_train.py`.

### Flowchart
```
python kd_train.py --config configs/kd_sdp.yaml --resume --max-shards 5
                        │                           │            │
                        ▼                           ▼            ▼
               args.config             args.resume=True   args.max_shards=5
           "configs/kd_sdp.yaml"
```

### Arguments

| Flag | Required | Default | Effect |
|---|---|---|---|
| `--config` | YES | — | Path to the YAML config file |
| `--resume` | No | False | Load `last.pt` and continue training |
| `--max-shards` | No | None (all) | Only load N NPZ shard files |

### Why `--max-shards`?
If you have 500 shard files and just want to check that the code runs without error,
passing `--max-shards 5` loads only 5 shards, so startup takes seconds instead of
minutes. It's a "smoke test" flag.

---

## Section 3 — Configuration Loading (Lines 207 – 237)

### What happens
Opens `kd_sdp.yaml` with PyYAML and unpacks every sub-section into a named variable.

### Line-by-line
```
Line 211      cfg_path = Path(args.config)         → wrap the string in a Path object
Line 212-216  if not cfg_path.exists(): raise       → fail fast with a helpful message
Line 218-219  with open(cfg_path) as f: C = yaml.safe_load(f)
              → C is now a plain Python dict of the entire YAML

Line 222-228  Unpack sub-dicts into short names:
              P   = C["paths"]          → paths.teacher_checkpoint, paths.sdp_data_dir
              TR  = C["training"]       → epochs, batch_size, device, seed
              OPT = C["optimizer"]      → lr, weight_decay, betas
              CKP = C["checkpointing"]  → save_every, keep_last
              LOG = C["logging"]        → print_every, eval_every
              LSS = C["loss"]           → type, cosine_weight, mse_weight
              STU = C["student"]        → init ("teacher" or "random")
```

### YAML → Python variable map

```
configs/kd_sdp.yaml                 Python variable
─────────────────────────────────   ──────────────────────
paths.teacher_checkpoint        →   P["teacher_checkpoint"]
paths.sdp_data_dir              →   P["sdp_data_dir"]
paths.run_dir                   →   P["run_dir"]
training.epochs                 →   TR["epochs"]
training.batch_size             →   TR["batch_size"]
training.device                 →   TR.get("device", "auto")
training.seed                   →   TR.get("seed", 42)
training.max_sequence_length    →   TR.get("max_sequence_length", 36)
training.warmup_frac            →   TR.get("warmup_frac", 0.05)
optimizer.lr                    →   OPT["lr"]
optimizer.weight_decay          →   OPT.get("weight_decay", 0.05)
optimizer.betas                 →   OPT.get("betas", [0.9, 0.95])
optimizer.clip_grad_norm        →   OPT.get("clip_grad_norm", 1.0)
checkpointing.save_every        →   CKP.get("save_every", 5)
checkpointing.keep_last         →   CKP.get("keep_last", 3)
logging.print_every             →   LOG.get("print_every", 20)
logging.eval_every              →   LOG.get("eval_every", 5)
logging.eval_max_pixels         →   LOG.get("eval_max_pixels", 5000)
loss.type                       →   LSS.get("type", "cosine")
loss.cosine_weight              →   LSS.get("cosine_weight", 1.0)
loss.mse_weight                 →   LSS.get("mse_weight", 0.0)
student.init                    →   STU.get("init", "teacher")
```

---

## Section 4 — Random Seeds (Lines 243 – 255)

### What happens
Locks the random number generators across Python, NumPy, and PyTorch so that
every run with the same config produces exactly the same result.

### Line-by-line
```
Line 247  SEED = TR.get("seed", 42)         → read seed from config (default 42)
Line 248  random.seed(SEED)                  → Python's built-in random module
Line 249  np.random.seed(SEED)               → NumPy RNG
Line 250  torch.manual_seed(SEED)            → PyTorch CPU RNG
Line 251-252  if torch.cuda.is_available():
              torch.cuda.manual_seed_all(SEED) → ALL GPU RNGs (multi-GPU safe)
```

### Why does this matter?
- DataLoader shuffle order
- Weight initialization (if student.init = "random")
- Train/eval split inside `evaluate_encoder`

If you run with the same seed on the same machine, you get the same training curve.

---

## Section 5 — Device Selection (Lines 261 – 281)

### What happens
Picks where the computation runs: GPU (CUDA), Apple Silicon GPU (MPS), or CPU.

### Flowchart
```
training.device in config
         │
         ▼
   "auto" ?
   ┌──────┴──────────────────────────────────┐
   │ YES                                     │ NO
   ▼                                         ▼
Is CUDA available?                   Use exactly what config says
   ├── YES → DEVICE = cuda            e.g. "cpu", "cuda:1", "mps"
   │
   └── NO  → Is MPS available?
              ├── YES → DEVICE = mps
              └── NO  → DEVICE = cpu
```

### Line-by-line
```
Line 265  device_cfg = TR.get("device", "auto")     → read config value

Line 266  if device_cfg == "auto":                   → auto-detect branch
Line 267    if torch.cuda.is_available():
Line 268      DEVICE = torch.device("cuda")          → NVIDIA GPU
Line 269    elif torch.backends.mps.is_available():
Line 270      DEVICE = torch.device("mps")           → Apple M-series GPU
Line 272    else:
Line 272      DEVICE = torch.device("cpu")           → fallback

Line 273  else:
Line 274    DEVICE = torch.device(device_cfg)        → manual override

Line 278-280  If CUDA: print GPU name and VRAM       → helpful for debugging
```

---

## Section 6 — Output Directory Setup (Lines 287 – 303)

### What happens
Creates the folders where checkpoints and logs are saved, and immediately
backs up the config so you always know exactly what settings produced a run.

### Directory structure created
```
runs/
└── kd_sdp_run1/           ← P["run_dir"]
    ├── config.yaml        ← COPY of your kd_sdp.yaml (for reproducibility)
    ├── train_log.jsonl    ← written later in Section 13
    ├── base_eval.json     ← written in Section 12b
    └── checkpoints/
        ├── best.pt
        ├── last.pt
        └── epoch_NNNN.pt
```

### Line-by-line
```
Line 291  run_dir  = Path(P["run_dir"])              → e.g. Path("runs/kd_sdp_run1")
Line 292  ckpt_dir = run_dir / "checkpoints"         → sub-folder for .pt files
Line 293  run_dir.mkdir(parents=True, exist_ok=True) → create if missing (no error if exists)
Line 294  ckpt_dir.mkdir(parents=True, exist_ok=True)

Line 297-298  import shutil
              shutil.copy(cfg_path, run_dir / "config.yaml")
              → Back up the YAML so you know exactly how this run was configured.
              → This is critical for reproducing results months later.
```

---

## Phase 1 — Complete Flowchart

```
START  python kd_train.py --config configs/kd_sdp.yaml
  │
  ▼
[S1] Import libraries
     numpy, torch, yaml, vge.model, teacher_model, student_model, kd_loss, pixel_store
  │
  ▼
[S2] Parse arguments
     args.config = "configs/kd_sdp.yaml"
     args.resume = True/False
     args.max_shards = N or None
  │
  ▼
[S3] Load YAML config → dict C
     Unpack: P, TR, OPT, CKP, LOG, LSS, STU
  │
  ▼
[S4] Set random seeds (Python, NumPy, PyTorch, CUDA)
  │
  ▼
[S5] Select device: cuda / mps / cpu
  │
  ▼
[S6] Create output dirs: run_dir/, run_dir/checkpoints/
     Copy config.yaml → run_dir/config.yaml
  │
  ▼
  → PHASE 2 (models)
```
