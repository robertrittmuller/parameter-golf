# Product-Key Memory Sublayers (small-scale evidence, non-record)

Opt-in **product-key memory (PKM)** sublayers for `train_gpt.py`: a learned sparse
lookup branch placed after the MLP in selected blocks. This is a *non-record*
submission documenting the method and its small-scale evidence base. All runs
were on a single RTX 4070 Ti at reduced batch/steps — scores are **not**
comparable to leaderboard entries.

## Motivation

BPB compression of web text is memorization-heavy; the record-track's BigramHash
embeddings and token-only n-gram tables show explicit lookup capacity pays. A
product-key memory buys that capacity with better byte economics than dense
matrices: value rows are read independently through a softmax-weighted top-k
gather, so per-row quantization noise does not compound through dot products.
That lets the table export at int4 where dense MLP weights need int5/int6.

## Method

Every block with index >= `PKM_START_LAYER` gets a parallel branch:

```python
x = x + mem_scale * pkm(mem_norm(x))
```

`ProductKeyMemory` scores N = C1*C2 slots as an outer sum of two subkey matmuls
(O(C1+C2), no per-slot key vectors), L2-normalizes queries/keys so scores are
cosine-like, applies a learned temperature (`q_gain`), gathers the top-k value
rows, mixes them by softmax weight, and projects to model dim through a
zero-init `out` (house `_zero_init` convention, so the branch starts silent).

Default configuration used in this study: 64x64 = 4096 slots, 64-dim subkeys,
128-dim values, top-k 8, one branch in the last block (~1.0M params, ~0.5MB at
int4). Retrieval math runs in fp32 even under autocast.

Integration details that mattered:
- PKM params are excluded from Muon and routed to AdamW (`PKM_LR=0.02`,
  `PKM_VALUE_LR=0.04`): top-k retrieval produces row-sparse gradients.
- New `"pkm"` category in the lowbit export: values quantize per-row at
  `LOWBIT_PKM_BITS=4`; subkeys/queries ride fp16 passthrough.
- Roundtrip validation confirms the int4 export costs < 0.002 bpb.

## Results

All runs: seed-varied, `TRAIN_BATCH_TOKENS=32768`, seq 1024, sp1024 baseline
architecture, final val on the full 50k-doc split.

**1) Token-matched A/B, 1000 steps (~33.5M tokens each):**

| Seed | Control | PKM | Delta |
|------|---------|-----|-------|
| 1337 | 1.6438 | 1.6228 | -0.0210 |
| 42   | 1.6475 | 1.6195 | -0.0296 |
| 2025 | 1.6432 | 1.6359 | -0.0073 |
| mean | 1.6454 | 1.6261 | **-0.0193** (paired t=-2.97, df=2, p~0.096) |

**2) Execution-mode matrix @1000 steps (seed 1337):**

| Config | val_bpb | ms/step |
|--------|---------|---------|
| control eager | 1.6438 | 222 |
| PKM eager | 1.6228 | 295 |
| control compiled | 1.6594 | 153 |
| PKM compiled (bf16 retrieval) | 1.6438 | 169 |

Compile itself costs ~+0.016 bpb (fused kernels / Newton-Schulz numerics;
fp32 retrieval does not fix it) but buys ~31% step time. PKM delivers its
~-0.017 gain on top of either mode — effects compose.

**3) Equal-wallclock showdown (~295s training budget, seed 1337):**

| Config | Steps | val_bpb |
|--------|-------|---------|
| control eager | 1330 | 1.6023 |
| PKM eager | 1000 | 1.6228 |
| PKM compiled | 1750 | **1.5587** (ran 345s; ~1500-step interpolation still ~1.59) |

On wallclock-capped hardware, compile+PKM wins despite its per-step quality
handicap. Note consumer-card thermal throttling inflated late-run step time.

## Deviations from challenge spec (why non-record)

- Hardware: 1x RTX 4070 Ti 12GB, not 8xH100 SXM
- Batch: 32k tokens vs 524k; steps: up to 1750 vs 20k; zlib fallback (no zstd)
- Artifact: 14,664,264 bytes total (14,600,104 model + 64,160 code) — under cap,
  but the additive branch was never paid for by removing MLP capacity
- MLX mirror (`train_gpt_mlx.py`) not updated yet

## Limitations and kill criteria

The -0.019 delta is measured at ~50M tokens of training; whether it survives
~10B-token runs is unknown. Grafting onto the SOTA stack requires paying the
byte cost within an artifact already near the cap, and the #1 entry already
ships n-gram lookup capacity. Kill criteria before any leaderboard attempt:
(1) full-config 1xH100 A/B shows delta < 0.005, or (2) byte-paid A/B on the
SOTA stack goes negative.

## Reproduction

```bash
# PKM arm
TORCH_COMPILE=1 PKM_START_LAYER=8 PKM_SLOTS_PER_SIDE=64 PKM_TOP_K=8 \
ITERATIONS=1000 WARMUP_STEPS=5 VAL_LOSS_EVERY=0 TRAIN_BATCH_TOKENS=32768 \
VAL_BATCH_SIZE=262144 MAX_WALLCLOCK_SECONDS=600 SEED=1337 python train_gpt.py

# Control: same command without the PKM_* variables
```

## Included files

- `train_gpt.py` — patched script (1498 lines; default config unchanged)
- `submission.json`, `requirements.txt`
- `train_eager_{pkm,control}_seed{1337,42,2025}.log` — 3-seed token-matched A/B
- `train_compile_*.log` — execution-mode matrix + fp32-retrieval probe
- `train_*_timeparity_*.log` — equal-wallclock comparison runs
