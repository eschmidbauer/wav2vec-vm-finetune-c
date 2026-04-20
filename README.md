# wav2vec-vm-finetune-c

Zero-dependency C re-implementation of the
[jakeBland/wav2vec-vm-finetune](https://huggingface.co/jakeBland/wav2vec-vm-finetune)
voicemail detector. No PyTorch, no ONNX Runtime, no BLAS at runtime — only
`libm` and `libpthread`.

The pipeline is three commands:

1. `python extract_weights.py` — download weights from the HF Hub, write raw
   float32 (and INT8) blobs to `weights-fp32/` and `weights-int8/`.
2. `make -C c` — build the `vm_detect` binary.
3. `c/vm_detect weights-fp32 audio.f32` — run inference.

---

## Prerequisites

- A C11 compiler (`cc`) and `pthread` support.
- Python 3.11+ with a venv.
- ~2 GB of free disk for the extracted weights (1.26 GB fp32 + 355 MB int8 +
  the HF cache).

## One-time setup

```bash
uv venv --seed -p 3.12 ./.venv   # or: python3.12 -m venv ./.venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Step 1 — Get the C weights

### Option A — Download pre-exported weights (fastest)

Pre-built `weights-fp32/` and `weights-int8/` blobs are published at
[eschmidbauer/wav2vec-vm-finetune-c](https://huggingface.co/eschmidbauer/wav2vec-vm-finetune-c/tree/main):

```bash
# needs `pip install huggingface_hub`
huggingface-cli download eschmidbauer/wav2vec-vm-finetune-c \
  --local-dir . --local-dir-use-symlinks False
```

### Option B — Export from the original HF checkpoint

```bash
python extract_weights.py          # downloads jakeBland/wav2vec-vm-finetune
# or
python extract_weights.py path/to/local/model_dir
# or
MODEL_ID=other-user/model python extract_weights.py
```

Either path writes:

| Directory | Size | Notes |
| --- | --- | --- |
| `weights-fp32/` | ~1.26 GB | every tensor as float32 |
| `weights-int8/` | ~355 MB | large MatMul weights as int8 + per-row float32 scale |

Re-runs of `extract_weights.py` are idempotent (delete a directory to force regeneration).

## Step 2 — Build the C binary

```bash
make -C c
```

No BLAS. Auto-detected micro-kernels:

| host | detected via | int8 kernel | fp32 kernel |
| --- | --- | --- | --- |
| Apple M2+ (macOS) | `sysctl hw.optional.arm.FEAT_I8MM` | SMMLA + SDOT | NEON |
| Apple M1 (macOS) | sysctl probe fails silently | SDOT | NEON |
| Graviton 3+ / Neoverse V1+ (Linux) | `grep i8mm /proc/cpuinfo` | SMMLA + SDOT | NEON |
| Graviton 2 / most armv8.2-a (Linux) | baseline `+dotprod` | SDOT | NEON |
| Ice Lake / Alder Lake+ / Zen 4+ (Linux) | `grep avx_vnni /proc/cpuinfo` | AVX-VNNI (`dpbusd`) | AVX2+FMA |
| x86-64 Haswell+ (Linux/macOS) | `grep avx2 /proc/cpuinfo` | AVX2 (widen + vpmaddwd) | AVX2+FMA |
| x86-64 pre-Haswell / misc | — | dequant → fp32 fallback | scalar auto-vec |

`weights-int8` gets real SIMD compute everywhere that has AVX2 or SDOT/SMMLA:

- **ARM with SDOT/SMMLA** — true W8A8 using `vdotq_laneq_s32` or `vmmlaq_s32`. Peak.
- **x86 AVX2** — W8A8 using `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`. About 2× the fp32 AVX2 path; same activation-quant drift as the ARM W8A8.
- **Everything else** (old ARM without dotprod, pre-Haswell x86) — `run_job` dequantizes B to fp32 at pack time and runs the fp32 micro-kernel. No compute speedup over `weights-fp32`, but keeps the 3.7× RSS savings and matches the fp32 PyTorch golden exactly (no activation-quant drift).

Optional test/bench programs (not built by default):

```bash
make -C c tools   # builds test_sgemm, test_concurrent, bench_concurrent
```

## Step 3 — Run inference

### Bundled samples

The repo ships with a handful of ready-to-run clips under [samples/](samples/)
(both the source `.mp3` and the pre-processed `.f32` are included, so you can
skip `prep_audio.py` if you just want to try the detector):

| Category | Files |
| --- | --- |
| [samples/voicemail/](samples/voicemail/) | [Dial_and_Complain](samples/voicemail/Dial_and_Complain.mp3), [Dinner_For_Two](samples/voicemail/Dinner_For_Two.mp3), [Doo-Wop_Dudes](samples/voicemail/Doo-Wop_Dudes.mp3), [Dr_Feel_Good](samples/voicemail/Dr_Feel_Good.mp3), [The_Hard_Boiled_Private_Eye](samples/voicemail/The_Hard_Boiled_Private_Eye.mp3), [The_Rap_Master_Machine](samples/voicemail/The_Rap_Master_Machine.mp3) |
| [samples/human/](samples/human/) | [tim-griffith-messages-01](samples/human/tim-griffith-messages-01.mp3), [tim-griffith-messages-02](samples/human/tim-griffith-messages-02.mp3) |

### Preprocess audio

`vm_detect` expects raw float32 PCM: 32,000 samples at 16 kHz mono, 128 KB
per clip. The bundled `.f32` files were produced with:

```bash
python prep_audio.py samples/voicemail/*.mp3 samples/human/*.mp3
# produces *.f32 next to each input
```

### One file

```bash
c/vm_detect weights-fp32 samples/voicemail/Doo-Wop_Dudes.f32
c/vm_detect weights-int8 samples/voicemail/Doo-Wop_Dudes.f32
```

Output:

```text
loaded weights-fp32 in 160 ms
samples/voicemail/Doo-Wop_Dudes.f32  voicemail  (human=0.034, voicemail=0.966)  [1703 ms]
processed 1 file(s) in 1703 ms
```

### fp32 vs int8 (W8A8)

`weights-int8` enables a true W8A8 path end-to-end: int8 weights on disk and
in RAM (feature-extractor convs, feature projection, all 24 encoder matmuls,
and the classifier head), plus dynamic per-row int8 quantization of
activations at pack time. The micro-kernel prefers NEON `smmla`
(armv8.2-a+i8mm, Apple M2+) and falls back to `sdot` (armv8.2-a+dotprod,
Apple M1+). Weights are pre-packed once at `model_load` (no per-forward
pack_B overhead). `--intra N` parallelizes both encoder and conv GEMMs; the
dispatcher splits on whichever of M/N is larger so each worker packs a
disjoint slice of A instead of re-packing the full B. The feature extractor
runs in time-major (T × C) layout throughout — no intra-FE transposes
between conv → LN → GELU → next conv.

On Apple Silicon (M2+), a single forward is **~8.3× faster** than the fp32
single-thread baseline:

| path | `--intra` | p50 latency | throughput |
| --- | --- | --- | --- |
| `weights-fp32` | 1 | ~1780 ms | 0.51 fwd/s |
| `weights-fp32` | 8 | ~415 ms | 2.14 fwd/s |
| `weights-int8` | 1 | ~515 ms | 1.83 fwd/s |
| `weights-int8` | 4 | ~242 ms | 3.9 fwd/s |
| `weights-int8` | 8 | **~215 ms** | 4.4 fwd/s |

Concurrent serving (8 workers, intra=1 each): **~12.2 fwd/s** on `weights-int8`.

Resident RSS: `weights-fp32` ≈ 1.26 GB, `weights-int8` ≈ 343 MB (3.7× smaller).
`model_load` on `weights-int8` is ~130 ms (the extra ~70 ms vs fp32 is the
one-time pre-pack — amortized to zero on any long-running service).

Quant error: probabilities drift from the fp32 PyTorch golden by up to ~1.5e-2
on the W8A8 path. All bundled samples still classify into the correct class.

### Batch (model loaded once, processed sequentially)

```bash
c/vm_detect weights-fp32 samples/voicemail/*.f32 samples/human/*.f32
```

### Concurrent (shared model, N pthread workers)

```bash
c/vm_detect weights-fp32 --workers 4 samples/voicemail/*.f32 samples/human/*.f32
```

Each result line is prefixed with the worker id and a `start→end` timestamp
(ms since the pool launched), so the overlap is visible:

```text
[w0]     0.1-> 1700.4 ms  (1700.3 ms)  samples/voicemail/Doo-Wop_Dudes.f32     voicemail  (vm=0.966)
[w2]     0.1-> 1700.4 ms  (1700.3 ms)  samples/voicemail/Dial_and_Complain.f32 voicemail  (vm=0.999)
[w0]  1700.6-> 3401.3 ms  (1700.6 ms)  samples/voicemail/Dinner_For_Two.f32    voicemail  (vm=0.823)
```

Flags:

- `--workers N` — number of worker pthreads sharing the loaded model (default 1)
- `--intra N` — intra-op SGEMM threads per worker (default 1)
- `SGEMM_THREADS=<n>` env var as an alternative to `--intra`
- `WAV2VEC_PROF=1` — per-stage timing to stderr
- `WAV2VEC_DUMP=<dir>` — dump intermediate activations to disk

---

## Architecture

The rest of this doc is for anyone extending the code — how the pipeline is
structured, where the optimizations live, and how to add a new one without
breaking the others.

### Pipeline

```text
audio.f32 (32000 × 1, fp32)
  │
  │  feature_extractor_fwd (fp32 conv0 + int8 conv1..6 interleaved with LN+GELU)
  ▼
(99, 512) time-major fp32
  │
  │  LayerNorm over 512 channels + int8 linear 512→1024
  ▼
(99, 1024) time-major fp32
  │
  │  pos_conv_embed_fwd (grouped conv, residual add)
  ▼
(99, 1024)
  │
  │  24 × encoder_layer_fwd:
  │     ln1 → attention (Q/K/V int8 linears, per-head fp32 sgemm, out int8) + residual
  │     ln2 → FFN (in int8, GELU, out int8) + residual
  ▼
(99, 1024)
  │
  │  post-encoder LN → mean-pool over time → projector (1024→256) → out (256→2)
  ▼
(2,) logits → softmax → {human, voicemail}
```

All shapes are fixed because `INPUT_SAMPLES = 32000`. The feature extractor's
output timestep count `T = 99` is compile-time constant (`T_OUT` in
[c/wav2vec_vm.c](c/wav2vec_vm.c)).

### Key data structures

#### `qw_t` ([c/wav2vec_vm.h](c/wav2vec_vm.h))

One "quantizable weight". Either `f32` is set (fp32 weights) or `q8` + `scale`
are set (int8 weights with per-output-row scale). Optionally, `prepack` holds
the sgemm-block-layout version produced at `model_load`.

```c
typedef struct {
    const float  *f32;
    const int8_t *q8;
    const float  *scale;
    sgemm_s8_prepack_t *prepack;
    int rows, cols;
} qw_t;
```

Runtime dispatch in `linear()` / `conv1d()`: `prepack` → `sgemm_s8rm_prepacked`,
else `q8` → `sgemm_s8rm` (runtime-packs B each forward), else `f32` → `sgemm_rm`.

#### `forward_scratch_t` ([c/wav2vec_vm.c](c/wav2vec_vm.c))

All per-forward scratch buffers. Allocated once per caller thread; shared
`model_t` stays read-only. Size is a compile-time constant since all tensor
shapes are fixed.

- `conv_a`, `conv_b` — feature-extractor ping-pong buffers (~13 MB each)
- `conv_col` — im2col output, sized to the largest conv's `K × T`
- `x` — main encoder activation (T × HS)
- `pos_scratch`, `tmp_T_H`, `tmp_T_F`, `attn` — per-layer scratch

Total: ~30 MB per worker thread.

#### `sgemm_s8_prepack_t` ([c/sgemm.c](c/sgemm.c))

Opaque handle holding B weights pre-packed into the int8 micro-kernel's tile
layout. Built once at `model_load` via `sgemm_s8_prepack`. Only produced when
SDOT/SMMLA is available — elsewhere it returns NULL and runtime re-packs.

Layout: `num_kb × num_jb` arrays of `int8_t*`, one block per `(KC, NC)` tile.

### Optimization strategy

#### 1. Weight quantization (W8)

`extract_weights.py` emits two directories:

- `weights-fp32/` — raw fp32, used for validation and on non-ARM hosts.
- `weights-int8/` — symmetric int8 + per-row fp32 scale for the heavy GEMMs
  (all 6 matmuls in each encoder layer × 24 layers, feature extractor convs
  1..6, feature projection, classifier head). Conv0 stays fp32 (its K=10 isn't
  int8-kernel-aligned and it's tiny anyway).

Only the *weight* matrices are quantized. Biases, LayerNorm gamma/beta, and
pos_conv stay fp32.

#### 2. W8A8 int8 compute (SDOT / SMMLA)

On ARM with `+dotprod` (M1+, Graviton 2+) or `+i8mm` (M2+, Graviton 3+),
`sgemm_s8rm_prepacked` runs true int8 arithmetic:

- Pack A: quantize fp32 activations to int8 per-row at pack time (dynamic quant).
- Pack B: already in int8 block layout from the prepack step.
- Micro-kernel: `vdotq_laneq_s32` (SDOT) or `vmmlaq_s32` (SMMLA) accumulates
  int32 partial sums.
- Epilogue: dequantize via `(a_scale × b_scale) × int32_sum` into fp32 output.

Accuracy cost: probabilities drift up to ~1.5e-2 from the fp32 PyTorch golden;
classification stays correct.

#### 3. Pre-packing

`pack_B_s8_repack` re-orders int8 weights into the micro-kernel's expected
block layout. We do this once at `model_load` and store blocks in
`sgemm_s8_prepack_t`, so every `sgemm_s8rm_prepacked` call skips pack_B entirely.
Per-forward savings: ~10% single-stream, ~20% at high concurrency (where pack_B
redundancy across workers dominates).

#### 4. N-split thread dispatch

For transformer linears (`M = T = 99` small, `N` large: 1024–4096), the
dispatcher partitions the N dimension instead of M so each worker packs a
disjoint slice of B instead of re-packing the full B. Implemented in
`dispatch()` in [c/sgemm.c](c/sgemm.c) — picks the larger of M/N.

#### 5. Feature extractor (T × C) layout

`feature_extractor_fwd` ([c/wav2vec_vm.c](c/wav2vec_vm.c)) keeps data in
time-major layout through all 7 conv layers. `conv1d` with `groups == 1`
accepts `(in_t × in_c)` input and produces `(out_t × out_c)` output directly.
No transposes between conv → LN → GELU → next conv. Pos_conv (groups=16)
still uses channels-first.

#### 6. SMMLA dispatch tree

[c/sgemm.c](c/sgemm.c) gates the int8 micro-kernel at compile time:

```c
#if HAS_SMMLA       // SMMLA      4x8 tile (2×2 subtile × 8 per k-chunk=8)
#elif HAS_SDOT      // SDOT       4x8 tile (4-wide dot × 8 per k-chunk=4)
#elif HAS_VNNI_S8   // AVX-VNNI   4x8 via four 4×2 sub-tiles (dpbusd, k=32)
#elif HAS_AVX2_S8   // AVX2       4x8 via four 4×2 sub-tiles (widen+vpmaddwd, k=16)
#else               // dequant B to fp32, use fp32 micro-kernel
```

Each path has its own pack layout: interleaved row/col pairs for SMMLA,
SDOT-style k-chunked blocks, or tight `(rows × kc)` rows for AVX2/VNNI. VNNI
additionally offsets A by +128 at pack time (so it can use `dpbusd`'s u8×s8
operand pattern) and carries a per-column correction term into the epilogue.
`S8_K_ALIGN` enforces the k-chunk size (8 / 4 / 32 / 16 respectively).

#### 7. AVX2 fp32 (x86)

When `__AVX2__ && __FMA__` are set, `micro_kernel_4x8` uses a 256-bit FMA
kernel: one 32-byte B load per k-iter, 4 broadcasts of A values, 4 FMAs.
Four persistent `__m256` accumulators easily fit the 16-YMM budget.

#### 8. Dispatch summary

| weight format | host | path |
| --- | --- | --- |
| fp32 | ARM | `sgemm_rm` + NEON `micro_kernel_4x8` |
| fp32 | x86 AVX2 | `sgemm_rm` + AVX2 `micro_kernel_4x8` |
| fp32 | scalar | `sgemm_rm` + scalar (auto-vec) |
| int8 | ARM +i8mm | `sgemm_s8rm_prepacked` + SMMLA kernel |
| int8 | ARM +dotprod | `sgemm_s8rm_prepacked` + SDOT kernel |
| int8 | Ice Lake / Alder Lake+ / Zen 4+ | `sgemm_s8rm` → AVX-VNNI kernel (`dpbusd`) |
| int8 | x86 AVX2 (Haswell–Skylake) | `sgemm_s8rm` → AVX2 int8 kernel (widen+vpmaddwd) |
| int8 | pre-Haswell x86 / old ARM | `sgemm_s8rm` → dequant-to-fp32 fallback |

### File guide

- [c/main.c](c/main.c) — CLI, worker pool, pthread dispatch.
- [c/wav2vec_vm.h](c/wav2vec_vm.h) / [c/wav2vec_vm.c](c/wav2vec_vm.c) —
  model definition, weight loading, forward pass (FE, encoder, classifier).
- [c/sgemm.h](c/sgemm.h) / [c/sgemm.c](c/sgemm.c) — pack functions, micro-kernels,
  macro-kernel, dispatch + thread pool, prepack helpers.
- [c/Makefile](c/Makefile) — SIMD feature detection per host.
- [extract_weights.py](extract_weights.py) — fp32 → int8 weight conversion.
- [prep_audio.py](prep_audio.py) — mp3/wav → 32000-sample `.f32` PCM.

### Adding a new optimization

**New int8 ISA path** (e.g. AVX2 VNNI, RVV):

1. Add feature macros like `HAS_VNNI` at the top of [c/sgemm.c](c/sgemm.c).
2. Extend the int8 pack + micro-kernel preprocessor tree — give your kernel
   its own pack layout if needed.
3. Update `S8_K_ALIGN` if your kernel has different K granularity.
4. Update the dispatch in `macro_kernel_s8`.
5. Add autodetect to [c/Makefile](c/Makefile).

**New quantizable weight**:

1. Change the field in `model_t` from `float *` to `qw_t`.
2. In `model_load`, replace the `LOAD(...)` call with
   `load_qw(m, weights_dir, "...", rows, cols, &m->field)`. This picks up
   either the fp32 or the `.q8.bin` + `.scale.bin` pair and calls
   `sgemm_s8_prepack` when int8 compute is available.
3. Add the path to the `quantize_targets()` set in [extract_weights.py](extract_weights.py).
4. In `model_free`, free the prepack handle.
5. Use `linear()` at the call site (dispatches on fp32/int8/prepacked automatically).

**New forward-pass op** (e.g. new activation, attention variant):

1. Add scratch buffers to `forward_scratch_t` if needed. Sizes are compile-time
   constants derived from `T_OUT` / `INPUT_SAMPLES`.
2. Consume an `(N, C)` row-major layout by default (matches how the FE and
   encoder produce their outputs).

**New platform**:

1. `_GNU_SOURCE` is already defined; `clock_gettime(CLOCK_MONOTONIC)` and
   `aligned_alloc` are C11/POSIX, so any glibc ≥ 2.16 / macOS ≥ 10.15 should
   build.
2. If SIMD intrinsics aren't available, the scalar fallbacks in
   [c/sgemm.c](c/sgemm.c) and [c/wav2vec_vm.c](c/wav2vec_vm.c) cover every op.
3. Int8 weights fall back to dequant-at-pack → fp32 compute automatically.

### Non-goals

- Training / fine-tuning — this is inference only.
- Batched inference — the model assumes batch size 1; multiple requests run as
  independent pthreads (each with its own `forward_scratch_t`).
- GPU / Metal / CUDA — pure CPU SIMD.
- Fused kernels — each op (conv, linear, LN, GELU) is a separate pass over
  activations. Gains from fusion are probably <10% and would complicate the
  (T × C) layout invariant.
