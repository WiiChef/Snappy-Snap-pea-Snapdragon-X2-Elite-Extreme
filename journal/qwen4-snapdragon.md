# Qwen4-35B-A3B on Snapdragon X2 Elite Extreme (Hexagon NPU): journal

Running notes, newest last. Machine: Zenbook A16, X2 Elite Extreme, 48 GB RAM, Hexagon v81 NPU (8 HVX, 1 HMX,
8 MB VTCM). Engine: our llama.cpp NPU tree (patches in [NPU.md](../NPU.md)) on branch `qwen4`.

## 2026-12-04

### The model

Qwen4-35B-A3B came out on 2026-12-03 (`Qwen/Qwen4-35B-A3B`). Tested here: `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`
(abliterated, same recipe as ggml-org's GGUFs: hyper-connection, `ssm_alpha/beta` and `ple_conv1d` tensors in BF16,
the n-gram table at Q8_0, or Q5_0 in Q4_K_M). Checksums of the downloaded Q4_K_M and MTP Q8_0 match the repo.

Architecture, from the model card and `src/models/qwen4exp.cpp`:

| Part | Qwen4 | vs Qwen3.6-35B-A3B |
|---|---|---|
| Layers | 40 = 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention), each with MoE | same layout, QSA replaces full attention |
| MoE | 256 experts x 512, 8 routed + 1 shared, hidden 2048 | same |
| Gated DeltaNet | 32 V / 16 QK heads x 128 | same |
| Attention | 16 Q / 2 KV x 256; QSA indexer (4 heads x 128) keeps the top 512 blocks of 4 tokens (2048 tokens) | new indexer |
| Residual | 4-branch hyper-connections, rank 256: residual stream is 4 x 2048; per layer two `hc_*_down_inject` (8192 -> 260) and two `hc_*_up` matmuls, BF16 | new |
| N-gram embedding | `per_layer_token_embd`: 160M rows x 128 (16 heads of 10M bigram/trigram hashes), injected at layer 1 | new, 20B params |
| MTP | 1 layer, "trained with multi-steps", shipped as a separate `mtp-*.gguf` | Tiel's MTP head was borrowed |

Where the bytes are (Q4_K_M, 36.0 GB file): n-gram table 14.1 GB (Q5_0), routed experts 19.5 GB, everything else
~2.4 GB. The table is a `LAYER_INPUT` tensor, so llama keeps it in a CPU_Mapped buffer read from disk on demand
(load log: HTP0 22.65 GB, CPU_Mapped 13.4 GB). Per token it reads 16 rows x 88 B = 1.4 KB of it.
So the NPU side is ~22.6 GB at Q4_K_M; at Q6_K it should be about the size of Tiel Q6_K (28 GB), which ran fine.

### Porting

Upstream added Qwen4 as one commit (`add qwen4`, PR 33626: 451 lines, template/parser/vocab changes); it reuses the
`qwen4exp` architecture our tree already had, so it cherry-picked cleanly onto our NPU branch.

### First run: 2.5 tok/s

Q4_K_M, `-ngl 99 -fa on -lm mmap`, plain decode: **2.52 tok/s**. `GGML_SCHED_DEBUG=2`: ~170 graph splits per token,
almost all `[blk.N.hc_attn_down_inject]` / `[hc_ffn_down_inject]` / `[output_hc_down]` running on the CPU. A weight in
the NPU buffer used by a CPU op is copied (and untiled) every token, 80 times per token.

`GGML_HEXAGON_UNSUPLIST=1` listed the rejected ops: BF16 `MUL_MAT` 8192 -> 260 and 8192 -> 256 (the HC projections),
Q5_0 `GET_ROWS` from the n-gram table (expected, CPU), and the BF16 `ple_conv1d` `SSM_CONV` with its `CONT`/`CPY`.
Codex (gpt-6.2-sol, read-only) read the support path in parallel and pointed at the per-token weight copy.

Cause: float weights with >= 32 rows are repacked as F16 tiles, and the tiled HVX kernel stages a strip covering all
of K per HVX thread. At K = 8192 that is 32 x 8192 x 2 B = 512 KB per strip, which with double buffering over 8
threads does not fit the 8 MB VTCM, so the solver rejected the op. At K = 2048 (indexer, `ssm_beta_alpha`) it fits.

Fix (`c9343345`): float weights wider than 4096 stay untiled and use the streaming BF16 HVX kernel.
**Q4_K_M plain decode 2.52 -> 29.10 tok/s** (llama-bench tg64).

Still on the CPU, once per token: the n-gram gather (cheap) and the BF16 `ple_conv1d` with its `CONT`/`CPY`.

### Where the time goes after the fix (Q4_K_M, 1 token)

NPU profile (`GGML_HEXAGON_PROFILE=1`, llama-cli, ~29 ms of NPU ops per token; the rest is CPU work and handoffs):

| ms/token | What |
|---|---|
| 4.4 | `attn_qkv_gate` (30 GDN layers, Q4_K/Q6_K) |
| 4.4 | routed experts gate+up (`MUL_MAT_ID_NX`) |
| 2.9 | output head (Q6_K, 248k rows) |
| 2.7 | routed experts down |
| 5.9 | the four hyper-connection matmuls x 40 layers (BF16, ~680 MB/token at ~116 GB/s) |
| 1.5 | `ssm_out` |

The HC matmuls now run at about the DRAM rate, so they cost bytes, not kernel time: Q8_0 HC weights would save
~2.9 ms/token (~10%), at some precision cost (the earlier Qwen3.8-Flash-Next work had a `hcq8` variant).
Each token runs as 4 NPU batches: the 1782-op main graph, a 60-op one, and two 2-3 op ones between the CPU
n-gram gather and `ple_conv1d`.

### Higher quants: does keeping the n-gram table off the NPU make Q6_K fit?

Q6_K file: 51.0 GB, of which the n-gram table is 21.8 GB (Q8_0) and the routed experts 26.4 GB. Load log:
**HTP0 29.27 GB, CPU_Mapped 20.75 GB** (the table, paged from disk). The NPU side is about Tiel Q6_K's size.
Made room on C: by moving Tiel Q6_K to D: and deleting the Qwen3.8-Flash-Next files (user's call).

**Yes: Q6_K runs.** llama-bench tg64 25.9 tok/s; through llama-server (256 tokens, greedy) 28.2 / 28.5 tok/s
(code / prose) against 29.9 / 29.8 for Q4_K_M. Q6_K costs only ~5% because the routed experts are a small part of a
Qwen4 token; the BF16 hyper-connections, the dense layers and the output head dominate. Free RAM during the run:
1.6-4.6 GB (the table's touched pages fill the rest as cache); commit 43-45 of 67.6 GB.

The first request after loading pays for the table's page faults from disk: 49 s for a 46-token prompt on the first
Q6_K run, then normal (60-100 tok/s prefill). Bench scripts now send a warmup request first.

Q8_0 (59.4 GB file) is not tried: its NPU side would be ~37.6 GB, above what this 48 GB machine can hold safely.

### Quality: Q4_K_M vs Q6_K

`llama-perplexity` on the NPU, 6 KB English text, 256-token chunks, Q6_K as the reference (no BF16 reference here):
PPL 3.96 (Q6_K) vs 3.98 (Q4_K_M), ratio 1.005 +/- 0.021; **mean KLD 0.131, 99th percentile 1.56, same top token
88.9%**. Short text, so rough, but Q4_K_M visibly diverges from Q6_K; Q6_K is the quality pick.

### MTP

The MTP head ships as a separate sidecar (`mtp-*.gguf`, 2.0 GB at Q8_0), loaded with
`--spec-type draft-mtp -md mtp-Q8_0.gguf`. Its own output head is a full 248k-row Q8_0 copy, read on every draft step
(0.54 GB, ~4.6 ms at DRAM rate). Our reduced-vocab draft head (patch 0031) was only wired into the Qwen3.6 graph;
`661f7211` adds it to the qwen4exp MTP graph. New 64k list from Qwen4's tokenizer
([qwen4-draft-vocab-64k.txt](../scripts/npu/qwen4-draft-vocab-64k.txt); 94% overlap with the Qwen3.6 list).

| tok/s, code / prose (256 tokens, greedy) | Q4_K_M | Q6_K |
|---|---|---|
| Plain | 29.9 / 29.8 | 28.2 / 28.5 |
| Gated MTP-3 (p-min 0.7), full draft head | 30.0 / 27.7 | |
| Gated MTP-3 + 64k draft head | **33.9 / 32.5** | 30.2 / 29.7 |
| Gated MTP-2 + 64k draft head | | **30.4 / 30.9** |

Acceptance is high (Q4_K_M code 139/166 = 84%, prose 126/144 = 88%; Tiel's prose was 83%), but MTP gains much less
than on Qwen3.6 (+25-30% there). Profile by row count: the untiled BF16 HC kernel costs ~35 us per op at 1 row,
~60 at 2, ~80 at 3, so a 4-row verify pays for the 80 HC matmuls almost once per row. In `hvx_mm_2d_flat` the
weight DMA for the next row pair is only queued after the compute (the dst DMA shares the queue, so it cannot simply
be pushed earlier), and each activation-row pair redoes the BF16->F32 conversion.

MTP text is not identical to plain greedy (different batch shapes in verify); not yet measured how far.

A side bug worth recording: my bench script used `$n` as the loop counter and `$N` as max_tokens; PowerShell
variables are case-insensitive, so the first requests asked for 1 and 2 tokens. That was the "server stops after one
token" seen early on, not the model.

### Next levers (not done yet)

1. HC verify cost: double-buffer the weight DMA in `hvx_mm_2d_flat` (separate queue for dst), and a 2x4 BF16 vec-dot
   so each weight pair is converted once for four rows. Or convert HC weights to Q8_0 (half the bytes, fast
   multi-row quant kernels) after a KLD check.
2. QSA: below 2048 tokens the indexer selects everything; skip it there (exact).
3. `ple_conv1d` BF16 conv and the n-gram gather still bounce to the CPU once per token (3 extra NPU batches).

### Pushing toward Qwen3.6 speed: a lean Q4_0 build

Goal set by the user: get Qwen4 close to Qwen3.6-35B-A3B on this machine (Q4_0: ~59 tok/s plain, 74 / 64 with MTP-4).

`Q4_0-hcq8.gguf` (41.7 GB), requantized from Q6_K: `--pure` Q4_0, with the n-gram table and the hyper-connection
weights at Q8_0 (`--tensor-type per_layer_token_embd=q8_0 --tensor-type "hc_=q8_0"`) and `ple_conv1d` at F32 (so its
conv runs on the NPU too). Routers stay F32. Only the n-gram `GET_ROWS` is left on the CPU: 2 graph splits per token.

| tok/s, code / prose (256 tokens, greedy) | Q4_0-hcq8 |
|---|---|
| Plain (llama-bench tg64 39.7) | 39.6 / 39.5 |
| MTP-3, Q8_0 sidecar | 36.2 / 32.6 |
| MTP-3, sidecar requantized to Q4_0 (`--pure`) | **43.5-44.1 / 40.9-41.4** |
| MTP-4, Q4_0 sidecar | 42.5 / 40.7 |

One-token NPU profile: 22.3 ms of ops per token (wall ~25 ms). Experts gate+up 3.9, `attn_qkv_gate` 3.2, experts
down 2.1, output head 1.9, `ssm_out` 1.2, the four HC matmuls 3.9 in total, router (F32) 0.5.

Where the bytes go per token: the dense weights (read every token) are ~1.5 GB, the 8 routed experts only ~0.57 GB.
Unlike the file size, which the experts dominate, decode speed is set by the dense layers.

**Why MTP gains so little here.** With 85% acceptance a step yields ~2.1 tokens but takes ~47 ms against 25 ms for
one plain token. By row count (MTP profile), a Q4_0 matmul costs +35% per extra row: `attn_qkv_gate` 100 / 134 / 173
/ 205 us for 1 / 2 / 3 / 4 rows, the output head 1.9 / 2.5 / 3.3 ms; Q8_0 HC the same. One row is bandwidth-bound
(~140 GB/s); 2-4 rows are compute-bound in the HVX kernel, whose 4-column variant already unpacks each weight tile
once: per 32x32 tile and column it needs 8 `vrmpy` plus ~5 ops of scaling, the HVX int8 floor.

**Host overhead.** `LLAMA_STEP_TIMING` + per-input timing: `set_inputs` cost 0.75-1.9 ms per step, nearly all in the
n-gram input, all of it `PrefetchVirtualMemory` on the n-gram rows. Moving the prefetch to a worker thread
removed it from the step, but end-to-end speed did not change (A/B, alternating runs: 43.5/40.9 and 44.1/41.4 async,
43.6/40.9 and 43.8/41.2 sync). Skipping the prefetch entirely made a short run slower. Kept async, not a lever.

**Quality check (bad news).** New eval: 18 KB of mixed prose and C++ (4608 tokens, 9 chunks of 512), Q6_K as the
base logits:

| vs Q6_K | KLD mean | 99% KLD | same top | PPL ratio |
|---|---|---|---|---|
| Q4_K_M (repo) | 0.177 | 2.21 | 89.8% | 1.033 |
| Q4_0-hcq8 (pure Q4_0, no imatrix) | **0.306** | 3.45 | 84.3% | 1.073 |

The fast build loses clearly more than Q4_K_M. Next: an importance matrix (computed on Q6_K, NPU) for the Q4_0
requant, and keeping the small sensitive tensors at Q8_0, both of which cost no decode speed.

### Correction: the NPU itself was the biggest "quant error" (a prefill bug, not chat)

The KLD numbers above used NPU logits on both sides. Q6_K on the CPU against Q6_K on the NPU gave **KLD 0.31, and
CPU perplexity 5.6% lower** (2.556 vs 2.712), larger than any quant step. New reference: Q6_K logits computed on the
CPU (`--device none`), all NPU runs measured against it.

Bisect (3 chunks, KLD vs CPU; baseline 0.332):

| Change | KLD |
|---|---|
| `GGML_HEXAGON_OPLOWER=0` (no F16 lowering), `OPFUSION=0`, `OPQUEUE=1` | 0.33, 0.32, 0.33 |
| Any of GDN / FA+indexer / SSM_CONV / norms moved to the CPU (graph splits) | 0.085-0.09 |
| `GGML_HEXAGON_OPBATCH=1` (one op per DSP batch) | 0.090 |
| Per-op full dcache clean+invalidate, DMA drain, HMX queue drain, HMX suspend/wake, VTCM zero or 0x7f fill (new debug bits in `GGML_HEXAGON_DBG_FLAGS`) | 0.332 (bit-identical) |
| `GGML_HEXAGON_MM_SELECT=1` (no HMX matmuls at all) | **0.053** |
| `GGML_HEXAGON_HMX_DENSE_MIN=100000` (dense matmuls off HMX) | 0.331 |
| `GGML_HEXAGON_ID_HVX_MAX=100000` (MUL_MAT_ID off HMX) | **0.072** |
| `GGML_HEXAGON_HMX_MOE_REDUCE=0` | 0.332 |
| one chunk (one sequence per batch) | 0.066 |
| `-b 512` (one sequence per batch, 3 chunks) | **0.080** |

So: **prefill batches that pack several sequences, run through the HMX `MUL_MAT_ID` (expert) path, come out wrong.**
The error is deterministic and depends on how ops are grouped into DSP batches, yet a per-op dump of every op
descriptor the host sends (`GGML_HEXAGON_DESC_DUMP`) is byte-identical between a bad and a good grouping, and no
per-op DSP-side reset changes a bit. Not found yet. Codex (gpt-6.2-sol, read-only) audited the path; its leads (DMA
publish asm without a memory clobber, leftover worker DMA completions, a 32-bit mapping-reuse mask over 64 slots) were
checked: no leftover completions were detected, and the clobber and the 64-bit mask (both real issues, now fixed) did
not change the result.

What it means in practice: `llama-perplexity` (4 sequences per batch) and multi-slot servers hit it; llama-server with
one slot (`-np 1`, our setup) and MTP verify never put two sequences in a batch, and decode runs on HVX
(`-ub 1` run: KLD 0.077). Chat is not affected. All quant comparisons from here on use the CPU base and `-b 512`.

The residual ~0.07 KLD of NPU Q6_K against CPU Q6_K is the NPU numerics (Q8 activations, F16 paths); with HMX off
entirely it drops to 0.053, so HMX fp16 costs a little too.

## Stock Q6_K: MTP with one draft token (2026-12-04)

Q6_K weights are unchanged, and the KLD against the CPU stays at 0.0510.

- **No CPU round trips in decode.** The `unsup SSM_CONV/CONT/CPY bf16` lines appear only during load-time probes. Decode already runs the GatedDeltaNet conv fused on the NPU.
- **Kernels are at the bandwidth wall at N=1.** Q6_K and BF16 matmuls run at 112-136 GB/s, against a ceiling of about 145.
- **Verify cost is the lever.** At N=4 (MTP-3) the dense ops cost about 1.9x their N=1 time, and the MoE about 2.6x. At N=2 the dense ops cost only about 1.1x, so `--spec-draft-n-max 1` wins.
- **Flat-kernel ring prefetch.** The flat HVX matmul (BF16 K=8192 hyper-connection `down_inject`) fetched weight rows only after computing the previous pair. At N=2 it cost 1.7x N=1. It now ring-prefetches the rows and stages outputs for a single DMA: 59.6 -> 38.5 us.
- **Deferred conv-history store.** The rs_replay store ran before SSM_CONV. That freed `cols` early, and allocator reuse blocked the CONT(transpose)->SSM_CONV fusion in 24 of 30 layers. The store now runs after SSM_CONV+SILU, cutting the conv path from 66 to 14 us per layer.
- **What is left in the N=2 verify.** It takes about 41 ms of NPU time against 31 ms at N=1. Half of the extra is the MoE expert union (about 13-14 distinct experts per 2 tokens), which is pure bandwidth.

| Build (KLD vs CPU Q6_K) | MTP-1, Q4_0 head, p-min 0.3 (tok/s, code / prose) |
|---|---|
| Q6_K (0.051), no MTP | 28.2 / 28.5 |
| Q6_K (0.051) | **38.5 / 36.5** |
| C6-x6-iq4 (0.162) | 45.5 / 42.1 |
| IQ4_NL-imx (0.210) | 49.5 / 45.2 |

At about 1.9 tokens per step, stock Q6_K tops out near 43 tok/s. Matching qwen3.6 (about 48 tok/s) needs fewer weight bytes, and so a lower-accuracy mix.

### Later on 2026-12-04: merged MTP draft pass, p-min, and Q8_0 HC attempts

- **Merged draft pass.** The MTP catch-up decode now runs in the same draft-model pass as the draft token (device rows, one head): 36.8/34.5 -> 38.7/35.4 tok/s back to back, with the same acceptance. `LLAMA_MTP_NO_MERGE=1` restores the separate passes.
- **p-min sweep** with 1 draft token: 0.1 -> **40.4 / 36.9**, 0.3 -> 38.7 / 35.4, 0.5 -> 38.1 / 35.7, 0.7 -> 37.0 / 34.3. This is stock Q6_K weights, KLD 0.051.
- **HC weights at Q8_0.**
  - On the tiled w8a8 path, KLD is 0.086 and speed 43.2 / 39.2.
  - Rounding only the weights through Q8_0 and back to F16 gives KLD 0.055, so the loss comes from the Q8 activations.
  - A new flat Q8_0 kernel with F16 activations (opt-in, `GGML_HEXAGON_HC_Q8_FLAT=1`) reaches KLD 0.057, but it is slower than BF16. Unpacking the 34-byte blocks and DMAing pairs of K=256 rows costs more than the bytes saved.
- **Q5_K experts:** KLD 0.094 at 40.0 / 37.1. Not worth it.
- **Op batch size** (256 / 512 / 4096) makes no difference.

### Correction (2026-12-04): qwen3.6 is Q6 too

The qwen3.6 reference (`Tiel-Coder-35B-A3B-MTP-q6kexp.gguf`, 27.8 GB) uses Q6_K experts, so the gap to qwen4 is not bit width.

- **The real gap is the hyper-connection weights.** Both models use 8 of 256 experts per token, with a 2048 hidden size and 40 layers, so expert and attention reads are about the same.
- qwen4 adds 4 BF16 HC projections per layer, about 680 MB per token.
- That makes about 3.2 GB read per token for qwen4 against about 2.5 GB for qwen3.6 (estimated): 48 / 1.27 = about 38 tok/s, which matches the measured 40.
- **Lever:** cut the HC bytes without Q8 activations, for example a faster Q8_0 weight / F16 activation kernel.

### 2026-12-04 (evening): fused Q8_0 HC kernel, split layout

Per-call times (test-backend-ops perf, us; BF16 / old flat Q8 dequant / new split-fused / tiled w8a8):

| shape | BF16 | old flat Q8 | split fused | tiled W8A8 |
|---|---|---|---|---|
| hc_down m=260 k=8192 N=1 | 32 | 60 | **28.8** | 19 |
| hc_down N=2 | 35 | 72 | 41 | 30 |
| hc_up m=8192 k=256 N=1 | 29 | 120 | 62 | 16 |
| hc_up N=2 | 30 | 550 | 79 | 21 |

- **Split layout.** At load, rows become k int8 quants followed by k/32 fp16 scales: same size, a byte permutation. The scales broadcast with one vdelta each; controls come from a small solver script.
- **Scalar scale loads were the big trap.** Reading the scales as scalars from VTCM made the kernel about 500 us. Vector loads plus vdelta fixed it.
- **Still compute-bound.** hc_up (k=256) loses to BF16: 8192 short rows, each with a reduction.
- **Build gotcha.** Build with a wrapper around `build-npu-wt.cmd`. It signs libggml-htp.cat and copies the .so files to bin. Without it the old libraries run, and new unsigned ones fail with 0x80000406.
- **Upstream (fetched 12-04, 157 commits newer than our 11-28 base):**
  - c2d2fc6a: online FWHT-32 rotation for HMX W8A8, quant-scale tensors, rms_norm+matmul fusion, and a matmul-ops.c split into 3 files (13.5k lines).
  - bd9a15f6: W8A8 rescale and GLU epilogue.
  - 74e7f446: official qwen4 model.
  - 7dca4a8d: simpler qwen4exp PLE conv.
  - The FWHT rotation could make the fast tiled W8A8 path accurate for HC weights.

### 2026-12-04 (night): HC rotation and Unsloth UD-Q6_K

- **Hadamard-32 rotation of the HC weights.**
  - Rotated at quantize time with `LLAMA_QUANT_HC_ROT=1` in COPY mode; the activations get the same rotation in the graph via `LLAMA_HC_ROT=1`.
  - HC Q8_0 on the tiled W8A8 path: KLD **0.059**. That compares with 0.086-0.103 unrotated, 0.055 weight-only Q8_0 and 0.051 for stock Q6_K.
  - Speed 2.8 tok/s for now: the graph-op rotation falls back to the CPU, and the MTP head isn't rotated. It needs a fused NPU FWHT on the HC activations.
  - First run gave KLD 3.0: output_hc_* weights weren't rotated, so the head HC mix must skip the rotation (il < 0).
- **Unsloth UD-Q6_K (original model, not Uncensored; 50.9 GB), tensor types from the header:**
  - HC weights at Q8_0.
  - Attention, qkv_gate, ssm_out, shared experts and output at Q8_0.
  - Expert gate/up at Q5_K in 16 layers, the rest Q6_K; down at Q6_K.
  - PLE key/value at BF16.
  - MTP built in at Q8_0.
- **Unsloth NPU speed:** plain 29.6 / 29.8 tok/s against our 28.2 / 28.5. With its built-in Q8_0 MTP head, 35.7 / 35.1 against our 40.6 / 37.0 (Q4_0 head).
- **Plan (user):** exhaust NPU optimizations first, then tune a custom mix at Q6 accuracy.
- **Unsloth UD-Q6_K, NPU against a CPU run of the same file:** KLD **0.081** (99% 1.17, top 93.1%, PPL ratio 0.999). Our stock Q6_K, NPU against CPU of the same file, is 0.051.
  - Both numbers are backend error only: the NPU quantizes activations to int8 for all tiled matmuls (Q6_K and Q8_0).
  - Unsloth's extra Q8_0 tensors (HC, attention, output) add about 0.03 on the NPU.
  - So an online FWHT on W8A8 activations could improve accuracy for every tiled matmul, Q6_K included. Upstream enables FWHT on Q6_K and Q8_0 by default in HMX for this reason.

## 2026-12-04 — HC Q8_0 + Hadamard via prism.hadamard metadata (one NPU op)
- Quantizer (LLAMA_QUANT_HC_ROT=1, COPY 8) now writes prism.hadamard v1 metadata (block 32, identity signs) listing
  blk.N.hc_{attn,ffn}_{down_inject,up}; llama-model allowlist gained QWEN4EXP + those kinds; graph hc_had32 removed —
  build_lora_mm inserts MUL_MAT_HADAMARD (HTP_OP_HADAMARD) automatically. MTP draft gguf is untouched (own hdmd, empty).
- KLD Q6K-hc8rot vs CPU Q6_K: 0.0578 (99% 0.97, top 94.5%, PPL ratio 0.979). Stock Q6_K: 0.051.
- Speed, back-to-back A/B (same thermal state):
  - plain: hcrot 29.4 / 29.6 (earlier stock 28.2 / 28.5)
  - MTP-1: stock 38.0 / 34.5, hcrot 38.4 / 35.4 (acceptance unchanged: 123/131, 114/140)
- Verdict: +1–4% speed for +0.007 KLD. HC bandwidth saving is mostly eaten by the extra Hadamard ops and act quant.
  Marginal; stock Q6_K stays the default unless we take the gain.
- Decision (user, 2026-12-04): dropped. Experiment code reverted (quant rotation, prism allowlist, graph rotation), Q6K-hc8rot.gguf deleted, binaries rebuilt stock. Stock Q6_K + MTP-1 remains the NPU config.

## 2026-12-04 — Stock Q6_K decode profile: kernels are at the DRAM roof
- `GGML_HEXAGON_PROFILE=1` + `-v` (profile lines are debug level); aggregated per token.
- One decode token: NPU ops 28.4 ms inside a 29.4 ms batch (no gaps on the NPU). Wall ~34 ms plain.
  MUL_MAT 16.0, expert gate+up 4.4, expert down 2.4, q/k/v + shexp NX 1.9, GDN 1.0, everything else < 0.5.
- Bandwidth per op: attn_qkv_gate 137 GB/s, output head 142, q/k/v 135, BF16 HC 135, ssm_out 125, experts 122,
  GDN state 127. Peak ~140 GB/s. No kernel headroom left for single-token decode.
- Remaining gap: ~5 ms/token host time + three tiny batches from the layer-1 PLE conv split.
- Tried upstream 7dca4a8d (PLE conv simplification): slower on the NPU. Alternating MTP-1 A/B:
  new 34.9/32.6, 34.9/33.0 vs stock 37.4/33.9, 39.7/36.1. Reverted.
- Conclusion: NPU tuning for stock Q6_K is done; next lever is the custom model mix (at Q6 accuracy).

## 2026-12-05 — Custom mix: sensitivity sweep (requant from Q6_K, imatrix-q6k, NPU KLD vs CPU Q6_K)
- Trap: `llama-quantize ... Q6_K` without pins converts BF16 HC, ssm_beta_alpha and ple_conv1d too. Pin them
  (`--tensor-type hc_*=bf16 ssm_beta_alpha=bf16 indexer.q_proj=bf16 ple_conv1d=f32`). Control with pins: KLD 0.054.
- Unpinned first sweep (baseline 0.078–0.080): qkv_gate Q5_K +0.002, output Q5_K +0.001, experts gate/up Q5_K +0.008,
  down Q5_K +0.008. Router to F16 was not applied.
- Pinned: qkv_gate + output Q5_K together KLD 0.068 (+0.015) — rejected.
- HC at Q6_K (unrotated): KLD 0.075, MTP-1 alternating A/B 41.3/38.4, 41.3/38.2 vs stock 39.9/35.6, 38.7/34.7
  (+5–9%). Biggest lever so far, but fails Q6 accuracy without a fix (Hadamard rotation took Q8_0 HC 0.086 → 0.058).

## 2026-12-05 — HC at Q6_K + Hadamard-32 rotation
- Quantized from Q6_K with pins + imatrix, LLAMA_QUANT_HC_ROT=1 (prism.hadamard metadata, MUL_MAT_HADAMARD on NPU).
- KLD 0.069 (99% 0.93, top 93.6%). Unrotated HC Q6_K 0.075, pinned control 0.054, stock 0.051.
- MTP-1 alternating A/B: rotated 41.3/38.8, 41.2/38.8 vs stock 37.8/33.8, 39.3/35.8 (+5–15%).
- Fastest Q6-family result so far, but +0.018 KLD over stock: misses the Q6 target. Not adopted pending decision.
- Decision (user, 2026-12-05): dropped, it loses accuracy. Code reverted, model deleted, binaries rebuilt stock. Stock Q6_K + MTP-1 stays.

## 2026-12-05 — MTP step cost: where the extra time goes, and the draft-vocab win
- Q6_K HVX matmul by rows (attn_qkv_gate shape, test-backend-ops): 1 row 148 us, 2 rows 163 (+10%), 3 rows 223,
  4 rows 289. MTP-1's 2-row verify is cheap on the dense side.
- HMX for small batches (`GGML_HEXAGON_HMX_DENSE_MIN=2`, `GGML_HEXAGON_ID_HVX_MAX=1`): about half the speed
  (20.0/19.3 and 17.7/17.4 vs 37.9/33.9). HVX stays.
- MTP profile per step: main pass 2 rows ~41 ms NPU (plain ~31; the extra is mostly the second token's experts),
  draft ~3.4 ms of which its full 248k Q4_0 output head is ~2 ms.
- `LLAMA_MTP_DRAFT_VOCAB=scripts\npu\qwen4-draft-vocab-64k.txt` with MTP-1, alternating A/B:
  base 37.7/34.4, 38.1/34.2; v64 39.4/36.0, 39.5/36.3 (+4–6%), acceptance identical, generated text byte-identical.
  32k (Qwen3.6 list) similar speed but lost acceptance on prose. **Adopt v64.**
- Recommended config: Q6_K + `--spec-type draft-mtp -md mtp-Q4_0.gguf --spec-draft-n-max 1 --spec-draft-p-min 0.0
  --backend-sampling` + LLAMA_MTP_DRAFT_VOCAB (64k).

## 2026-12-05 — Where the NPU's KLD comes from (stock Q6_K)
KLD vs CPU Q6_K logits (CPU vs its own base: 0.000, top 100%).

| Run | KLD |
|---|---|
| Prefill path (512 batches, HMX W8A8), stock | 0.051 |
| Prefill, `GGML_HEXAGON_MM_SELECT=2` (FP16 HMX, no int8 activations) | **0.031** |
| Decode path (`-ub 1`, HVX), stock | 0.053 |
| Decode, `MM_SELECT=2` | 0.053 (HVX ignores it) |
| Decode, `GGML_HEXAGON_OPLOWER=0` | 0.057 |
| Decode, all matmuls on CPU | 0.035 |
| Decode, only the router (`ffn_moe_logits`) on CPU | **0.034** |
| Decode, router untiled F32 kernel on NPU (+/- OPLOWER=0) | 0.053 / 0.055 |
| Decode, x2 activations (int8 + int8 residual, ~15-bit) for Q6_K HVX | 0.053, +12% matmul time |
| Prefill, ops to CPU one group at a time (indexer/top-k, HC pre/post, RMS_NORM, routing softmax/argsort, MUL/ADD/SCALE, FA, GDN) | 0.051-0.057, none helps |

- **Prefill:** int8 activations in the HMX W8A8 kernels are ~40% of the prompt-path error. FP16 HMX removes it
  but costs 37% of prefill speed (512-token batch 0.82 s -> 1.30 s). Decode speed unchanged (41.0/37.3 vs 39.7/36.4).
- **Decode:** int8 activations are *not* the error source (x2 activations changed nothing). The whole matmul share
  (0.018) disappears only when the router runs on the CPU, and no NPU router kernel recovers it, even an exact F32
  one. Reading: top-8-of-256 routing flips on near-ties; a CPU router is bit-identical to the CPU reference, any
  other summation order is not. That part is mismatch with one arithmetic order, not lost precision, and can't be
  fixed on the NPU without running the router on the CPU (40 extra graph splits per token).
- `OPFILTER` with `SSM_CONV|SOFTPLUS|SIGMOID|SILU` breaks the model (KLD 10): a CPU-fallback bug, not followed up.
- All experiment code reverted; stock binaries rebuilt.
- **Final config stays:** stock Q6_K + MTP-1 + 64k draft vocab. Optional accuracy-first prompt processing:
  `GGML_HEXAGON_MM_SELECT=2` (prompt KLD 0.051 -> 0.031, prefill -37%, decode unchanged).

## 2026-12-05 — Dense prefill matmuls on FP16 HMX: prompt KLD 0.051 -> 0.041 for free
`GGML_HEXAGON_W8A8_SKIP=<regex on weight name>` keeps matching weights on FP16 HMX. KLD (512 batches) / seconds per
512-token pass:

| FP16 for | KLD | s/pass |
|---|---|---|
| nothing (all W8A8) | 0.051 | 0.82 |
| everything (`MM_SELECT=2`) | 0.031 | 1.30 |
| routed experts | 0.050 | 1.28 |
| attention only | 0.047 | 0.82 |
| ssm_out + shexp | 0.048 | 0.80 |
| attention + ssm_out | 0.042 | 0.89 |
| **attention + ssm_out + shexp (new default)** | **0.041** | **0.83** |
| + output head | 0.041 | 0.88 |

End-to-end MTP-1 + 64k vocab, alternating: dense16 38.9/36.4, 39.1/35.5 vs all-W8A8 38.6/35.3, 39.3/35.3 —
same speed. Committed locally in the llama tree (default regex `attn_|ssm_out|shexp`; empty env = old behavior).
The remaining ~0.01 to the all-FP16 0.031 sits in the routed experts, where FP16 costs 37% of prefill.

## 2026-12-05 — Router on the CPU: measured cost
`GGML_HEXAGON_NAMEFILTER='MUL_MAT:ffn_moe_logits.*'` (the regex must match the whole name, layer suffix included),
MTP-1 + 64k draft vocab, two alternating rounds:

| Setup | Code | Prose | Prompt KLD | Decode KLD |
|---|---|---|---|---|
| Router on NPU (default) | 38.3-38.7 | 34.9-35.6 | 0.041 | 0.053 |
| Router on CPU | 26.6-26.8 | 24.8-24.9 | 0.045 | 0.034 |

- The 40 extra graph splits per token cost 31% of decode speed. The router stays on the NPU.
- Prompt KLD gets slightly worse, so the decode gain is a match to the CPU's summation order, not more precision.

## 2026-12-05 — CPU-fallback KLD-10 bug narrowed
Prefill KLD with one op type on the CPU (`GGML_HEXAGON_OPFILTER`): SSM_CONV 0.042, SOFTPLUS 0.041, SILU 0.042,
**SIGMOID 3.67**. Splitting SIGMOID by tensor name (`NAMEFILTER`): `gate_sigmoid` 0.040, `beta_sigmoid` 0.039,
`shared_expert_gate_sigmoid` 0.039, all other sigmoids (HC gates, PLE) 0.043. Each group is fine alone; only all of
them on the CPU at once breaks the model. That points at graph splitting with many CPU/NPU switches per layer, not
at a wrong op. It only affects debug fallback; the NPU config never takes this path.

## 2026-12-05 — Thinking on (reasoning_effort high)

Thinking defaults to `high` (`reasoning_effort`: `low`, `high`, `xhigh`, or `off`; pass it as
`chat_template_kwargs` in the request or `--chat-template-kwargs` on the server). Same config, 512 tokens, two
alternating rounds:

| Setup | Code | Prose | Draft acceptance (code / prose) |
|---|---|---|---|
| Thinking off | 38.4-39.2 | 35.9-37.1 | 92% / 81% |
| **Thinking high** | **37.5-37.9** | **33.2-33.5** | 88% / 69% |
| Thinking high, full draft head (no 64k vocab) | 36.9 | 32.7 | 88% / 71% |

Reasoning text is harder for the MTP head to predict, which costs 2-3% on code and about 8% on prose. The 64k draft
vocab is not the cause: the full head accepts the same share and is slower.

## 2026-12-05 — Upstream MTP fixes (a105b192, 0a069810)
Cherry-picked two upstream qwen4exp MTP commits (one RMSNorm over the full hc*n_embd MTP hidden input, matching
vLLM/SGLang; eh_proj as one matmul). 512 tokens, two rounds, same config:

| | Code | Prose | Accepted (code / prose) |
|---|---|---|---|
| Thinking high, before | 37.5-37.9 | 33.2-33.5 | 239/271 / 208/302 |
| **Thinking high, after** | **38.3-38.9** | **33.4-34.7** | 242/269 / 214/296 |
| Thinking off, before | 38.4-39.2 | 35.9-37.1 | 245/265 / 229/281 |
| Thinking off, after | 37.6-37.9 | 35.3-35.9 | 241/270 / 230/280 |

Small gain with thinking on (+2-3%), neutral to slightly lower with thinking off. Kept. Output text diverges after a
few hundred tokens because a different accept pattern changes which steps run 1 vs 2 rows on the NPU.
Other upstream items not taken: the Hexagon GLU/W8A8-rescale and FA rewrites (conflict with our kernel patches; small
share of decode), `model: qwen4` (different arch from our qwen4exp GGUF), last-layer token crop (prefill only).

## 2026-12-05 — Vision
mmproj BF16 (qwen3vl_merger) works: encoder on HTP0, 1.25 s for a 640x400 image (240 tokens), whole request 7.7-8.1 s. Encoder on the CPU about 2x slower. `--no-warmup` makes the first image take ~57 s (one-time setup). F16 projector copy no faster than BF16.

## 2026-12-09 — New MTP head (Qwen 2026-12-07) and DFlash2
Thinking high, 512 tokens, our uncensored Q6_K, AC power (Simmer off: its 5 W SoC cap halves every number).

| Drafter | Code | Prose | Accepted (code / prose) |
|---|---|---|---|
| **Our MTP Q4_0, n=1 (default)** | **37.9-38.5** | **34.1-35.7** | 90% / 72% |
| Qwen 2026-12-07 MTP (ggml-org Q4_0), n=1 | 35.6-36.4 | 31.8-32.8 | 85% / 65% |
| Qwen 2026-12-07 MTP, n=2 | 39.1 | 33.2 | 78% / 63% |
| DFlash2 (foobarbif Q8_0), n=2 | 28.5 | 23.0 | 48% / 29% |
| DFlash2, n=3 | 25.8 | 19.7 | 40% / 22% |

Both new drafters were trained for the original Qwen4; on the abliterated model they accept far fewer drafts. Kept our
MTP head. They would need a test on the official model.

*Correction 2026-12-24: the DFlash2 rows are wrong. Our build gave the drafter the wrong input and rounded its token ids. See
"DFlash2, second try".*

## 2026-12-09 — Long prompts lost content: a host/NPU input race (patch 0045)
Symptom: with 20 tools in a 3k-token system prompt, the model failed to list some of them at `-ub 512`. It listed
them all at `-ub 4096`.
- A 12k-token KLD test against a pure-CPU run (4096-token chunks, `-b 2048 -ub 2048`) gave KLD 0.234 and
  perplexity +5%. With attention on the CPU it was 0.049, so attention looked guilty.
- It wasn't the attention kernel. Replaying real Q/K/V/mask inputs through `test-backend-ops` matches the CPU at
  NMSE ~6e-7. Injecting 0.3% random noise into CPU attention leaves KLD at the 0.04 floor.
- It was batching. Ending the NPU op batch after every op (`GGML_HEXAGON_BREAK_AFTER='.*'`) gave 0.048. These
  changed nothing, bit for bit:
  - every DSP-side sync, per op: cache clean, DMA drain, HMX drain, and a full DSP state reset;
  - OPFUSION=0 and OPLOWER=0.
  The op descriptors were identical with and without the breaks, so the host was handing the NPU the same work.
- Root cause, which Codex gpt-6.2-astra pointed at:
  - llama.cpp writes some inputs for the next ubatch (KV slot indices, masks, indexer and pool inputs) straight
    through `tensor->data` of the host-visible `HTP0-HOST` buffer.
  - That bypasses `set_tensor`'s `flush_sync`, while the previous graph's op batches are still queued on the NPU.
  - Its last layers then read the new indices and write K/V into the wrong slots.
  - Attention on the CPU only hid this: the CPU splits drain the NPU queue ten times per graph.
- Fix: `flush_sync()` at the end of `graph_compute`, as patch 0045. `GGML_HEXAGON_GRAPH_SYNC=0` disables it.

| | KLD vs CPU | pp2048 (@ 8k) | tg (@ 8k) |
|---|---|---|---|
| NPU, before | 0.234 | 831 (753) | 26.5 (25.2) |
| NPU, attention on the CPU | 0.049 | 640 (255) | 25.9 (20.0) |
| **NPU, patch 0045** | **0.048** | **842 (759)** | **26.7 (25.2)** |

With MTP and `-ub 4096`, after the fix:
- Prompts: 3k tokens in 4.8 s, 9k in 12.2 s; the 20-tool listing is correct at both `-ub 512` and `-ub 4096`.
- Decode: 39-41 tok/s.

Earlier KLD numbers on this page used 512-token chunks: one ubatch per decode, with the logits read in between, so
they never hit the race.

Upstream check (2026-12-10): upstream master f7c9e791 built with the Hexagon backend. On the same 12k-token test,
KLD 0.070085 with and without the end-of-graph sync, bit for bit, so current upstream does not hit the race. Upstream
reworked scheduler split-input copies after 918fe468 (#33256, #33716). Not yet tested: whether plain 918fe468 had
the race, or whether something in this patch series introduced it.

## 2026-12-12 — The "DRAM roof" is the NPU's own port limit: the CPU can stream another ~140 GB/s at the same time
- Question from the user: Mac minis run faster, so something must be improvable.
- llama-bench tg96, stock Q6_K on HTP (`-fa on -lm mmap`): alone 27.5 / 28.2 / 26.5 tok/s; with 8 CPU processes streaming
  1 GB of arrays at the same time: 27.3 tok/s, while the CPU load sustained 140 GB/s (157 GB/s with the NPU idle).
- So the NPU's ~137 GB/s is its port ceiling, not the memory's. X2 Elite Extreme (X2E94100, 48 GB on-package
  LPDDR5X-9523, 192-bit) is rated 228 GB/s; measured combined NPU + CPU ~277 GB/s (the CPU figure is from numpy sum).
  For reference M4 Pro is 273 GB/s, base M4 120.
- Lever: run part of every decode step's weight streaming on the CPU *concurrently* with the NPU (llama.cpp's
  scheduler runs backend splits one after another today, so -ot experts=CPU only adds time). Candidates: row-split
  the big dense matmuls (MUL_MAT is 16 of 28.4 ms) or split the routed experts per layer between NPU and CPU. The risk
  is sync cost per split. First step: measure one concurrent row-split matmul (NPU rows + CPU rows) end to end.
- CORRECTION (same day, timestamped rerun): the first run's 50 s CPU load ended before llama-bench (which spends
  ~3 min loading the 51 GB model) reached decode, so "277 GB/s combined" was wrong (above the 228 GB/s peak). With a
  4-minute load covering the decode: NPU 26.4 tok/s (alone 27.0, -2%), CPU load 153 -> 85 GB/s during decode. Combined
  ~222 GB/s, at the 228 GB/s peak. Headroom: ~85 GB/s on the CPU while the NPU runs flat out, i.e. weight streaming
  could go up to ~1.6x; with the CPU kernel slower than a raw stream and per-split sync, expect ~1.2-1.35x.
- GPU: same memory pool, so it adds no bandwidth the CPU can't already take; its OpenCL backend also repacks weights
  into a second copy (no RAM for that: 51 GB model, 48 GB RAM) and was slower than the CPU on these MoE models.
- Prior art: the Qwen3.6 CPU-split branch, d8d34951 (2026-12-03): NPU<->CPU mailbox + spinning host pool, NEON kernel
  reading the NPU's tiled Q6_K directly (no weight copy), CPU takes k of 8 routed experts: +3-4% at k=2. Experts are
  only 6.8 of 28.4 ms; the dense matmuls (16 ms) were never split.
- Ported the CPU expert split onto the qwen4 tree: branch qwen4-split3 (qwen4 + c187cd04,
  c3802193, d8d34951 + e7819e80), separate build, the production build untouched.
  tg128 plain, Q6_K: NPU only 26.98; old kernel k=2 29.00, k=3 27.50, k=4 26.47; threads 10-17 barely matter.
- q6t-bench (scripts/snapdragon/q6t-bench.cpp): the CPU kernel alone does 83 GB/s on 8 threads (17 on 1), so it was
  not the limit; reordering to k-tiles-outer (each 896 B tile read once) gives 111 GB/s (35 on 1), bit-identical.
  During NPU decode the same kernel on heap memory falls 75 -> 41-49 GB/s (6 threads): contention with the NPU.
- With the new kernel (e7819e80): k=2/10 thr 29.15, **k=3/10 thr 29.41 (+9%)**, k=3/12 28.96, k=4/12 27.62. CPU share
  runs at ~47 GB/s; experts alone cannot give more.
- Not yet: KLD check (CPU side uses int8 activations per 32), MTP (the split only handles 1-row decode; production
  MTP verify is 2 rows, so the trader gets nothing yet), dense row split (MUL_MAT 16 of 28 ms; needs a BF16 tiled
  CPU kernel for the HC weights). Estimated further gain from a dense split at ~47 GB/s CPU share: ~+10-15%.

## 2026-12-12 (evening) — NPU read cap measured; dense row split on the CPU (wt-split3 a9bd0d55)
- **The NPU cannot read faster than ~145 GB/s.** test-backend-ops perf `TBO_BW=1` (0.25-1 GB buffers, burst power,
  bus corner MAX, DDR perf mode, nothing else running): SUM_ROWS f32 1 GB read-only 144.9 GB/s; CPY / ADD with writes
  151-164 GB/s (f32->f16 copy 163.5, f32 ADD 163.2). Reads cap at ~145 via DMA (matmuls) or HVX loads (SUM_ROWS);
  only writes add on top. Weight streaming is ~100% reads, so the rest of the 228 GB/s must come from the CPU.
  (Smaller CPY cases in the default perf list show ~165 GB/s on 9-24 MB buffers: partly system-cache hits.)
- Per decode token (NPU only, profile): 29.3 ms of NPU ops, 1844 ops; MUL_MAT* 25.1 ms (~127 GB/s average over
  3.2 GB), everything else ~4 ms (GDN 1.0). Host (GGML_HEXAGON_HOSTPROF=1): main graph wait 29.6 ms, ~2.1 ms of
  CPU-side work before the 183-node graph (NPU idle), 183-node graph 1.25 ms; ~34 ms per token.
- Dense row split (GGML_HEXAGON_CPU_DENSE=p): for 1-row tiled Q6_K MUL_MATs with >= 8192 rows (attn_qkv_gate, output
  head, ple_key) the NPU stages the activation in the mailbox, signals, computes rows [0, n-c), waits for the CPU and
  DMAs its c rows into dst. NPU-side timing per op at a balanced share: prep 2.4 us, rows ~68 us, wait ~15 us, copy
  1 us. Splitting everything >= 2048 rows (ssm_out, attn_output, shexp down) or the f16-tiled HC matmuls was slower:
  the ~15 us handoff costs more than the CPU rows save on 10-55 us ops.
- Bug found on the way: a late pool worker could claim a task of the next job with the previous job's sizes and read
  past the weights (segfault after ~100 tokens). Claims are now bound to the job generation.
- CPU kernel prefetch distance matters under NPU contention: 4 tiles 28.45, 12 tiles 29.77, 24 tiles 29.33 (same split).
- tg128, Q6_K, plain decode (noise about +-0.3): experts-only best 29.28; **experts=2 threads=12 dense=34-40 pf=8-12:
  29.7-30.3 tok/s**; threads 10 or 14 and experts 1, 3 or 4 are worse. That is ~+12% over NPU-only (27.0) and ~97 GB/s
  of effective weight streaming (3.2 GB/token): the CPU share still only gets ~50 GB/s of the ~85 the bus has left,
  and every split op pays the handoff. The 228 GB/s peak is out of reach on this design; the practical ceiling with
  NPU at 145 + CPU at ~50 and per-op sync looks like ~31-33 tok/s.
- KLD (decode path: llama-perplexity -ub 1, 8 chunks, vs CPU Q6_K logits): split off 0.0406 +- 0.003 (top 95.3%),
  split on (experts=2 threads=12 dense=34 pf=12) 0.0376 +- 0.002 (top 95.7%). No accuracy cost.
- Not done: MTP (2-row verify; neither split handles it, so the trader's MTP config gets nothing yet), the ~2.1 ms of
  host work per token before the small graph, small-op fusion (~3-4 ms of NPU time in ~1300 non-matmul ops).
- Host gap (wt-split3 cac7614a, GGML_SCHED_TIMING=1): the CPU split before the NPU graph is the PLE n-gram GET_ROWS
  waiting on SSD reads (the 21.8 GB table is not resident beside ~29 GB of NPU weights; llama-bench's random tokens
  are the worst case). Row prefetch off: 5.4 ms; async (default): ~1.9 ms; sync: moved into set_inputs, same speed.
  The per-tap PLE conv kernel CONT/CAST also split the graph CPU/NPU four times per token; it is now built once at the
  start of the graph. LLAMA_PLE_LATE=1 puts the gather where layer 1 needs it, so the prefetch overlaps NPU layer 0:
  30.96 vs 30.82 (x2). Token-embedding prefetch (LLAMA_TOK_PREFETCH=1): no gain. CPU backend -t 1 instead of 8:
  ~+0.1 and it frees cores for the split pool.
- Final plain decode config: LLAMA_PLE_LATE=1, -t 1, GGML_HEXAGON_CPU_EXPERTS=2 GGML_HEXAGON_CPU_THREADS=12
  GGML_HEXAGON_CPU_DENSE=34 GGML_HEXAGON_CPU_PF=12: **31.0-31.3 tok/s** (NPU only 27.0, +15%), KLD 0.0361 (top 95.8%)
  vs 0.0406 split off. Effective weight streaming ~100 GB/s of the 228 peak: the NPU's matmuls run at its ~137-145
  read cap, the CPU share gets ~50 GB/s while the NPU streams, and each split op still waits ~20 us for the CPU.
  What is left is below the noise of single A/B runs; the MTP (2-row) path is the next real gain for the trader.
- Correction (c37fc214 runs): GGML_HEXAGON_CPU_DENSE_F16 defaulted to the dense percentage, so the 31.0-31.3 runs
  also split the 78 HC up matmuls (f16 tiles, 8192 rows). With them on the NPU: 31.69/31.75 vs 31.10/31.07; now the
  default. Pinning the pool to the 12 Prime cores (GGML_HEXAGON_CPU_PIN=1): worse and noisier. Dense share sweep:
  25/28/31/34% -> 32.05/32.07/32.06/31.93; at 28% the NPU waits ~5 us per split op.
- **Best plain decode: ~32.1 tok/s** (NPU only 27.0, +19%), ~103 GB/s of effective weight streaming.
  Config: LLAMA_PLE_LATE=1, -t 1, GGML_HEXAGON_CPU_EXPERTS=2 GGML_HEXAGON_CPU_THREADS=12 GGML_HEXAGON_CPU_DENSE=28
  GGML_HEXAGON_CPU_PF=12. KLD measured at dense=34 (same code path): 0.0361.
- Where the CPU share is capped (q6t-bench continuous mode, 12 threads, 1 GB):
  - Idle machine: Q6_K kernel 187-207 GB/s, plain read stream 199-230 GB/s (the earlier 153 GB/s "CPU alone" was low).
    rpcmem buffers (the NPU's own, rpcmem_alloc2 SYSTEM heap) read at 164-203 GB/s: the mapping is not the problem.
  - During NPU decode: kernel 99-112, stream 95-104 GB/s, while the NPU slowed from ~30 to ~36 ms/token. The kernel is
    DRAM-bound, not compute-bound.
  - In the split, both the 126 us attn_qkv_gate shares and the 2.5 ms output-head share run at ~49 GB/s: when the NPU
    and CPU stream at the same instant the memory controller gives the CPU ~50 and the NPU most of its ~135
    (~185-190 GB/s combined). The 100 GB/s above is an average over the NPU's idle phases.
- So the practical ceiling for this design is ~185-190 GB/s while both stream, and only the split ops overlap.
  Current best ~32.1 tok/s = ~103 GB/s of effective weight streaming per token.
- **MTP-1 support (wt-split3 36bd201b):** dense and expert splits now take the 2-row verify (env *_ROWS, default 2).
  llama-server, MTP-1 + 64k draft vocab, 256 tokens, code / prose, alternating rounds:
  | Config | Code | Prose |
  |---|---|---|
  | split off | 42.9, 42.7 | 38.9, 39.0 |
  | dense split, 1-row passes only | 42.7, 42.7 | 41.3, 41.0 |
  | dense split incl. 2-row verify | 43.9, 44.0 | 41.1, 41.2 |
  | dense + expert split, both 2-row | **44.5, 44.7** | **42.4, 42.6** |
  +4% code, +9% prose (part of prose is draft acceptance: the CPU's int8 activations change the text slightly).
  KLD with -ub 2 (2-row path): split off 0.0375, split on 0.0371 (top 95.7 / 95.9%). Text coherent.
  At 44.6 tok/s the trader's config streams the equivalent of ~143 GB/s of per-token weights.
- MTP-2 (3-row verify, splits extended to 3 rows): with splits 41.8/39.4, 41.7/39.4; without 40.7/38.1; MTP-1 with
  splits 44.6/42.6, 44.6/42.4 (code/prose). Second draft accepted too rarely (134/175 vs 123/132): MTP-1 stays.
- Split size threshold re-test with the current build: GGML_HEXAGON_CPU_DENSE_MIN 8192 / 2048 / 4096 / 8192 / 2048
  -> 32.03 / 32.05 / 32.05 / 32.14 / 32.07 (30 vs 109 split matmuls per token). The extra splits' savings now equal
  their handoff cost: plain decode has plateaued at ~32.1 tok/s on this design.
- LLAMA_LOCK_TOK_EMBD=1 (cac... -> HEAD): VirtualLock of the 417 MB memory-mapped token embedding. Plain tg128 (random
  tokens) 32.78/32.72 vs 32.05/31.98 (+2.3%): first CPU split 1.2 -> 0.07 ms. MTP-1 on real text 44.6-44.7/42.6 vs
  44.5/42.4 (+0.3%): real text keeps those rows resident anyway. Kept in the recommended config.
- **Final recommended config (wt-split3):** LLAMA_PLE_LATE=1 LLAMA_LOCK_TOK_EMBD=1, llama -t 1,
  GGML_HEXAGON_CPU_EXPERTS=2 GGML_HEXAGON_CPU_THREADS=12 GGML_HEXAGON_CPU_DENSE=28 GGML_HEXAGON_CPU_PF=12.
  Plain ~32.7 tok/s (NPU only 27.0, +21%); MTP-1 + 64k vocab 44.6 / 42.6 (production-config baseline 42.8 / 39.0).

### 2026-12-13: server config check

- Same arguments as a long-running server (`-c 65536 -b 4096 -ub 4096`, MTP-1, 64k draft vocab, row prefetch off).
  Decode on a 3.3k-token summary: 32.6 / 34.1 NPU only, 35.2-35.5 with the split. Code: 37.6 / 38.5 -> 40.1-40.3.
  Prose: 28.6 / 28.0 -> 33.9-34.3. Output text matches.
- `-t 1` halves prefill (279 -> 125 tok/s, 3.3k tokens): the prompt graph's CPU ops need the threads. `-t 1 -tb 8`
  and `-t 8` are equal on both (decode within 1%, prefill 267-271), so the recommended flags are `-t 1 -tb 8`.


## 2026-12-24 — Chiseled Q6_K for a coding agent: faster small batches and sampled drafts (qwen4-fast)

Goal: a faster server for real agent traffic (tools, thinking, the model's default sampling: temp 1.0, top_k 20, top_p
0.95, min_p 0.05) with the same weights and no accuracy loss. NPU only. Over a day of agent traffic, replies took 81% of the
time and prompts 19%.

What a step costs with MTP: one pass of the MTP layer per drafted token, then one check of the whole model with 1 + drafts
rows. One more row costs ~6 ms in the check, nearly all of it the 8 extra experts per layer, plus ~2.3 ms for its draft pass.

**Drafting**

- *Sampled drafts.* The server drafted greedily and compared with what the target sampled, so at temp 1.0 many good drafts
  were thrown away. `--spec-draft-sampling probabilistic` samples the draft too and rejection sampling keeps the target's
  distribution exactly. The drafter now also uses the target's top_p and min_p.
- *Length by confidence* (`LLAMA_MTP_GATE=p`): the first token is always drafted, later ones only while the draft's own
  cumulative probability times the next top probability stays at or above p. A draft may be dropped because of the top
  probability only, never because of the token that was sampled: that would shift the output distribution.
- *No row twice.* The first row of a draft (last token + the target's hidden state) is also the first catch-up row of the next
  draft. It now stays in the draft KV: 1-4 rows instead of 2-5 in the first draft pass, 2.6-3.2 ms instead of 3.2-6.2 ms.
- *Graphs per batch size* (`LLAMA_GRAPH_SHAPES`, default 4): checks alternate between 2, 3 and 4 rows, and every change rebuilt
  the graph (~2.8-3.5 ms). Each small size now keeps its own graph and scheduler; 86-95% are reused.
- A replay of the recorded probabilities picks the setting: 1 draft 44.1, up to 2 (gate 0.45) 47.4, up to 3 (gate 0.40) 49.2
  tok/s at 29k context.

**NPU kernels for 1-4 rows**

- *Q6_K matmul*: new kernel for 1-4 activation rows, one weight stream across merged weights, activation quantization split over
  the threads, few output tiles split by columns. 2048x12288 with 2/3 rows: 162/223 -> 147/148 us, i.e. at memory speed.
- *GATED_DELTA_NET* replay (the recurrent rollback of rejected drafts): one kernel for up to 4 rows; 2 rows with 1 replayed
  91.8 -> 41.9 us.
- *QSA selection*: score, top-k and cell list per layer (2 rows, 29k): 136/35.6/77.5 -> 42.5/9.7/7.7 us.
- *Attention over the selected cells*: a trace showed one thread spending half to two thirds of the op on scalar work: stepping
  back through the list's padding (32 us), then building a DMA descriptor per run of cells (~75 ns each). Now a binary search
  finds the end, the workers gather the first two KV blocks on their own DMA queues, and both KV heads are read in one pass for up
  to 4 query rows. 2/3/4 rows at 28.9k cells: 148/333/394 -> 92/126/168 us. A 4-row check at 29k did not even take this path
  before: it read the whole cache, 1006 us. The path now pays from ~4k context (was 9k-34k).
- *Polling*: the NPU slept 100 us between looks at its queue; now 10 us for the first 2 ms.

**Prompt reading** (1024 tokens per batch)

- *Short convolution* (the token-mixing step of the 30 recurrent layers): the input arrives transposed and used to be repacked for
  every batch. The kernel now walks the transposed input directly and fetches the few history rows by DMA. 8192 channels, 1024
  tokens: 4194 -> 573 us.
- *Q6_K weights for the int8 HMX path* are unpacked again for every expert. The loop took 79 instruction packets per tile of 1024
  weights, most of them waiting on dependency chains. Written so that the next tile's multipliers are computed next to the current
  tile, and with -32 folded into a bit flip, it takes 35. Output is bit-identical (420 simulator cases, old loop against new).

**Compiler traps** (hexagon-clang 21, HVX v79+ with extended qfloat)

- A store, permute or plain copy of a qf32/qf16 register drops its extra exponent bits; zeros and tiny products can turn into
  garbage. Link-time optimization puts such copies into the code: the previous build had 290 of them in 86 functions. On ordinary
  random test data it passed everything, but with zeros and tiny values (1e-38 to 1e-5) mixed in it failed 28 of 106 GATED_DELTA_NET,
  3 of 75 SSM_CONV and 11 of 82 norm cases, some with inf. Built without LTO for v79+, and with products converted to sf before a
  permute, all of them pass.
- Without LTO, a qf32 value that is live across a branch, loop edge or stack spill is sometimes converted on one path only and
  then read in the wrong format. Rule: no qf32/qf16 value live across a branch or loop exit, and every build's disassembly is
  scanned for both patterns.
- Scalar loads from VTCM cost ~54 cycles each (a vector load every 4 cycles, a scalar load from L1 ~1).

**Results** (Chiseled Q6_K, 128k context, tools, thinking, default sampling)

| Context | Replies, previous build (1 greedy draft) | Replies, this build (up to 3 sampled drafts) | Prompt, per 1024 tokens at that depth |
|---|---:|---:|---:|
| 3.5k | 37.3 tok/s (45.5 ms/step, 1.70 tok/step) | 50.5 tok/s (48.4 ms/step, 2.45 tok/step) | 1.38 -> 1.12 s |
| 29k | 33.4 tok/s (51.0 ms/step, 1.71 tok/step) | 47.9 tok/s (48.1 ms/step, 2.30 tok/step) | 1.85 -> 1.58 s |
| 48k | 28.2 tok/s (55.4 ms/step, 1.56 tok/step) | 51.5 tok/s (51.8 ms/step, 2.67 tok/step) | 2.22 -> 1.96 s (at 34k) |

One round per cell, two tasks of up to 220 tokens each; an earlier round of four tasks at 29k gave 33.5 -> 50.0. Tokens per step depend on the
text that gets sampled, and at 48k the texts favoured the new build: with the same acceptance as at 29k it would be about 31 -> 45 tok/s.
Prompt times are per batch on purpose: the first batches after a server start are slow (19 s for the first 4096 tokens in one run, 5.7 s when
warm), which would have made the gain look like a third instead of ~15%. A whole 29k prompt, warm: ~46 -> 39 s.
Plain requests without tools: 48 tok/s with sampling on the CPU, 40 with `--backend-sampling`, because a token sampled on the NPU
comes without the probabilities that rejection sampling needs (46% instead of 69% of the drafts kept). The flag is off now.

Checks: greedy text written with drafts, then each of 654 positions again one token at a time without drafts: the same choice at 98.2%,
the other 12 are close calls (best two or three tokens within a factor of 1.4). Two batch sizes of the previous build agree at 96.9% of
the positions of given text. All op suites pass on the final build (MUL_MAT 2164, MUL_MAT_ID 1073, SSM_CONV rows 90, expert fusions 40).

**Accuracy** (three texts of 4096 tokens: code, prose, tool calls; mean KLD over the last 2048 tokens of each, against exact math)

| | 2 rows (decode) | 4 rows (decode) | 1024 rows (prompt) |
|---|---:|---:|---:|
| previous build | 0.0195 | 0.0200 | 0.0344 |
| this build | 0.0211 | 0.0207 | 0.0354 |
| llama.cpp CPU path | 0.0328 | | |

- *Which reference.* llama.cpp's CPU path rounds activations to 8 bits with one scale per 256 values, the NPU's decode kernels use one per
  32. Judged by the CPU path this build looked 12% worse than the previous one (0.0334 against 0.0297). The table uses an exact reference
  instead: same Q6_K weights, 32-bit activations (a vec_dot that dequantizes the row). The CPU path is the furthest from it.
- *Is the gap real?* This build scores 0.001 higher in all three pairs, 0.0011 +- 0.0005 together, all of it in a few tokens; the median token
  is the same. Every op was then compared on equal inputs against exact math: 56 Q6_K matmul and expert cases have the same error to four
  digits, also on heavy-tailed data with outlier channels, and so do the other ops (attention: median NMSE 3.9e-6 against 4.0e-6 on the
  heavy-tailed data, the matmuls 1e-4 to 3e-3). So both builds round alike,
  and the gap is what the model makes of different last digits: two runs of one build (2 and 4 rows) are 0.015-0.018 apart, the two
  builds 0.019.
- *Prompt batches are rounded more coarsely than decode*, in both builds: the int8 HMX path has one activation scale per 2048 values.
  Finer groups would help accuracy; not tried.

Next for prompts: a trace of the expert matrices (32 rows per expert) shows the stages running one after the other: unpacking weights 39% of the
time, HMX 12%, quantizing activations 9%, output 6%, the rest waiting for DMA and for threads to start and stop. The weights alone would
need less than half of the time at memory speed, so overlapping the stages could take up to ~15% off prompt reading.

**Starts after idle** (not a kernel matter, but the largest delay in daily use). Qualcomm's `libcdsprpc` evicts a process's NPU memory when
Windows reports the process idle, after 8 to 150 seconds, sooner with little free RAM. The next request then pages 34 GB back in and
starts 30-60 s late. A one-token request every 2 s (~35 ms each) keeps the model resident, but it needs a slot of its own. With `-np 2` a side request (chat
title, memory) took that slot: the pings stopped, or the side request pushed the main chat out (once 52k tokens read again, 89 s).
`-np 3 -kvu` costs 66 MiB more and fixes both. Checked: a main chat, two side requests, 75 s idle, and the next message starts after 0.5 s.

Not done: start-up cost of the ~280 small matmuls per step (~1.3 ms), merging tiny ops (~1.2 ms), 4 drafts (needs 5-row kernels,
~1%), drafting by copying earlier text (helps only when code is quoted at length), reading the next batch's per-layer embeddings from
the SSD while the NPU computes (~5% of prompt time).

**Short prompts** on this build, greedy, the two prompts of `mtp-bench.ps1`, two rounds: 57.8-60.2 tok/s on code and 55.2-57.8 on prose
(256 tokens, thinking off), 52.4-54.9 and 43.9-46.2 with thinking `high` (512 tokens).

**Patches.** `patches/qwen4` now holds the whole Qwen4 series: 38 patches on top of `patches/npu` 0001-0045. Together they give the
source of this build, apart from one comment and two measuring scripts. This section's work is 0032-0038. Until today the repo only had the
NPU + CPU split part of it, as `patches/npu` 0046-0057. Those build on Qwen4 patches that were missing, so `git am` on the whole
folder stopped at 0050.

## 2026-12-24 — Fixes from upstream

Checked the 865 upstream commits since our base (918fe468) up to 237d0448, plus the open Qwen4 and Hexagon pull requests. Taken, because
they fix something we run into or could run into (`patches/qwen4` 0039-0055 and 0057, by their authors unless noted):

| Upstream | What it fixes for us |
|---|---|
| [#33772](https://github.com/ggml-org/llama.cpp/pull/33772) | A tool call with an empty text value (a "replace with nothing" edit) swallowed the next parameter |
| [#33701](https://github.com/ggml-org/llama.cpp/pull/33701), [#33927](https://github.com/ggml-org/llama.cpp/pull/33927), [#34927](https://github.com/ggml-org/llama.cpp/pull/34927), [#29497](https://github.com/ggml-org/llama.cpp/pull/29497) | A named `tool_choice` is applied; tool schemas keep `properties` next to `oneOf`/`anyOf`; string tool arguments; crash on `minItems` > `maxItems` |
| [#33777](https://github.com/ggml-org/llama.cpp/pull/33777), [#30523](https://github.com/ggml-org/llama.cpp/pull/30523), [#34637](https://github.com/ggml-org/llama.cpp/pull/34637) | A failed decode no longer leaves a stale prompt in the slot; an oversized batch is an error instead of an abort; an NPU queue error is retried instead of ending the thread |
| [#34101](https://github.com/ggml-org/llama.cpp/pull/34101), [#34964](https://github.com/ggml-org/llama.cpp/pull/34964), [#33373](https://github.com/ggml-org/llama.cpp/pull/33373) | Old context checkpoints are thinned out; smaller reserve for the pooled keys with `-kvu`; no second check of tokens replayed from a checkpoint at temperature 0 |
| [#33716](https://github.com/ggml-org/llama.cpp/pull/33716), [#25584](https://github.com/ggml-org/llama.cpp/pull/25584) | Scheduler: in-place ops only where the tensor can be written; views are set up after a buffer split |
| [#33695](https://github.com/ggml-org/llama.cpp/pull/33695), [#34486](https://github.com/ggml-org/llama.cpp/pull/34486), [#35371](https://github.com/ggml-org/llama.cpp/pull/35371), [#35591](https://github.com/ggml-org/llama.cpp/pull/35591) (open, ported) | DFlash2, see below |

Checks: same speed as the build before (51.0 against 51.4 tok/s at 29k) and the same replies: with equal seeds all ten 29k requests have
the same length and the same number of drafts offered and kept. The NPU tests of the ops involved (CPY, CONCAT, GET_ROWS, TOP_K, the new INT_CAST_PACK),
`test-chat`, `test-server-component`, the grammar, sampling, KV cache and allocator tests pass.
With a fixed seed, 1589 op results (MUL_MAT_ID, MUL_MAT Q6_K, SOFT_MAX, RMS_NORM, SSM_CONV, GATED_DELTA_NET) are bit-identical between the two builds. Greedy text
written with drafts and then checked one token at a time without them: the same choice at 97.8% of 597 positions (98.2% of 654 before, other texts).

Thinning the checkpoints looked risky at first: a chat that has to go back to its last user message could find that checkpoint gone and read up
to 8192 tokens again. 168 real agent requests from a server log say otherwise. 147 continue at the end of the last prompt or reply. 18 start a new chat
and go back to the system prompt or the very start, and the oldest checkpoint is always kept. 2 are short prompts read from zero, and 1 goes back into
the middle of its chat. Replaying that log with both rules gives 1.5 GB of checkpoints on average before and 1.1 GB after (70 MiB each).

Not taken:
- [#35504](https://github.com/ggml-org/llama.cpp/pull/35504) (rollback slots in the wrong order on Hexagon): a test that replays the same steps gives exact slots here for every depth
  from 2 to 17, with and without lowering.
- [#34016](https://github.com/ggml-org/llama.cpp/pull/34016), [#34902](https://github.com/ggml-org/llama.cpp/pull/34902): our kernels already avoid the first problem and don't have the second spot.
- [#33562](https://github.com/ggml-org/llama.cpp/pull/33562) (pause and recompute a request when the shared KV cache is full): a large change to the slot code. Our server clears idle
  slots first, so it only matters when two long requests run at the same moment.
- The template engine fixes: the Qwen4 template sorts numbers and prints values as JSON, so none of them changes our prompts.
- The Hexagon kernel rewrites of December: they replace the same kernels as patches 0032-0034. Speed work, not fixes.

## 2026-12-24 — DFlash2, second try: works now, still behind MTP in tool chats

The test of 2026-12-09 was unfair. Two bugs, neither of them in the drafter:

- *Wrong input.* DFlash2 reads the target's hidden states of five layers. Qwen4 carries four streams per layer, and our build handed over
  their mean; the drafter was trained on the mixed input of the attention block ([#33695](https://github.com/ggml-org/llama.cpp/pull/33695)). GGUFs converted before that need the
  key `dflash.target_feature_tap = attn_input`.
- *Rounded token ids.* The NPU backend's lowering pass keeps internal F32 results as F16, also integers cast to F32. F16 holds every integer only up to
  2048, so above that the drafter continued from other words than the ones it had drafted ([#35591](https://github.com/ggml-org/llama.cpp/pull/35591), patch 0051).

With both fixed it keeps about as many drafts on the Chiseled model as others measure on the original one: 3.4 tokens per step on a code prompt with 3
drafts (3.44 on another code prompt in [mxxm-t's table](https://huggingface.co/mxxm-t/Qwen4-35B-A3B-DFlash2-GGUF)). So the abliterated model was not
the reason.

| tok/s | MTP, up to 3 drafts | DFlash2, up to 3 drafts |
|---|---:|---:|
| Tool chats at 29k context, default sampling | 51.4 (2.56 tok/step) | 44.2 (2.29 tok/step) |
| Tool chats at 3.5k context, default sampling | 50.2-52.3 (2.55-2.58) | 42.0 (2.14) |
| Short code prompt, temperature 0, thinking off | 64.0-67.2 | 63.5-65.9 |
| Short prose prompt, temperature 0, thinking off | 52.1-54.9 | 49.4-52.3 |
| Short code prompt, temperature 0, thinking `high` | 54.0-56.7 | 54.9-56.5 |
| Short prose prompt, temperature 0, thinking `high` | 47.4-50.1 | 43.8-45.6 |

Tool chats: 8 requests and 1470-1900 tokens per cell. Short prompts: two rounds each, not the texts of `mtp-bench.ps1`, so don't compare them with the
58-60 / 55-58 above. DFlash2 is level on code at temperature 0 and behind everywhere else. Tool chats sample, and there MTP keeps 76% of its drafts
and DFlash2 57%. MTP stays the default.

- *Longer drafts don't pay.* A run with a random draft length per step gives the chance that a draft is kept when all before it were: 73, 64, 57, 52, 53% for
  drafts 1-5 at 29k (63, 66, 60, 50, 56% at 3.5k). Only 13% of the fourth drafts survive. And the target check costs 37 / 42 / 48 ms for
  2 / 3 / 4 rows but 97-108 ms for 5-8 rows, because the decode kernels stop at 4 rows.
- *The drafter itself* took 14.9 ms per step in two passes, most of it for the full 248k-row output head. With the 64k-row head the MTP drafts use it takes
  6.1 ms (patch 0056). MTP: 3.6 / 6.0 / 6.8 ms for 1 / 2 / 3 drafts.
- Settings used: `--spec-type draft-dflash2 -md <drafter.gguf> -ngld 99 --spec-draft-n-max 3 --spec-draft-sampling probabilistic` with
  `LLAMA_DFLASH_GATE=0.2` (stop when the drafts' joint probability falls below that, patch 0052) and `LLAMA_MTP_DRAFT_VOCAB`.

Not tested: [incoai's drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), the same one trained further on long contexts.

## 2026-12-25 — Fewer, bigger NPU steps: 51 -> 62 tok/s at 29k, same results bit for bit

Draft verification runs 2 to 4 rows at a time. Reading the weights for 2 rows takes 24.5 ms at the ~150 GB/s the NPU can read; the whole pass
took 36.9 ms. The rest went into the ~2000 ops of a pass, most of them small: each one costs a round trip of ~1 µs between the threads, sets up its own buffers and
leaves the memory port idle until its first read arrives. Patches 0058-0069 take most of those gaps out, 718 ops are left. The merged ops give the same results as the separate ones.

| Tool chats, default sampling, up to 3 drafts | before (0001-0057) | now (0001-0069) |
|---|---:|---:|
| 29k context, 8 texts | 51.0 | 62.5 |
| 48k context | 47.2 | 57.9 |
| 3.5k context, 8 texts | 50.2 | 62.8 |

What gave how much, per verification of 2 / 4 rows:

- *Merged ops.* One op does the work of a whole block, with the next weights always on their way: `HC_MIX` (6 ops of a hyper-connection block, 80 per
  pass, 1.4 / 2.0 ms), `MOE_BLOCK` (a layer's experts and the shared one, 2.0 / 2.8 ms), `LA_BLOCK` (the 22 ops of a linear attention layer behind its
  input projections, 1.4 ms).
- *Less waiting for the host*, ~5% of a step: the NPU's data cache is no longer emptied around every batch, the first 128 ops of a graph go out while
  the rest is still being queued, op descriptors are fetched four at a time, and small batches no longer wake eight CPU threads.
- *Recurrent step*: small inputs of four heads read together, 0.4 / 0.7 ms.
- *Fewer graph rebuilds*: 8% of the verifications built and planned their graph again as the context grew. With the cell count rounded up to 1024 none did.
- *The drive falls asleep.* The n-gram table (20.8 GB) stays on the NVMe drive. After ~30 ms without work the next read takes ~1.7 ms, which hit every
  step with new text and stayed hidden in benchmarks that repeat a text. A small read when drafting starts wakes it up; with
  `LLAMA_PREFETCH_SYNC=all` new text now costs ~0.6 ms per step instead of 1.6.

A pass of 2 / 3 / 4 rows takes 28.3 / 32.5 / 37.7 ms now, before 36.9 / 42.1 / 48.1. The same two prompts as in the table of 2026-12-24 at temperature 0: code 76-83 tok/s
(64-67 before) and prose 66-69 (52-55) with thinking off, 61-67 (54-57) and 54-60 (47-50) with thinking `high`, over two servers. Prompts are read as fast as before.
Correction: the note under that table says these are not the texts of `mtp-bench.ps1`. They are, only the server settings differ.

Checks: 176 decode steps of 1 to 4 tokens with one, two and three chats give the same logits, bit for bit, as the build before. About 2000 results of single ops are identical too, and
the benchmarks above write the same number of tokens and keep the same drafts. One setting does change the rounding: with context sizes rounded up to 1024 cells, chats below ~4k tokens (dense
attention) differ from the old padding by a mean KLD of 0.011; runs of one build with other batch sizes differ by 0.015-0.018. The checks and the 3.5k row above used
`LLAMA_KV_PAD_SMALL=256`, the old padding. The new one is ~2% faster on the same text.

Lessons:

- A merged op has to round like the separate ones, including which rows they take four at a time. `LA_BLOCK` passed its 25 tests and the first 41
  steps in the real model, then differed: with 3 tokens the separate norm starts a new group of rows at every token, and one row at a time rounds
  differently from four at a time about once in 30 random inputs. 1500 random cases found it in two minutes; one case per shape never did.
- Check in the real model that a merge happens at all. The graph has empty copies there that count as readers, and the op list showed the separate ops.
- Reading the weights of big ops ahead of time (while small ops run) gave nothing: the small ops slowed down by as much as the big ones gained.
- Reads whose addresses in memory and VTCM differ by 128 modulo 256 are slower and hold each other up: move the buffer by 128 bytes.

Part of the list of merges came from a review by GPT-6.3 (Astra), which read the profile and the kernels.
