# Qwen4-35B-A3B on the Hexagon NPU

**~44.6 tok/s on code and ~42.6 on prose at full Q6_K accuracy**, using the model's MTP head as a 1-token drafter with
a 64k-token draft vocabulary, and the host CPU reading part of the weights while the NPU runs
([NPU + CPU split](#npu--cpu-split-patches-0046-0057), patches 0046-0057). NPU only: ~40 / ~36.

Model: [OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)
`Q6_K.gguf` (47.5 GB, of which 21.8 GB is the Q8_0 per-layer embedding table that is read a few rows at a time),
with the repo's `mtp` sidecar requantized to Q4_0. Full notes: [journal/qwen4-snapdragon.md](journal/qwen4-snapdragon.md).

## Numbers

Greedy decode, 256 tokens, one code prompt and one prose prompt, NPU, `-fa on -lm mmap`. Runs alternate between
settings, and each row is two rounds.

| Setup | Code | Prose | KLD vs CPU Q6_K |
|---|---|---|---|
| Q6_K, no MTP | 28.2-29.5 | 28.5-29.6 | 0.051 |
| Q6_K, MTP-1, full draft head | 37.7-38.1 | 34.2-34.4 | 0.051 |
| Q6_K, MTP-1, 64k draft vocab, NPU only | 38.3-39.5 | 34.9-36.3 | 0.041 prompt / 0.053 decode |
| **Same + NPU + CPU split (this config)** | **44.5-44.7** | **42.4-42.6** | **unchanged** (see below) |

- **Acceptance:** about 93% of drafts accepted on code, about 80% on prose.
- **Output:** the target verifies every draft with its full head, so the text is the target's own greedy output.
  The 64k draft head gave byte-identical text to the full one.
- **KLD:** NPU logits against the same file on the CPU. Most of the 0.051 comes from the NPU's int8 activation
  quantization in the W8A8 matmuls, not from the weights.

## Run it

```powershell
$env:LLAMA_MTP_DRAFT_VOCAB = "scripts\npu\qwen4-draft-vocab-64k.txt"
llama-server -m Q6_K.gguf --mmproj mmproj-BF16.gguf -ngl 99 -t 8 -fa on -lm mmap -c 8192 -np 1 `
  --spec-type draft-mtp -md mtp-Q4_0.gguf --spec-draft-n-max 1 --spec-draft-p-min 0.0 --backend-sampling
```

- `--spec-draft-n-max 1`: one draft token per step. 2-4 were slower on this model.
- `LLAMA_MTP_DRAFT_VOCAB`: the draft head scores only the 64k listed tokens (built by
  [scripts/npu/draft-vocab.ps1](scripts/npu/draft-vocab.ps1)), +4-6%. A 32k list was as fast but lost prose acceptance.
- Needs llama.cpp with qwen4exp support and our Hexagon patches, including
  [patch 0045](#long-prompts-input-race-fixed-in-patch-0045). Without 0045, prompts longer than one ubatch lose
  content.

## Thinking on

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

## Vision

The model takes images through the repo's `mmproj` file (`mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`, 903 MB,
projector `qwen3vl_merger`). The vision encoder runs on the NPU. A 640x400 test image (240 image tokens) was described
correctly: shapes, colors and the text in it.

| | Time |
|---|---|
| Image encode (NPU) | 1.25 s |
| Whole request (275-token prompt incl. image + answer) | 7.7-8.1 s |
| Encoder on the CPU (`--no-mmproj-offload`) | about 2x slower |

- Don't start the server with `--no-warmup` when using images: the first image then pays a one-time ~50 s setup.
- Text generation after the image runs at the usual speed.
- An F16 copy of the projector was no faster than the BF16 original.

## Where the remaining KLD comes from

KLD of the NPU against the same file on the CPU (the CPU against its own baseline gives 0.000):

| Path | KLD |
|---|---|
| Prompt processing, all int8 activations (old default) | 0.051 |
| **Prompt processing, dense matmuls FP16 (new default)** | **0.041** |
| Prompt processing, `GGML_HEXAGON_MM_SELECT=2` (FP16 activations) | **0.031** |
| Decode (HVX, one token at a time) | 0.053 |
| Decode, router on the CPU (31% slower decode) | 0.034 |

- **Prompt processing:** int8 activations are ~40% of the error, mostly in the dense attention, `ssm_out` and
  shared-expert matmuls. Those now run on FP16 HMX by default (KLD 0.051 -> 0.041, same speed). The rest sits in
  the routed experts: `GGML_HEXAGON_MM_SELECT=2` moves everything to FP16 (0.031) at 37% less prefill speed.
- **Decode:** int8 activations are not the cause (a ~15-bit activation kernel changed nothing). About 0.02 comes
  from the MoE router choosing 8 of 256 experts: near-ties flip whenever the sum is computed in a different order,
  even with an exact F32 kernel. A CPU router is bit-identical to the CPU reference, which is why it scores better;
  that is a match to one arithmetic order, not extra precision.
- Moving other op groups (norms, HC mixers, attention, GDN, routing softmax/top-k, elementwise) to the CPU does not
  lower it: the rest is spread across the NPU's F16 arithmetic.

## Long prompts: input race, fixed in patch 0045

Before patch 0045, prompts that span more than one ubatch lost content. With 20 tools in a 3k-token prompt at `-ub 512`, the model could
not list them all. The cause was a race, not precision:
- llama.cpp writes some graph inputs (KV-cache slot indices, attention masks, the indexer and pool inputs) straight into the
  NPU's host-visible buffer for the next ubatch.
- Those writes bypass the backend's `set_tensor` sync, while the NPU may still be running the previous ubatch's queued
  op batches.
- The last layers then read the next ubatch's indices and store K/V into the wrong cache slots.
- Patch 0045 waits for the queue at the end of each graph. `GGML_HEXAGON_GRAPH_SYNC=0` turns it off.

12k tokens of text in 4096-token chunks, `-b 2048 -ub 2048`, KLD against the same file run fully on the CPU:

| Setup | KLD | Prompt pp2048 (@ 8k) | Decode (@ 8k) |
|---|---|---|---|
| NPU, before 0045 | 0.234 | 831 (753) | 26.5 (25.2) |
| NPU, attention on the CPU (old workaround) | 0.049 | 640 (255) | 25.9 (20.0) |
| **NPU, patch 0045** | **0.048** | **842 (759)** | **26.7 (25.2)** |

- The KLD numbers above this section come from 512-token chunks (one ubatch, logits read in between), which never
  hit the race, so they still hold.
- **What looked like fixes:**
  - `-ub 4096`: a short prompt then fits in one ubatch.
  - Attention on the CPU: the CPU splits drain the NPU queue ten times per graph.
- The flash-attention kernel itself is accurate: replaying real attention inputs gives NMSE ~6e-7 against the CPU.
- Current upstream master (f7c9e791) is not affected. There, the sync changes nothing (KLD 0.070 with and without).
  Upstream has since changed how the scheduler copies split inputs.
- Diagnosis tip: `GGML_HEXAGON_BREAK_AFTER='.*'` ends the op batch after every op. If that fixes an accuracy
  problem, look for a batching or ordering bug rather than a kernel bug.

## NPU + CPU split (patches 0046-0057)

The NPU can't read DRAM much faster than ~145 GB/s, and the SoC's limit is ~228 GB/s
(LPDDR5X-9523, 192-bit). The split adds the host CPU's spare bandwidth during decode: the NPU runs as before, and 12 CPU
cores compute part of each big matmul from the NPU's own tiled weights, through a shared mailbox. No weight copy, no
extra RAM.

```powershell
$env:LLAMA_PLE_LATE = "1"; $env:LLAMA_LOCK_TOK_EMBD = "1"
$env:GGML_HEXAGON_CPU_EXPERTS = "2"; $env:GGML_HEXAGON_CPU_THREADS = "12"
$env:GGML_HEXAGON_CPU_DENSE = "28"; $env:GGML_HEXAGON_CPU_PF = "12"
llama-server ... -t 1 -tb 8    # same arguments as above
```

| Variable | What it does |
|---|---|
| `GGML_HEXAGON_CPU_EXPERTS=2` | CPU computes 2 of the 8 routed experts per token (per verify row) |
| `GGML_HEXAGON_CPU_DENSE=28` | CPU computes the last 28% of the output rows of Q6_K matmuls with at least 8192 rows (`attn_qkv_gate`, output head, ...) |
| `GGML_HEXAGON_CPU_THREADS=12` | spinning CPU pool, one thread per Prime core |
| `GGML_HEXAGON_CPU_PF=12` | NEON kernel prefetch distance in tiles (default 4) |
| `LLAMA_PLE_LATE=1` | gathers the per-layer n-gram embedding rows late, so the gather overlaps NPU work |
| `LLAMA_LOCK_TOK_EMBD=1` | locks the 417 MB token embedding in RAM; it was being paged out between tokens |
| `-t 1 -tb 8` | decode's remaining CPU graph ops are tiny, so 1 thread; prefill keeps 8. Plain `-t 1` halves long-prompt prefill (279 -> 125 tok/s on 3.3k tokens) |

Both splits cover 1-3 activation rows, so MTP-1's 2-row verify pass is split too.

Results: greedy, 256 tokens, alternating A/B runs.
- **Plain decode:** 27.0 -> 32.7 tok/s (+21%).
- **MTP-1:** 42.8 / 39.0 -> 44.6 / 42.6 tok/s on code / prose.
- **MTP-2:** 41.8 / 39.4. Slower than MTP-1 even with the split.
- **Server config with 64k context and `-b 4096 -ub 4096`**, two rounds:

| Prompt | NPU only | With split |
|---|---|---|
| 3.3k-token summary: decode | 32.6-34.1 | 35.2-35.5 |
| 3.3k-token summary: prefill | 275-279 | 267-271 |
| Code: decode | 37.6-38.5 | 39.9-40.3 |
| Prose: decode | 28.0-28.6 | 33.9-34.3 |

| KLD vs CPU Q6_K, 8 chunks | NPU only | With split |
|---|---|---|
| `-ub 1` (decode path) | 0.0406 | 0.0361 |
| `-ub 2` (MTP verify path) | 0.0375 | 0.0371 |

The CPU computes in fp32 from int8-quantized activations, which is slightly more accurate than the NPU's path.

### How far the bandwidth goes

Clean probes, nothing else running:

| Reader | GB/s |
|---|---|
| NPU, read-only (SUM_ROWS over 1 GB) | 145 |
| NPU, read + write (CPY / ADD) | 151-164 |
| CPU alone, Q6_K kernel, 12 threads | 187-207 |
| CPU alone, plain read stream | 199-230 |
| NPU + CPU at the same instant | ~185-190 |

When both read at once, the memory controller gives the CPU only ~50 GB/s. That rate holds for both small (126 us)
and large (2.5 ms) CPU shares, so the CPU's share can't grow past ~28% of the dense rows before the NPU waits on it.
Averaged over a whole token, which includes non-matmul ops and host gaps, decode reads ~105 GB/s with the split and
~86 GB/s without.

### Split settings that didn't help

| Tried | Result |
|---|---|
| Splitting the BF16 HC matmuls too (`GGML_HEXAGON_CPU_DENSE_F16`) | 31.1 vs 31.7 tok/s |
| Pinning the pool to Prime cores (`GGML_HEXAGON_CPU_PIN=1`) | 30.0-30.9 vs 31.1 |
| Dense share 25 / 31 / 34 / 40% | flat from 25 to 34% (32.05-32.07 tok/s), worse above |
| Smaller dense threshold (2048 / 4096 rows) | same as 8192 |
| 3 or 4 CPU experts | slower; the CPU runs out of bandwidth |
| Synchronous token-row prefetch (`LLAMA_TOK_PREFETCH=1`) | no gain; the lock fixes the same misses |

## Why the NPU alone stops near 40 tok/s

Decode reads about **3.2 GB of weights per token**, and the NPU already reads at **120-140 GB/s**, close to its
~145 GB/s read limit (the SoC allows ~228 GB/s; see the split above). Single-token profile: 28.4 ms of NPU ops in a ~34 ms token, no gaps between ops.

| Per token | GB | Op bandwidth |
|---|---|---|
| 8 routed experts | 0.83 | 122 GB/s |
| HC projections (4 per layer, BF16) | 0.68 | 135 GB/s |
| `attn_qkv_gate` | 0.62 | 137 GB/s |
| Output head | 0.42 | 142 GB/s |
| `ssm_out` | 0.21 | 125 GB/s |
| Everything else | ~0.4 | |

**Versus Qwen3.6 (~48-55 tok/s at the same Q6_K class):** same shape (40 layers, 2048 hidden, 8 of 256 experts), but
Qwen4 adds the hyper-connection (HC) weights, ~0.68 GB more per token: about 3.2 GB against 2.5 GB. That ratio
predicts ~38 tok/s, which matches what we measure.

An MTP step costs ~45 ms of NPU time against ~31 ms for a plain token. The 2-row dense matmuls cost only +10%
(Q6_K: 148 us at 1 row, 163 at 2), so most of the extra is the second token's own experts.

## What didn't help (at Q6 accuracy)

| Tried | Result |
|---|---|
| HC weights Q8_0, Hadamard-32 rotation (one `MUL_MAT_HADAMARD` op) | KLD 0.058, +1-4% |
| HC weights Q6_K, no rotation | KLD 0.075, +5-9% |
| HC weights Q6_K + Hadamard-32 rotation | KLD 0.069, +5-15%. Fastest, but loses accuracy |
| `attn_qkv_gate` + output head Q5_K | KLD 0.068 |
| Fused split-layout Q8_0 HC kernel | slower than the tiled W8A8 path |
| HMX for 2-row matmuls (`GGML_HEXAGON_HMX_DENSE_MIN=2`) | about half the speed |
| Upstream PLE conv simplification (7dca4a8d) | 5-10% slower on the NPU |
| Unsloth UD-Q6_K (base Qwen4, built-in MTP) | 35.7 / 35.1 with MTP; KLD 0.081 vs its own CPU run |
| Router on the CPU (`GGML_HEXAGON_NAMEFILTER=MUL_MAT:ffn_moe_logits.*`) | decode KLD 0.034, but 26.7 / 24.9 tok/s (-31%); prompt KLD 0.045 |

Requantizing with `llama-quantize ... Q6_K` silently converts the BF16 HC, `ssm_beta_alpha` and `ple_conv1d`
tensors. Pin them with `--tensor-type` or the control alone loses ~0.027 KLD.

## Chosen default

Fastest config with dense prefill matmuls on FP16 HMX: ~39 / 36 tok/s, prompt KLD 0.041, decode KLD 0.053. Every
remaining accuracy gain costs speed:
- `GGML_HEXAGON_MM_SELECT=2`: prompt KLD 0.031, 37% slower prompt processing.
- Router on the CPU: decode KLD 0.034, 31% slower decode.

Known debug-only issue: forcing every `SIGMOID` op to the CPU (`GGML_HEXAGON_OPFILTER=SIGMOID`) breaks the model
(KLD 3.7), while each sigmoid group alone is fine. The NPU config never takes this path.
