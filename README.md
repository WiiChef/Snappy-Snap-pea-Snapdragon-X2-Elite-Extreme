# Snappy Snap-pea - Snapdragon X2 Elite Extreme

**Qwen4-35B-A3B at full Q6_K accuracy: 76-83 tok/s on code and 66-69 on prose, on a laptop NPU.**

Measured on a **Snapdragon X2 Elite Extreme** laptop with 48 GB of RAM. The model runs on the **Hexagon v81 NPU** alone, with our patch
series on upstream llama.cpp. Its own **MTP head** drafts up to three tokens per step and the full model checks them.

Agent chats with tools, thinking and normal sampling, 128k context, the same eight texts before and after the newest patches (48k: two texts):

| Context | `patches/qwen4` up to 0057 | **Now, up to 0069** |
|---|---|---|
| 3.5k | 50.2 tok/s | **62.8 tok/s** |
| 29k | 51.0 | **62.5** |
| 48k | 47.2 | **57.9** |

The newest patches (2026-12-25) merge the many small NPU steps of a pass, ~2000 before and 718 now. The merged steps compute the same results
bit for bit. One new default, larger context steps, shifts the rounding a little in chats below ~4k tokens, less than another batch size does.
How to run it, all numbers and settings: [QWEN4.md](QWEN4.md). How it was done: [journal](journal/qwen4-snapdragon.md).

**Qwen3.6-35B-A3B (Q4_0) at 75 tok/s.** The older setup, for a smaller model file: the same NPU and the model's MTP head as a gated, 4-token
drafter. The rest of this page is mostly about it.

> **Quality note.** The Qwen3.6 numbers are for an all-**Q4_0** model, which trades some quality for speed (KLD 0.0135 against the CPU
> backend). For accuracy use a Q6_K model: Qwen4 as above, or **Tiel-Coder-35B-A3B** with Q6_K experts and Q8_0 elsewhere, gated MTP-3,
> **55.3 / 44.4 tok/s** (patch 0043) and up to 262k context (patch 0044), see [NPU.md](NPU.md#q6_k-tiel-coder-35b-a3b-patch-0043). The first
> accuracy-first setup, Q6_K experts on the GPU with MTP, reached ≈47.8 tok/s ([archive/GPU-OPENCL.md](archive/GPU-OPENCL.md)).

This repo is not llama.cpp. It holds the patches, scripts, measurements and the list of things that didn't help.

## Headline numbers

Greedy decode, 256 tokens, one code prompt and one prose prompt
([scripts/npu/mtp-bench.ps1](scripts/npu/mtp-bench.ps1)):

| Setup | Code | Prose | Code @ ~16k ctx | Prose @ ~16k ctx |
|---|---|---|---|---|
| **Qwen4-35B-A3B Q6_K on the NPU, up to 3 drafts** ([QWEN4.md](QWEN4.md)) | **76-83** | **66-69** | | |
| *Accuracy-first: Q6_K experts on the GPU, MTP (agent bench)* | *≈47.8* | | | |
| **Accuracy-first on the NPU: Tiel-Coder Q6_K experts + Q8_0, gated MTP-3** ([NPU.md](NPU.md#q6_k-tiel-coder-35b-a3b-patch-0043)) | **55.3** | **44.4** | | |
| GPU (Qualcomm fork + our 11 patches), Q4_0, no MTP | 48.9 | 49.1 | | |
| GPU, Q4_0, MTP-2 (its best) | 65.5 | 57.6 | | |
| Upstream llama.cpp, NPU, no MTP | 41.8 | 41.8 | | |
| Patched, no MTP | 59.0 | 59.0 | 51.5 | 51.7 |
| **Qwen3.6 Q4_0, patched, gated MTP-4 (this config)** | **74-76** | **64-65** | **62.9** | **55.1** |

- **Speed-up over plain decoding:** +26-29% on code and +9-11% on prose for short prompts; +22% and +7% at about 16k.
  The ranges are separate runs of the same setting.
- **Acceptance:** about 97% of drafts are accepted on code and about 90% on prose.
- **Output:** the target model verifies every draft, so the text is the target's own greedy output. Accuracy of the
  NPU kernels is checked by KLD against the CPU backend ([archive/NPU-NOV-2026.md](archive/NPU-NOV-2026.md)).

## Run it (Qwen3.6)

For Qwen4 see [QWEN4.md](QWEN4.md#run-it).

1. Build upstream llama.cpp **918fe468** with the patches:

   ```powershell
   git clone https://github.com/ggml-org/llama.cpp; cd llama.cpp; git checkout 918fe468
   git am (Get-Item path\to\this-repo\patches\npu\*.patch).FullName
   ```

   For Qwen4, apply `patches\qwen4\*.patch` on top of these ([QWEN4.md](QWEN4.md#run-it)).

   Then build with [scripts/npu/build-npu-latest.cmd](scripts/npu/build-npu-latest.cmd). It needs Hexagon SDK 6.7
   and a self-signed test certificate to sign `libggml-htp.cat`; put your cert's SHA1 in the script.

2. Use an all-Q4_0 GGUF of Qwen3.6-35B-A3B that keeps the MTP layer (`blk.40`). Q4_0 is the NPU's fastest type.

3. Start the server ([scripts/npu/start-npu-mtp.ps1](scripts/npu/start-npu-mtp.ps1)):

   ```powershell
   $env:LLAMA_MTP_DRAFT_VOCAB = "path\to\scripts\npu\draft-vocab-64k.txt"
   llama-server -m Qwen3.6-35B-A3B-Q4_0.gguf -ngl 99 -t 8 -fa on -lm mmap -c 32768 -np 1 `
     --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.7 --backend-sampling
   ```

   For the accuracy-first Tiel-Coder Q6_K model: `start-npu-mtp.ps1 -Model Tiel-Coder-35B-A3B-MTP-q6kexp.gguf -NMax 3`.
   Past 24k tokens of context, drafts are capped at 2 (`LLAMA_MTP_LONG_CTX`, 0 turns it off); measured on Tiel only.

### What each setting does

| Setting | Why |
|---|---|
| `--spec-type draft-mtp` | Draft with the model's own MTP head (no second model). |
| `--spec-draft-n-max 4` | Up to 4 drafts per round. Works because MoE verify batches of 5 rows now stay on the fast HVX kernel (patch 0041). |
| `--spec-draft-p-min 0.7` | Stop drafting when the draft head's top token is under 70% confident. 0.5 drafts too much, 0.85 stops too early. |
| `--backend-sampling` | Greedy verify on the NPU, no logits copied back to the host. |
| `LLAMA_MTP_DRAFT_VOCAB` | Draft head projects onto 64k frequent tokens instead of 248k. Same acceptance as the full vocabulary; 32k loses acceptance. Build your own with [draft-vocab.ps1](scripts/npu/draft-vocab.ps1). |

Other draft lengths, for reference (short prompts, tok/s):

| Setting | Code | Prose |
|---|---|---|
| MTP-2, no gate | 71.3 | 64.7 |
| MTP-3, no gate | 74.0 | 59.2 |
| MTP-4, no gate | 67.1 | 62.8 |
| **MTP-4, gate 0.7** | **74.5-76.0** | **64.3-65.4** |
| MTP-6, gate 0.8 | 73.5 | 62.2 |

## Why the NPU

On Qwen3.6 the patched NPU beats the Adreno GPU for decode and prefill. See [NPU.md](NPU.md) for the full patch
series, profiles and the list of what didn't help.

| | NPU (patched) | GPU (Qualcomm fork, patched) |
|---|---|---|
| Decode, no MTP | 59.0-59.3 tok/s | 51.7 tok/s |
| Prefill pp2048 | 1867 tok/s (ub 2048) | 808 tok/s (pp512) |

### Power

Tiel-Coder Q6_K, one 1024-token code generation, read from the SoC's energy meters
([scripts/npu/power-bench.ps1](scripts/npu/power-bench.ps1)), on AC, Balanced plan:

| Setup | tok/s | SoC W | Engine W | CPU W | Memory W | Laptop W | tok per joule (SoC) |
|---|---|---|---|---|---|---|---|
| **NPU, gated MTP-3** | 55.2 | **12.0** | NPU 2.8 | 6.2 | 1.8 | 29.3 | **4.59** |
| NPU, plain | 39.0 | 14.4 | NPU 3.4 | 6.5 | 2.7 | 30.1 | 2.71 |
| GPU, MTP ([original GPU config](archive/GPU-OPENCL.md)) | 43.3 | 24.7 | GPU 15.6 | 3.4 | 3.1 | 48.0 | 1.75 |
| GPU, plain | 30.8 | 26.8 | GPU 15.2 | 5.2 | 3.6 | 48.5 | 1.15 |

- The NPU with MTP gives **2.6× the tokens per joule** of the GPU with MTP, at half the SoC power.
- The NPU itself draws under 3 W. About half the SoC power on the NPU runs is the CPU (host threads waiting on
  the NPU), the next lever for efficiency.
- "Laptop W" is the system meter, including the display; treat it as rough.

Sustained, 4096 tokens after a 2-minute cool-down (hottest live thermal zone; `tz37` reads a constant 89.1 °C and
is skipped):

| Setup | tok/s | SoC W | tok per joule | Start | Peak | End |
|---|---|---|---|---|---|---|
| **NPU, gated MTP-3** | 54.8 | 13.4 | **4.08** | 33.4 °C | 66.7 °C | **50.4 °C** |
| GPU, MTP | 45.6 | 26.3 | 1.73 | 32.8 °C | 68.9 °C | 57.4 °C |

Power-saver option: `GGML_HEXAGON_OPPOLL=5` (5 ms host spin before blocking, default 50) gives 47.3 tok/s at
8.2 W SoC, +9% tokens per joule for -10% speed. Blocking (`=0`) or `-t 2` save the same ~2 W but lose more speed.

The peaks are short spikes and close; at the end of the run the GPU sits 7 °C hotter at twice the SoC power.

## Older work

The GPU (OpenCL, Adreno X2-90) work and the first NPU write-up are kept in [archive/](archive/):

- [archive/GPU-OPENCL.md](archive/GPU-OPENCL.md): Q6_K model with MTP on Qualcomm's OpenCL fork, ~47.8 tok/s;
  kernels in [kernels/](kernels/), patches in [patches/live](patches/live) and [patches/experimental](patches/experimental).
- [archive/GPU-QC-LATEST.md](archive/GPU-QC-LATEST.md): Qualcomm's latest GPU fork, 51.7 tok/s on Q4_0.
- [archive/NPU-NOV-2026.md](archive/NPU-NOV-2026.md): the first 22 NPU patches (41.8 → 59.3 tok/s, prefill +91%).
- [archive/NPU-LONGCTX-FLASHNEXT.md](archive/NPU-LONGCTX-FLASHNEXT.md): patches 0023-0028 in detail: decode to 262k
  context (45.7 / 27.8 / 18.0 tok/s at 32k / 131k / 262k), Qwen3.8-Flash-Next IQ1_M on the NPU (6.9 → 21.3 tok/s),
  memory-bandwidth measurements ([scripts/membw/](scripts/membw/)).
