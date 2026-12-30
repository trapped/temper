# Temper on Colab

Use the [PyTorch notebook](../notebooks/temper_colab_g4_cuda.ipynb) for G4, A100 or L4. Use the [JAX notebook](../notebooks/temper_colab_v6e_tpu.ipynb) for one v6e or v5e chip. Both work from a notebook upload without a repository checkout or GitHub credentials.

**Status** · The notebook training and export paths ran on a local CPU. The Blood probes, NVIDIA runtime compilation and CPU XLA tests are described [below](#local-evidence). Live Colab execution, Drive recovery, throughput, peak accelerator memory and actual charges remain unmeasured.

## First run

1. Download one notebook. In [Colab](https://colab.research.google.com/), choose **File → Upload notebook**. Select the matching accelerator under **Runtime → Change runtime type**.
2. Keep `TASK = "pretrain"` and run all cells. Approve access to your own Drive. The example uses 16 updates on bundled text. It checks the runtime, trains a small decoder and prints the Mac verification command.
3. For a real run, change `RUN`. Put either `train.txt` or `train.jsonl` with one `{"text":"…"}` object per line under `MyDrive/temper/input`. Optional `config.json` and `tokenizer.json` go beside it. Leave enough local disk for four bytes per corpus token and one checkpoint staging file.
4. After a disconnect, select the same backend and rerun all cells with the same settings. Use one writer per run. Wait for `ready.json` before copying an export. Disconnect the runtime when finished.

For an offline check, set `CPU_CHECK = True` before running. Install NumPy, safetensors, tokenizers and either PyTorch or JAX. The sparse CPU fixtures also need Transformers 4.57.6. This mode writes to `./temper-cpu`, skips Drive and downloads no model weights.

## Budget and runtime choice

Plan around **200 compute units (CCU) per month** for this Google AI Pro example. At the observed G4 rate of approximately **10 CCU/hour**, 200 units buy approximately **20 charged hours**. Reserving 20 units for compilation and retries leaves about 18 hours. A 90-minute G4 test at that rate costs about 15 units.

For A100, L4 and either TPU, divide remaining units by **the rate shown for the assigned runtime**. Compare units per million useful tokens after measuring the same recipe. Include setup, checkpoint writes and retries in the charged time. Google [describes premium access and background execution](https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/) and [does not guarantee resources or fixed limits](https://research.google.com/colaboratory/faq.html). H100 was gated behind AI Ultra in the target picker. Skip [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) here because it lacks native BF16 and FP8.

| Runtime | Device memory | BF16 TFLOP/s for planning | Suggested work |
| --- | ---: | ---: | --- |
| [G4](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) · RTX PRO 6000 Blackwell Server Edition · sm_120 | 96 GB GDDR7 | ~500 estimate | 30B-A3B ReLoRA or RLVR. Future FP8 and NVFP4 experiments |
| [A100](https://www.nvidia.com/en-us/data-center/a100/) · sm_80 | 40 or 80 GB | 312 | BF16 pretraining and dense ablations |
| [L4](https://www.nvidia.com/en-us/data-center/l4/) · sm_89 | 24 GB | 121 | Small dense runs, smoke checks, FP8-capable hardware |
| [v6e-1](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines) · Trillium | 32 GiB HBM | 918 | Single-chip BF16 pretraining. Profile compilation separately |
| [v5e-1](https://docs.cloud.google.com/tpu/docs/v5e) | 16 GiB HBM | 197 | Small XLA runs and shape validation |

These are chip figures and estimates, never training throughput. [NVIDIA lists 1 PFLOP of BF16](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) for G4's GPU without specifying a dense figure there. The planner uses half that as a proxy. L4's published 242 TFLOP/s explicitly assumes sparsity. Check [compute capabilities](https://developer.nvidia.com/cuda/gpus) before selecting a precision. The notebooks use BF16 matrix operations and FP32 master parameters for dense training. Simulated quantization supplies no NVFP4 speed measurement.

## Sizing a dense run

[The Blood planner](../src/cuda/detect.blood) uses the smaller of reported total, free and nominal memory, reserving 20%. The table uses nominal GiB ceilings and all memory free for reproducible **projections**. Servers expose fewer allocatable bytes. These larger reference shapes are separate from the small notebook defaults.

| Nominal device | Width × layers | Parameters | Microbatch × accumulation | Modeled GiB |
| --- | ---: | ---: | ---: | ---: |
| G4 96 | 2,048 × 32 | 1,694,701,568 | 16 × 1 | 75.880 |
| A100 80 | 2,048 × 32 | 1,694,701,568 | 8 × 2 | 56.880 |
| A100 40 | 1,536 × 24 | 720,486,912 | 8 × 2 | 27.604 |
| L4 24 | 1,280 × 20 | 420,166,400 | 8 × 2 | 17.891 |
| v6e-1 32 | 1,280 × 20 | 420,166,400 | 8 × 2 | 17.891 |
| v5e-1 16 | 1,024 × 16 | 218,156,032 | 8 × 2 | 10.876 |

The reference uses 1,024 tokens per sequence, 16,384 tokens per update, an 8,192-entry vocabulary, tied embeddings, full attention with 64-wide heads, 4 query heads per KV head and SwiGLU width `3d`. The planner chooses the largest eligible width in steps of 256 with at most half the free memory assigned to states. It then doubles the microbatch within budget.

- Parameters `P = Vd + d + L(25d²/2 + 3d + 128)` include the gated query projection, normalization and one residual query per layer.
- Estimated bytes `24P + BT((32L + 128)d + 16V)` allow for training state, temporary buffers and activations. B is microbatch, T is sequence length, L is depth and V is vocabulary.
- An actual XLA executable, attention scores, DeltaNet states, cuBLAS workspaces and allocator fragmentation can change the peak. Start small and measure before increasing length or batch.

## Training and recovery

**Dense.** The notebooks initialize a Qwen3.5 text decoder with gated full attention and causal Gated DeltaNet layers. A Temper `transformer` shape can supply dimensions for fresh initialization. The optional HF byte-level BPE or SuperBPE tokenizer is used directly, with round-trip checks and its original bytes preserved. Temper’s compact byte fallback is expanded to the HF schema with unchanged IDs. Set `vocab_size` to cover the highest token ID. Lines form a continuous stream separated by EOS or newline. There is no block-diagonal document mask in this recipe.

[GStack](https://arxiv.org/abs/2405.15319) copies a trained prefix and optimizer state where the requested layer types repeat. [Block AttnRes](https://arxiv.org/abs/2603.15031) mixes prior block sums with a learned query. It fades to plain residuals for the final quarter so the exported model has the trained final graph. Muon uses three [Polar Express](https://arxiv.org/abs/2505.16932) quintics for projection matrices. Adam handles embeddings, norms, filters and other tensors.

**Sparse.** On G4 choose `TASK = "relora"` for supervised cycles, or `"rlvr"` for a constrained one-token group-relative policy update. Both start from the [pinned Qwen3-30B-A3B checkpoint](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39). Its 30,532,122,624 BF16 parameters occupy 61,064,245,248 bytes. The admission floor adds 16 GiB, for 78,244,114,432 free bytes. This differs from the [hypothetical shared-expert layout](single-node-30b.md). Allow about 61 GB of local disk for the download and at least 71 GB on Drive for the default routed export, dense preview and saves.

ReLoRA targets Q/K/V/O in the final four layers, accumulates `(alpha/r) BA` into FP32 masters and resets both factors and moments at each merge. With rank 16 the master projections occupy 301,989,888 bytes and each of the factors, first moments and second moments occupies 4,456,448 bytes in aggregate. The exported full weights use base precision. RLVR samples groups of 16 answers from the same ten-digit policy it differentiates, scores exact equality and retries at most 12 prompts to find nonconstant rewards. Supply `input/rlvr.jsonl` with rows such as `{"prompt":"(7 + 4) mod 10 =","answer":1}`. No arbitrary verifier code runs.

**Recovery.** Each run writes `MyDrive/temper/<backend>-<task>/<RUN>/checkpoints`. Saves use safetensors, SHA-256 receipts and two retained generations. A changed input or recipe fingerprint aborts resume. Incomplete generations are skipped. SHA-256 detects incomplete copies. Only open files from a trusted Drive. Replaying a step uses seeded batches and sampling, though accelerators may differ numerically.

## Mac interchange

Copy the entire `export` directory for a dense run. Compare the first generated ID using the exact prompt IDs in `ready.json`. Temper supports [SuperBPE](tokenization.md), but the notebooks export a Qwen3.5 config without `temper_tokenizer_family`. That selects Qwen pre-tokenization, which can split a learned multiword token even when the tokenizer files match.

All-attention configurations receive one extra identity residual at export so Inferrax can infer the RMSNorm convention from the convolution shape. The notebook verifies unchanged probe logits.

```sh
ids=$(jq -r '.input_ids | map(tostring) | join(",")' export/ready.json)
temper infer ./export --device cpu --token-ids "$ids" --temperature 0 --max-tokens 1 --json
inferrax decode ./export "$ids" 1
```

For sparse jobs, choose the full export with `FULL_MOE`. Reopening a completed run with a different export choice reuses its final save. The sizes below count tensor bytes from the pinned model’s shapes. Allow extra space for metadata and intermediate copies.

| Directory | Consumer | Tensor bytes | Export choice |
| --- | --- | ---: | --- |
| `mac-routed` | Inferrax with dynamic top-8 routing | 61,983,596,756 | `"inferrax"` (default) or `"both"` |
| `full-moe` | Hugging Face in the original `qwen3_moe` format | 61,064,245,248 | `"hf"` or `"both"` |
| `mac-preview` | Temper and Inferrax, **approximate** | 7,562,305,748 | Always, including `"none"` |

Use each folder’s own `ready.json` and substitute its path for `export` above. The routed conversion preserves every expert and router. It expresses Qwen3 attention in Inferrax’s Qwen3.5 MoE layout with a constant half gate and doubled output projection, converts norm offsets and adds a zero shared expert. Rounding and ties can change predictions.

**Temper cannot route this Qwen3 MoE export.** Its preview uses a fixed mixture calibrated on up to 256 training tokens. It may give substantially different answers. Keep a full copy for evaluation.

## Native Blood probes

The [CUDA loader](../src/cuda/driver.blood) dynamically resolves the driver, cuBLAS and [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html). It checks the device, compiles [13 kernels](../src/cuda/kernels.blood), loads every entry and checks one SwiGLU dispatch. Use CUDA 12.8 or newer for Blackwell. The [PJRT probe](../src/tpu/pjrt.blood) checks the [OpenXLA ABI prefix](https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api.h) from `libtpu.so`. It creates no TPU client. The [StableHLO emitter](../src/tpu/stablehlo.blood) builds a static FP32 full-attention training block with Block AttnRes, Q/K norms, rotary tables, causal GQA and gated SwiGLU.

**Native trainer dispatch is pending.** Use the notebooks for training. Linux planning recognizes both device names. An explicit unsupported training request fails before it can silently run on CPU. On macOS `auto` still selects Metal. No CUDA or TPU library is linked.

To exercise just the Linux probes with Blood 0.0.25 and Clang 16+, run this Bash snippet from the checkout. Choose `cuda_probe()` or replace it with `pjrt_probe()` for TPU. Use the runtime's trusted library directories on the loader search path. The temporary package keeps probe capabilities separate from the main CLI.

```bash
(
  set -eu
  blood_bin=$(command -v blood)
  if command -v mise >/dev/null && mise which blood >/dev/null 2>&1; then
    blood_bin=$(mise which blood)
  fi
  temp=$(mktemp -d)
  trap 'rm -rf "$temp"' EXIT
  mkdir "$temp/src"
  cp src/common.blood src/cuda/{driver,detect,kernels}.blood \
    src/tpu/{pjrt,stablehlo}.blood "$temp/src/"
  cd "$temp"
  cat >package.blood <<'BLOOD'
Package {
    name: "temper", entry: "temper.main", src: "src"
    caps: [.Stdio, .Fs]
    ffi: Ffi { symbols: ["dlopen","dlsym","dlclose","memmove","@indirect"] }
}
BLOOD
  cat >src/main.blood <<'BLOOD'
namespace temper
pub fn main() -> u8 {
    provide { std.Unsafe } {
        provide { std.sys.Host, AcceleratorLink, CudaCall, PjrtCall } {
            match try cuda_probe() {
                .Ok(value) => {
                    std.sys.Stdio.write_out("${std.json.encode(value)}\n") ?? ()
                    0u8
                }
                .Err(e) => {
                    std.sys.Stdio.write_out("${e.message}\n") ?? ()
                    1u8
                }
            }
        }
    }
}
BLOOD
  "$blood_bin" run
)
```

## Local evidence

| Check | Result on the development Mac |
| --- | --- |
| Blood and Linux ABI | 5 CUDA and 5 TPU tests. Local ARM Linux fixtures covered dispatch arguments, missing-driver errors, cleanup on failed launch and PJRT table parsing |
| CUDA compilation | NVIDIA NVRTC 12.9 through Blood emitted all 13 PTX entries for sm_80, sm_89 and sm_120. CPU emulation of the kernel bodies matched PyTorch within 1.26e-5 absolute error |
| StableHLO | Eight MLIR modules passed verification and ran on CPU XLA. Four shapes matched JAX within 1.79e-7 for outputs and 5.49e-6 for all 14 input and parameter gradients |
| Dense notebooks | Both 16-step CPU runs went from 5.55979 to 1.17369 training NLL on the example. After a corrupted step-8 save, fallback to step 4 produced byte-identical final weights and optimizer tensors |
| Portability | Both Mac loaders returned token 220 on the example, 32 with a native Temper byte tokenizer and 1133 with the separate 8,192-entry SuperBPE fixture |
| Sparse interchange | Tiny ReLoRA and RLVR fixtures reloaded in Transformers. Inferrax matched 128/128 next-token choices on their routed exports and 128/128 in a second test with BF16 base tensors on CPU. Both Mac loaders ran the separate dense previews |
| Pending | Real GPU launch, PJRT initialization on TPU, live Google Drive behavior, large-model fitting, timings, costs and held-out quality |

The local Linux VM used the Mac's CPU. No accelerator speed or 30B training result follows from these checks.
