# Changes from the original repository

Append dated entries here as local adaptations are made. Record why each change
is needed, the affected files, and what was validated.

## 2026-11-04 - LIBERO-Plus inference startup and configuration

### Changes

- [WAM inference engine](benchmarks/common/wam_service/wam_infer_engine.py):
  load inference configs with `Config.fromfile(..., lazy_import=False)`.
  In the tested Python 3.12 environment, MMEngine misclassifies the frozen
  standard-library `os` module and selects lazy imports. Calling
  `os.environ.get(...)` in the config then raises a bare `RuntimeError`.
  Conventional config loading permits those environment lookups.
- [LIBERO-Plus launcher](benchmarks/libero_plus/run.sh):
  source the adjacent `.env` before applying defaults, exporting assignments to
  both the server and evaluation subprocesses. Explicit `.env` assignments take
  precedence over inherited environment values. The file is located relative to
  the script, not the caller's working directory.
- Default the model root to the repository's `models/` directory and the DiT
  checkpoint to its LIBERO-Plus checkpoint. Unlike the initial general
  Kairos3.1 checkpoint tested, the LIBERO-Plus checkpoint contains both
  `video_dit.*` and `action_dit.*` weights required by the WAM model. Deriving
  its path from the model root avoids relying on the server's working directory.
- Add a committable [env.example](benchmarks/libero_plus/env.example) with generic
  interpreter, package, model, and checkpoint paths; loopback proxy exclusions;
  and one trial per task. The existing `.gitignore` already excludes `.env`;
  local configuration and model weights are not committed.
- Update the [benchmark README](benchmarks/libero_plus/README.md) with setup,
  configuration precedence, and absolute-path guidance.

### Local setup and validation

- Used separate server and client conda environments. FastAPI and Uvicorn were
  installed in the server environment; the client environment supplies
  LIBERO-Plus, robosuite, and MuJoCo. Dependency installation is local setup,
  not a source change in this entry.
- Model assets must match the paths in the inference config. The tested layout
  includes `Wan-AI/Wan2.2-T2V-A14B/Wan2.1_VAE.pth` and
  `Qwen/Qwen2.5-VL-7B-Instruct` beneath the model root.
- Local HTTP traffic needed both `NO_PROXY` and `no_proxy` to include
  `127.0.0.1,localhost`; otherwise health checks received a proxy HTTP 403.
- Smoke test: all four WAM workers loaded, EGL initialized on evaluation GPUs
  5 and 6, two simulation clients began episodes, and inference returned
  HTTP 200. Initial requests took about 100 seconds; subsequent observed
  requests took about 0.73 seconds. The run was stopped before episode
  completion; benchmark success rates were not validated.
- Dotenv checks cover Bash syntax, expansion, precedence, child-process exports,
  operation without `.env`, loading from a different working directory, and Git
  ignore behavior. `NUM_TRIALS=1` reduces repetitions, not task count:
  the tested Background Textures category schedules 1,076 tasks.

### Known follow-up

The health polling script passes the health response as a command-line argument.
A sufficiently large model-loading error can exceed the argument-size limit and
mask the underlying failure with `Argument list too long`. This is not changed
in this entry.

## 2026-11-05 - Intel XPU Option A: assets, environment, operator checks

Steps 1-3 of the Option A plan in [XPU_MIGRATION.md](docs/XPU_MIGRATION.md).
No existing source or config was modified.

### Changes

- [kairos_4b_config_DMD_xpu.py](kairos/configs/kairos_4b_config_DMD_xpu.py):
  inherits the DMD config; points to the downloaded distilled DiT and the
  unquantized `Qwen/Qwen2.5-VL-7B-Instruct`; `vram_management_enabled=True`
  because the bf16 encoder (~16 GB) cannot co-reside with the DiT on 24 GB.
- [example_t2v_480P_smoke.json](examples/example_t2v_480P_smoke.json): the
  480P T2V example with `num_frames: 17` and a separate output directory.
- [requirements-xpu.txt](requirements-xpu.txt): pinned XPU environment with
  install order. `torch==2.14.1+xpu` / `triton-xpu==3.8.0`: triton-xpu 3.9
  (torch 2.15) removed `tl.make_block_ptr`, which the fla 0.4.0 kernels use.
  Keeping fla 0.4.0 keeps the GatedDeltaNet code identical to the NVIDIA setup.
  fla is installed with `--no-deps` (`flash-linear-attention` and `fla-core`).
- [sdpa_attention.py](kairos/modules/utils/sdpa_attention.py):
  `sliding_window_sdpa`, query-blocked SDPA with FlashAttention's window rule
  (`i - left <= j <= i + right`, negative = unlimited). Not wired in yet (Step 4).
- [tools/xpu/smoke_test.py](tools/xpu/smoke_test.py) and
  [tools/xpu/op_checks.py](tools/xpu/op_checks.py): validation scripts.

### Validation

- Assets: every safetensors shard and the VAE opened and read a tensor.
- Smoke test (Arc Pro B60, driver 1.15.38646, kernel 6.17.0-41, Python
  3.11.15): BF16 matmul, SDPA (with and without bool mask), Triton, FP64 and
  complex64/128 all pass; `has_fp64=1`. RoPE stays unchanged.
- Operator checks vs CPU float64 references, all pass:
  - `torch.nn.RMSNorm` vs the Apex formula (fp32 7e-7, bf16 within 1 ulp).
  - `sliding_window_sdpa` vs dense masks: symmetric, asymmetric, one-sided,
    and full windows, multiple block sizes (fp32 max error < 1e-6); the
    `SelfAttention.forward` dilation rearrangement with dilation 1 and 4 vs a
    mask built in original token order.
  - fla 0.4.0 chunk and fused-recurrent gated delta rule (with initial and
    final state) vs a pure-PyTorch recurrence; ShortConvolution (full and
    chunked with cache) vs causal depthwise `F.conv1d`; `FusedRMSNormGated`
    vs vendored `rms_norm_ref`; the full `GatedDeltaNet` layer called in 8
    chunks with the vendored `Cache` and `layer_idx=3` vs a whole-sequence
    reference (both chunk and fused-recurrent modes).
- Production-shape window attention (25,200 tokens, 20x128 heads, window
  3,600, bf16): ~386 ms/call with 1024-query blocks, +1.15 GiB peak memory.

### Notes

- The uncommitted edit to [docker/requirements.txt](docker/requirements.txt)
  (commenting out `flash-linear-attention` and `autoawq`) predates this entry
  and affects the CUDA image; the XPU environment uses
  [requirements-xpu.txt](requirements-xpu.txt) instead.

## 2026-11-05 - Intel XPU Option A: single-XPU inference

Steps 4-7 of the Option A plan. CUDA defaults are kept; every XPU branch is
selected by device detection.

### Changes

- [flags.py](kairos/modules/utils/flags.py): vendor `"Intel"` when
  `torch.xpu` is available (after the MetaX/NVIDIA probes) and
  `FLAGS_KAIROS_DEVICE_TYPE` (`cuda`/`xpu`/`cpu`), exported from
  `kairos.modules.utils`. XPU is never aliased to CUDA.
- [kairos_dit.py](kairos/modules/dits/kairos_dit.py),
  [kairos_dit_v2.py](kairos/modules/dits/kairos_dit_v2.py): add the missing
  `import os`. Without it, the `TORCHDYNAMO_DISABLE` guard raised `NameError`
  whenever CUDA was absent. Apex `FusedRMSNorm` is still used when importable;
  otherwise `torch.nn.RMSNorm` (same `weight` key and `eps`).
- `kairos_dit.flash_attention`: when FlashAttention and Sage are unavailable,
  use `sliding_window_sdpa` instead of raising. The full-window case also
  accepts different q/k lengths (cross-attention).
- On CUDA, both fallbacks (RMSNorm without Apex, SDPA without
  FlashAttention/Sage) still run but emit a `KAIROS WARNING` at import, so a
  broken CUDA install is visible instead of silently slower. XPU emits no
  warning. Checked by importing with `torch.cuda.is_available` patched to True.
- [builder.py](kairos/apis/builder.py): optional `device` argument.
  [kairos_embodied_api.py](kairos/apis/kairos_embodied_api.py): `device`
  defaults to `FLAGS_KAIROS_DEVICE_TYPE` (`"cuda"` on NVIDIA, as before).
- [base_pipeline.py](kairos/pipelines/base_pipeline.py),
  [kairos_embodied_pipeline_dmd.py](kairos/pipelines/kairos_embodied_pipeline_dmd.py):
  `empty_cache`, `mem_get_info`, and seeding use
  `torch.get_device_module(device)`. With `vram_management_enabled`, the text
  encoder is constructed on CPU because the bf16 encoder plus the DiT exceed
  24 GB. It moves itself to the device when encoding.
- [inference.py](examples/inference.py): device-aware `set_device`, memory
  stats (now including peak), and synchronization around the timed region.
  `gptqmodel` is imported only if installed. CUDA still uses MMEngine
  `init_dist`. Other devices use a single-process gloo group and assert
  `WORLD_SIZE == 1`. xccl failed with "oneCCL could not be initialized!
  Could not load any plugin". No device collectives run with one process.

### Validation

- `kairos.modules.dits` imports on XPU. The distilled checkpoint loads with
  `strict=True` ("All keys matched"). `DiTBlock.forward` is not compiled.
- Command (Arc Pro B60 #0, torch 2.14.1+xpu, triton-xpu 3.8.0, fla 0.4.0):
  `ZE_AFFINITY_MASK=0 bash examples/inference.sh <json> kairos/configs/kairos_4b_config_DMD_xpu.py`
- Smoke run with [example_t2v_480P_smoke.json](examples/example_t2v_480P_smoke.json):
  output is (17, 480, 640, 3) with plausible frames. Steady-state time is
  36.9 s (DiT 2.04 s/step), and peak allocated memory is 15.85 GB during the
  text-encoder phase. The warmup call took 57.7 s/step due to Triton autotuning.
- Full run with [example_t2v_480P.json](examples/example_t2v_480P.json):
  output is `output/t2v/output.mp4` at (81, 480, 640, 3). Steady-state time is
  85.0 s: the DiT takes 4 x 12.1 s, VAE decode takes 9.4 s, and the rest is
  text-encoder offload and encoding. Peak allocated memory is 15.85 GB.
  The user assessed the video quality as good, so the CPU-vs-XPU per-block
  comparison was not needed.
- CUDA: the user reported the NVIDIA path verified on a separate machine; see
  Step 8 in [XPU_MIGRATION.md](docs/XPU_MIGRATION.md) for the static review.
