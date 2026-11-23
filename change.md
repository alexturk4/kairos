# Changes from the original repository

Append dated entries here as local adaptations are made. Record why each change
is needed, the affected files, and what was validated.

## 2026-11-23 - Cache WAM prompt embeddings and keep the DiT resident

- `WanVideoUnit_PromptEmbedder` (`kairos_embodied_wam_pipeline.py`): cache
  `(context, context_mask)` on host keyed by `(prompt, positive)` (LRU, 1024
  entries). Only active when `qw_drop_img_in_vlm` is set (embedding then depends
  on the text alone, as in the LIBERO-Plus eval where the prompt is constant per
  task). A hit skips Qwen entirely, so it is neither loaded nor evicted.
- `WanVideoUnit_ImageEmbedderFused` now onloads `("vae", "dit")`: the DiT is
  needed right after, so it is no longer offloaded and re-onloaded every call.
- Validation on xpu:0 (`run_wam_single_gpu.py --profile`, 6 rotating prompts, 10
  steps; xpu:0 is slower than xpu:2): cache misses unchanged (18.1 s); cache
  hits 18.09 -> 0.64 s (28x) with `PromptEmbedder` 8.6 s -> 0.2 ms,
  `ImageEmbedderFused` 5.75 s -> 141 ms, peak allocated 15.6 -> 9.8 GiB.
  Actions vs the uncached baseline: bit-identical for prompts 0-1, rel L2 <=
  4.7e-2 for prompts 2-5, versus a same-code rerun noise floor of 3.7e-2. A cache
  hit returns exactly the same actions as the miss that populated it.
  Artifacts: `output/reports/prompt_cache/`.

## 2026-11-20 - Skip negative-prompt encoding in WAM action mode

- `KairosEmbodiedWAMPipeline.__call__`: force `cfg_scale=1.0` for
  `wam_infer_mode` `action`/`action_ar`. `infer_action` uses only the positive
  context, so `cfg_scale` there only decided whether the negative Qwen prompt
  and proprio passes ran. Callers (service adapter, RoboTwin policy,
  `run_wam_single_gpu.py`) still pass 8.0 and need no change.
- Validation on xpu:2 (`run_wam_single_gpu.py`, 10 steps): actions bit-identical
  to `wam_actions_after.pt` for prompts 0-1; prompts 2-5 within run-to-run
  nondeterminism (prompt 2 was exact in warmup, rel L2 5.3e-2 in steady state).
  `PromptEmbedder` 4578 -> 4502 ms (steady-state mean, within noise);
  steady-state mean 10.98 s (10.96 s before, within noise). With
  `--compile action_dit`: `dit.action` 270.8 -> 231.0 ms (1.17x), pipeline
  10.93 s (unchanged; ~97% of each call is model on/offload), first call
  19.9 s (2.0 s compile), actions within run-to-run nondeterminism (rel L2
  <= 3.9e-2). Artifacts: `output/reports/cfg_fix/wam_cfg1*`.

## 2026-11-20 - Keep the text encoder on device across CFG prompt passes

- `WanVideoUnit_PromptEmbedder` in `kairos_embodied_wam_pipeline.py`,
  `kairos_embodied_pipeline_dmd.py` and `kairos_embodied_pipeline.py`: onload
  `"prompter"` instead of `"text_encoder"`. The Qwen encoder is the pipeline
  child `prompter` (`text_encoder` is `None`), so with VRAM management enabled
  every prompt pass offloaded Qwen and `encode_prompt` reloaded it; the CFG
  negative pass bounced it XPU->CPU->XPU. No effect when VRAM management is off.
- Validation on xpu:2, steady state: WAM (`run_wam_single_gpu.py`, 6 prompts,
  10 steps) 17.57 s -> 10.96 s; video DMD (`inference_standalone.py`,
  t2v 480P smoke) 27.15 s -> 20.77 s. All savings are in `PromptEmbedder`
  (~6.5 s). Video output byte-identical; WAM actions bit-identical for
  prompts 0-1, and prompts 2-5 differ within the existing run-to-run
  nondeterminism of the fixed code (rel L2 up to 3.6e-2 against itself).
  Peak memory unchanged (15.67 / 15.85 GiB). Artifacts: `output/reports/cfg_fix/`.

## 2026-11-11 - LIBERO-Plus launcher XPU device overrides

- `benchmarks/libero_plus/run.sh`: add `WAM_XPU_IDS_OVERRIDE` (Level Zero
  worker IDs) and `EVAL_XPU_IDS_OVERRIDE` (global Intel EGL rendering IDs).
  Reuse existing worker/scheduler routing; XPU evaluation skips the CUDA
  visibility check. Default to the XPU WAM config and system/physical EGL
  only for the corresponding XPU override, preserving explicit settings.
  XPU overrides take precedence over GPU overrides for the same role,
  allowing command-line XPU selection with saved GPU settings in `.env`.
- Document selection and the distinct Level Zero/EGL numbering in launcher
  help and `benchmarks/libero_plus/env.example`. Existing GPU-only selection
  and category defaults are unchanged.
- Validation: Bash syntax and isolated routing checks pass for category
  defaults, CUDA overrides/checks, repeated XPU workers, EGL selection,
  explicit config/EGL settings, and XPU precedence over saved GPU overrides. No model or
  hardware benchmark was run for this launcher change.

## 2026-11-09 - LIBERO-Plus on XPU: WAM service and evaluation setup (in progress)

- `benchmarks/common/wam_service/server_multi_gpu.py`: workers also set
  `ZE_AFFINITY_MASK=<id>` next to `CUDA_VISIBLE_DEVICES`, so each XPU worker
  gets its own B60. CUDA ignores the variable.
- `benchmarks/common/wam_service/wam_infer_engine.py`: CUDA keeps MMEngine
  `init_dist`; other devices create a single-process gloo group (as in
  `examples/inference.py`), because `init_dist` is NCCL/CUDA-only.
- `benchmarks/libero_plus/kairos_wam/experiments/libero/eval_libero_single.py`:
  if `EVALUATION.device` is CUDA but CUDA is unavailable, preprocessing uses
  the CPU (previously a crash). The scheduler does not forward Hydra overrides
  such as `EVALUATION.device=cpu`; the model still runs on the WAM server.
- `requirements-xpu.txt`: add `fastapi==0.128.0`, `starlette==0.50.0`,
  `uvicorn==0.40.0` for the service.
- Validation: one-worker and four-worker servers on B60s return actions
  bit-identical to the standalone pipeline; details, environment, assets, and
  EGL mapping are in docs/XPU_MIGRATION.md (Option C progress). The local
  `benchmarks/libero_plus/.env` is Git-ignored. Remaining: ImageMagick runtime
  (`sudo`), rendering checks, single-task run, pilot, and benchmark.
- 2026-11-10: eval venv also needs `gitpython==3.1.53` (`kairoswam` normalizer
  imports `git`) and `rich==14.0.0` (`kairoswam` logging); neither is in
  `requirements-eval.txt`. Installed into the LIBERO-Plus venv only. LIBERO-Plus
  `get_task_init_states()` calls `torch.load()` without `weights_only`; with
  torch 2.7.1 (CUDA or CPU) all init files fail (pickled NumPy arrays). Fix
  pending a user decision.
- 2026-11-10: with ImageMagick installed, all eval-client imports pass. The
  harness needs `libero_mix` and a `category_value` argument in LIBERO-Plus
  `benchmark/__init__.py`; upstream `4976dc3` has neither (`KeyError:
  'libero_mix'`). The CUDA reference clone is locally patched; waiting for that
  diff instead of reconstructing it.
- 2026-11-10: applied the CUDA machine's LIBERO-Plus patch (same base
  `4976dc3`; adds `libero_mix`, `category_value`, and `weights_only=False`) and
  its `tests/test_benchmark_compat.py` to the local clone (outside this repo);
  78 tests pass. Eval imports and the `run.sh` EGL preflight (system GLVND,
  devices 0-3) pass.
- 2026-11-10: first end-to-end LIBERO-Plus episode on XPU (`libero_mix`,
  Background Textures, task 0, one-worker server on `xpu:0`): success after 8
  requests (median 28.4 s each), 243 s. No code changes were needed.
- 2026-11-10: Step 6 pilot (Background Textures, `libero_mix` tasks 0-19,
  four XPU workers): 20/20 success, 1,196 s, about 60 episodes/hour. Mean
  request time is about 30 s on `xpu:0`/`xpu:1` and 17 s on `xpu:2`/`xpu:3`.
  The full-category task lists are generated (10,030 tasks). No code changes.
- 2026-11-10: user accepted the single-task run and pilot as the initial
  functionality check; no full benchmark. Known gaps: success rate only on 20
  tasks of one instruction; CUDA runtime regression not run; the
  `xpu:0`/`xpu:1` vs `xpu:2`/`xpu:3` latency gap is unprofiled; the eval client
  depends on the CUDA machine's uncommitted LIBERO-Plus patch (see
  docs/XPU_MIGRATION.md); `requirements-eval.txt` lacks `gitpython`, `rich`,
  `future`, `cloudpickle`, `wand`, and `scikit-image`.

## 2026-11-09 - Single-XPU WAM portability and inference validation

- Add an inherited LIBERO-Plus XPU config using SDPA for both DiTs and existing
  CPU offload with the local VAE path. Leave the CUDA config and architecture
  unchanged. WAM pipeline constructs the offloaded encoder on CPU, matching
  the video-generation pipeline's existing loading policy.
- Add `sdpa` dense masks from existing region predicates in
  `kairos/modules/dits/mot_mask_utils.py`; connect all four WAM attention
  wrappers in `mot.py`. Timestep-embedding autocast: CUDA keeps the original
  `autocast('cuda', dtype=float32)` (FP32 time MLP); other devices disable
  autocast, matching their previous effective behavior. Review fix: the first
  version used `enabled=False` on CUDA too, which changed the CUDA time MLP
  from FP32 to BF16.
- Add the shared full/window SDPA fallback to `kairos_dit_v2.py` when optimized
  attention libraries are unavailable; retain existing optimized dispatch.
- Standalone runner accepts `--device`, auto-detects CUDA/XPU, selects the
  corresponding default config, and reports synchronized per-iteration latency
  and cumulative peak allocated memory. First iteration is labelled warmup.
- Reproducible validation: `.venv/bin/python -m tools.xpu.op_checks --wam-only`.
  336 mask/attention comparisons passed on B60 with torch `2.14.1+xpu`,
  unchanged pinned environment; FP32 max error `6.46e-7`, BF16 `8.31e-3`
  against CPU float64. Covers history flags, FA/SWA/DSWA, mixed/video/action/cache
  regions, and video-only/action-only cases. Separate DiTV2 full/window checks
  also passed. Config inheritance, local VAE resolution, and runner device
  selection passed. Editor diagnostics reported no errors in touched Python.
- After the user downloaded the matching LIBERO-Plus combined WAM checkpoint,
  strict model loading succeeded. Real inference exposed two offload issues:
  robot-state encoding must use the offloaded proprioception encoder's actual
  device, and action inference must onload the DiT before video preprocessing
  and cache construction. Fixed both in the WAM pipeline; added passing focused
  regression checks to `op_checks.py --wam-only`.
- One-step full-model smoke passed on `xpu:0`: finite `(1, 32, 7)` action,
  171.48 s including initial compilation, peak allocated 15.64 GiB.
- Full command:
  `HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python -u benchmarks/libero_plus/run_wam_single_gpu.py --device xpu:0 --iterations 3 --num-inference-steps 10`.
  All three actions were finite with shape `(1, 32, 7)`. Warmup 35.52 s;
  steady-state 30.16 s and 29.92 s (mean 30.04 s); peak allocated 15.72 GiB.
  Log: `output/logs/wam_xpu_3x10.log`. Seed 50; synthetic RGB 224x448,
  zero 8-value state, 32-step horizon, original instruction/CFG 8. Exact
  asset paths and workload are recorded in the migration document.
- No environment changes or substitute checkpoints. CUDA runtime regression
  is unavailable on this XPU-only host. User assessment of meaningful action
  outputs and LIBERO-Plus task success remain unverified; synthetic inference
  establishes plumbing and memory fit, not policy quality.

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
