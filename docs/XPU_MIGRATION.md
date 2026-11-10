# Intel XPU migration handoff

## Status and scope

- Prepared: 2026-11-03. Revised: 2026-11-05 (see
  [Revision 2026-11-05](#revision-2026-11-05-target-machine-and-upstream-changes)).
- Repository revision inspected: `39812f7aa787dc2882a775474bc4afcd35a2ce93`;
  re-checked at `8cd0425`.
- This is a static assessment and implementation plan, not an XPU compatibility
  certification. No migration code or environment changes have been made.
- **Where they conflict, the [Revision 2026-11-05](#revision-2026-11-05-target-machine-and-upstream-changes)
  and [Option A execution plan](#option-a-execution-plan) sections supersede the
  older phase text below.** Track progress in the Option A checklist.
- Primary scope: the inference flow in [examples/inference.py](../examples/inference.py),
  including the equivalent 237-line inference snapshot supplied during planning.
  That flow loads a config and JSON input, initializes distributed state, builds
  the pipeline, optionally rewrites the prompt, runs warmup and inference, and
  saves an image or video on rank zero.
- The snapshot defaults to the distilled config, but the actual selected config
  determines which model, text encoder, and attention paths must be ported.
- Existing local modifications were present in
  [docker/requirements.txt](../docker/requirements.txt),
  [examples/inference.py](../examples/inference.py), and
  [kairos/configs/kairos_4b_config.py](../kairos/configs/kairos_4b_config.py).
  They were included in the assessment and left untouched. They are now
  committed in `9d106dd`.

**Bottom line:** this is feasible in principle, but not a global replacement of
`cuda` with `xpu`. The main feasibility risks are attention kernels, GatedDeltaNet
and its Triton dependencies, and quantized text-encoder loading.

## Revision 2026-11-05: target machine and upstream changes

### Target machine (recorded)

- 4x Intel Arc Pro B60, 24 GB each; Linux 6.17; Intel GPU driver and `xpu-smi`
  present. No Python ML environment yet (no `torch`); `models/` is absent.

### Hardware-specific risks added

1. **FP64.** Arc-class GPUs lack native FP64. `rope_apply` multiplies
   a complex-half tensor by `complex128` frequencies inside every attention block
   ([kairos_dit.py](../kairos/modules/dits/kairos_dit.py)), and
   `sinusoidal_embedding_1d` uses float64. Probe FP64/complex support first; if
   unsupported or emulated-slow, compute RoPE in FP32 real arithmetic with
   frequencies precomputed in float64 on CPU, and measure the error.
2. **24 GB per device.** 4B DiT bf16 is about 8 GB; Qwen2.5-VL-7B is about 16 GB
   bf16 or about 6 GB AWQ; the WAM action DiT and VAE add more. An unquantized
   text encoder will not co-reside with the DiT. Use `load_models_to_device`
   offload (or text-encoder unload after encoding) before considering
   quantization.
3. **`torch.compile` is disabled whenever CUDA is absent.** Both DiT modules set
   `TORCHDYNAMO_DISABLE=1` if `torch.cuda.is_available()` is false. This only
   blocks the FlexAttention path, which is deferred (see below); make the guard
   capability-based when compilation is enabled.

### Attention requirements by target

Use SDPA for the first correct run on both targets; treat FlexAttention as a
later optimization validated against the SDPA results.

- **Video generation** ([examples/inference.py](../examples/inference.py),
  `KairosDiT`): dilation is applied by rearrangement before the attention call,
  so only full attention and a symmetric token-level sliding window of
  `L * window_size` are needed. At 480x640x81 frames this is 25,200 tokens with
  a +/-3,600-token window; a single dense mask would need about 25 GB of scores.
  Use frame-blocked SDPA: each query frame block attends only to its neighbor
  frames, with a band mask inside the block.
- **WAM** ([libero_wam_infer_config.py](../benchmarks/libero_plus/configs/libero_wam_infer_config.py),
  `KairosDiTV2` + `Simple_Multi_DIT_Wrapper`): about 1,200 video tokens
  (224x448, 3 latent frames) plus 32 action tokens, so dense masks are cheap.
  [mot.py](../kairos/modules/dits/mot.py) already has an SDPA (`torch_compat`)
  branch. Add an `sdpa` case to
  [mot_mask_utils.py](../kairos/modules/dits/mot_mask_utils.py) that
  materializes the existing `mask_mod` functions with
  `torch.nn.attention.flex_attention.create_mask`, preserving FA/SWA/DSWA and
  video/action/history semantics without compilation. `mot.py` also forces
  `torch.amp.autocast('cuda', ...)`, which does not apply to XPU tensors.
- XPU SDPA with arbitrary masks may use the math path; acceptable for
  correctness, then measure before optimizing.

### Impact of upstream commit `8cd0425` (see [change.md](../change.md))

- No changes under `kairos/`; the XPU findings above still apply.
- **CUDA WAM run exists elsewhere.** The LIBERO-Plus WAM server ran on CUDA
  (Python 3.12, unquantized `Qwen/Qwen2.5-VL-7B-Instruct`, LIBERO-Plus checkpoint
  containing `video_dit.*` and `action_dit.*`), but on a different machine that
  may not be accessible. A CUDA capture is optional; see
  [Validation strategy](#validation-strategy).
- **MMEngine on Python 3.12.** `Config.fromfile` misdetects `os` and selects lazy
  imports, so configs calling `os.environ` raise `RuntimeError`. If the XPU
  environment uses Python 3.12, apply `lazy_import=False` to every XPU entry
  point that loads such configs (`examples/inference.py` currently does not).
- **Asset layout.** The tested layout stores the VAE at
  `Wan-AI/Wan2.2-T2V-A14B/Wan2.1_VAE.pth`, while the example configs expect
  `Wan2.1-T2V-14B/Wan2.1_VAE.pth`. Download once and align paths through config
  or a symlink.
- **Unquantized encoder is the validated WAM choice.** This supports deferring
  AWQ, subject to the memory constraint above.
- **Convention.** Record each XPU adaptation as a dated entry in
  [change.md](../change.md): reason, files, and what was validated.
- The health-polling `Argument list too long` issue matters only once the HTTP
  service is ported.

### Validation strategy

**Primary acceptance** is end-to-end: human assessment of generated video
quality, or task success rate for WAM (compare with the published results in
[eval_libero_plus.png](../assets/evals/eval_libero_plus.png)). No CUDA reference
is required.

**Required, cheap:** XPU vs CPU FP32/FP64 operator tests only for replaced or
re-implemented components, because semantic errors there can produce
plausible but degraded output that end-to-end assessment may not reveal:

- Sliding-window and dilated SDPA vs a dense-mask reference implementing
  FlashAttention's documented window rule (`i - left <= j <= i + right`); WAM
  dense masks vs the existing `mask_mod` definitions.
- RMSNorm vs the Apex formula; RoPE vs float64 CPU computation if changed.
- GatedDeltaNet: FLA chunk/recurrent kernels vs a short pure-PyTorch
  recurrence; short convolution vs causal depthwise `F.conv1d`; gated norm vs
  the vendored `rms_norm_ref`.

**On demand, for debugging only:** if output quality is poor, run the same
small input, seed, and text embeddings through one denoising step on CPU (FP32,
PyTorch references substituted for FLA; the host has 246 GB RAM) and XPU, and
compare per-block outputs with forward hooks to localize the fault.

A CUDA capture (inputs, seed, text embeddings, first-step DiT output, final
output) remains optional if the CUDA machine becomes accessible.

### Decision required: first inference target

**Selected 2026-11-05: Option A.** WAM (Option B) follows; shared work carries over.

| Option | Pros | Cons |
| --- | --- | --- |
| A: video generation, `kairos_4b_config_DMD.py`, single process | 4-step distilled sampling; simplest pipeline; output is directly assessable video | Needs frame-blocked SDPA for long sequences; AWQ encoder by default |
| B: WAM, LIBERO-Plus config, single process (no HTTP) | Short sequences allow dense-mask SDPA reusing existing mask definitions | More modules (`KairosDiTV2`, `mot.py`, mask builders); success-rate assessment needs the LIBERO-Plus simulator, a separate porting effort |

Shared work for both: environment, FP64 probe, Apex RMSNorm dispatch, missing
`import os`, XPU platform detection, device plumbing, runtime APIs, entry-point
bootstrap, and GatedDeltaNet via installed `fla`.

## Option A execution plan

Target: [examples/inference.py](../examples/inference.py) +
[kairos_4b_config_DMD.py](../kairos/configs/kairos_4b_config_DMD.py)
(`KairosEmbodiedPipeline_DMD`, `KairosDiT`, 4 sampling steps), one XPU, one
process. Update the checkboxes and add a [change.md](../change.md) entry as each
step completes.

### Step 1: assets and workload

- [x] Download into `models/` at the paths used by the DMD config:
      `Kairos/models/robot/kairos-robot-4B-480P-16fps-distilled.safetensors`,
      `Wan2.1-T2V-14B/Wan2.1_VAE.pth`, and **unquantized**
      `Qwen/Qwen2.5-VL-7B-Instruct` (AWQ variant only as a fallback). Ask the
      user for download sources/credentials; `models/` does not exist yet.
      Done by the user; the DiT is at
      `models/Kairos-model/kairos-agi/kairos-sensenova-robot-4B-480P-distilled/kairos-robot-4B-480P-distilled.safetensors`
      (path set in the XPU config). All shards open and read.
- [x] Add a separate XPU config (e.g. `kairos_4b_config_DMD_xpu.py`) inheriting
      the DMD settings, pointing to the unquantized encoder, with
      `vram_management_enabled=True`. Do not modify the CUDA configs.
      [kairos_4b_config_DMD_xpu.py](../kairos/configs/kairos_4b_config_DMD_xpu.py).
- [x] Workload: [example_t2v_480P.json](../examples/example_t2v_480P.json)
      (480x640, 81 frames, seed 0, no prompt rewriting). Smoke variant: the same
      with `num_frames: 17`. Frame counts must be `4n+1`; H/W multiples of 16.
      Smoke: [example_t2v_480P_smoke.json](../examples/example_t2v_480P_smoke.json).

### Step 2: environment

- [x] `uv venv` (uv is at `~/.local/bin/uv`) with Python 3.11, avoiding the
      MMEngine lazy-import issue on 3.12. There is no `python` alias; use the
      venv interpreter or `python3`.
- [x] Install `torch`/`torchvision` from the PyTorch XPU wheel index (provides
      `pytorch-triton-xpu`); confirm the wheel supports Arc Pro B60 per the
      [PyTorch Intel GPU guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html).
      **Use torch 2.14.1+xpu (triton-xpu 3.8.0), not 2.15:** triton-xpu 3.9
      removed `tl.make_block_ptr`, which fla 0.4.0 kernels use (fla >= 0.5.2
      drops it, but would change the GatedDeltaNet code vs NVIDIA).
- [x] Install [docker/requirements.txt](../docker/requirements.txt) except
      `autoawq`; install `flash-linear-attention==0.4.0` with `--no-deps` so it
      cannot replace the XPU Triton with CUDA Triton. Do not install apex,
      flash-attn, or SageAttention. Verify `triton` still resolves to the XPU build.
- [x] Smoke tests: BF16 matmul, SDPA, a trivial Triton kernel, **FP64 and
      complex64/complex128 arithmetic**. [smoke_test.py](../tools/xpu/smoke_test.py):
      all pass; B60 reports `has_fp64=1`; RoPE-pattern complex128 ~3 ms/call at
      25,200 tokens, so no RoPE change needed.
- [x] Save the working versions as an XPU requirements file; add a change.md entry.
      [requirements-xpu.txt](../requirements-xpu.txt).

### Step 3: isolated operator checks (XPU vs CPU reference, small scripts)

All in [op_checks.py](../tools/xpu/op_checks.py); all pass (2026-11-05).

- [x] RMSNorm replacement vs the Apex formula (`x * rsqrt(mean(x^2) + eps) * weight`).
      `torch.nn.RMSNorm` (same `weight` name and `eps`).
- [x] Frame-blocked sliding-window SDPA vs a dense-mask reference implementing
      FlashAttention's window rule `i - left <= j <= i + right`, including the
      dilated rearrangement used by `SelfAttention.forward`.
      Implemented as query-blocked SDPA in
      [sdpa_attention.py](../kairos/modules/utils/sdpa_attention.py) (needs no
      `L`). At 25,200 tokens, bf16: ~386 ms/call, +1.15 GiB peak.
- [x] Installed `fla` GatedDeltaNet (chunk and recurrent), ShortConvolution,
      and gated RMSNorm vs pure-PyTorch references (recurrence, causal depthwise
      `F.conv1d`, vendored `rms_norm_ref`). Also the full layer called in chunks
      with the vendored `Cache` (as in `DiTBlock`) vs a whole-sequence reference.
- [x] `rope_apply` alternative in FP32, only if the FP64/complex smoke test
      failed or is slow. Not needed; the exact `rope_apply` pattern matches on XPU.

### Step 4: import-time fixes

- [x] [flags.py](../kairos/modules/utils/flags.py): explicit XPU detection and a
      small device helper; never alias XPU to CUDA or trigger MetaX patches.
      Vendor `"Intel"` (after the MetaX/NVIDIA probes) and
      `FLAGS_KAIROS_DEVICE_TYPE` (`cuda`/`xpu`/`cpu`).
- [x] [kairos_dit.py](../kairos/modules/dits/kairos_dit.py) and
      [kairos_dit_v2.py](../kairos/modules/dits/kairos_dit_v2.py): add `import os`;
      use Apex `FusedRMSNorm` when importable, else a native RMSNorm with the same
      `weight` parameter name and `eps`. Fallback is `torch.nn.RMSNorm`.
- [x] `flash_attention` in `kairos_dit.py`: when FlashAttention/Sage are
      unavailable, use plain SDPA for full attention and the Step 3 frame-blocked
      SDPA for windows, instead of raising. (`kairos_dit_v2.py` still raises;
      it is not on the Option A path.)
- [x] Apply the RoPE precision change only if Step 3 required it. Not required.
- Exit: `import kairos.modules.dits` succeeds on XPU; the checkpoint loads with
  `strict_load`. **Met 2026-11-05** ("All keys matched"; `DiTBlock.forward`
  is not compiled because `TORCHDYNAMO_DISABLE=1` now takes effect).

### Step 5: device plumbing and runtime APIs

- [x] Pass the selected device through [builder.py](../kairos/apis/builder.py),
      [kairos_embodied_api.py](../kairos/apis/kairos_embodied_api.py) (defaults to
      `"cuda"`), [kairos_embodied_pipeline_dmd.py](../kairos/pipelines/kairos_embodied_pipeline_dmd.py),
      and [text_encoder_qwenvl.py](../kairos/modules/text_encoders/text_encoder_qwenvl.py).
      `build_model_pipeline(cfg, device=None)`; the API default is now
      `FLAGS_KAIROS_DEVICE_TYPE` (`"cuda"` on NVIDIA/MetaX). The pipeline and
      encoder already receive `device`; with `vram_management_enabled` the
      encoder is now constructed on CPU (bf16 encoder + DiT exceed 24 GB).
- [x] Make `empty_cache`, `mem_get_info`, and `manual_seed` backend-aware in
      [base_pipeline.py](../kairos/pipelines/base_pipeline.py) and the DMD pipeline.
      Via `torch.get_device_module(self.device)`.
- [x] Verify text-encoder offload: the encoder is attached as `pipe.prompter`;
      `load_models_to_device` moves non-listed children to CPU, and
      `QwenVLTextEncoder._get_qwen_prompt_embeds` moves itself back to the device.
      Confirmed in the Step 7 runs: peak 15.85 GB (encoder phase), DiT phase
      ~7.6-11.6 GB on device.

### Step 6: entry point

- [x] [inference.py](../examples/inference.py): device-aware `set_device`;
      replace MMEngine `init_dist` (NCCL/CUDA internally) with a single-process
      group on an XPU-supported backend (gloo or xccl) or a guarded no-dist path
      after auditing rank/group queries; backend-aware `print_gpu_memory`;
      synchronize the device around the timed region; make `import gptqmodel`
      conditional (only needed for AWQ).
      Non-CUDA uses a gloo group and asserts `WORLD_SIZE == 1`; xccl failed
      with "oneCCL could not be initialized! Could not load any plugin" (needs
      oneCCL setup before multi-XPU). CUDA still calls `init_dist`.
      `print_gpu_memory` also prints peak memory and runs after inference.
- [x] Keep [the CI inference copy](../.github/commons/examples/inference.py)
      consistent if it is still used. Still used by the CUDA/MetaX CI only;
      left unchanged (library changes are backward compatible).

### Step 7: end-to-end run

- [x] 17-frame smoke: finite, correctly shaped output; confirm device placement
      and peak memory. (17, 480, 640, 3), plausible frames; peak 15.85 GB;
      steady-state 36.9 s (4 steps at 2.04 s/it). First (warmup) call 57.7 s/it
      due to Triton autotuning.
- [x] Full 480P/81 frames: **user assesses video quality**. Record steady-state
      latency (warmup excluded) and peak memory. Ran 2026-11-05:
      `output/t2v/output.mp4`, (81, 480, 640, 3); steady-state 85.0 s (DiT
      4 x 12.1 s, VAE decode 9.4 s, rest is encoder offload/encode); peak
      15.85 GB. **User assessed quality as good (2026-11-05).**
- [x] If quality is poor, run the CPU-vs-XPU per-block comparison
      ([Validation strategy](#validation-strategy)). Not needed.
- [x] change.md entry with versions, command, and results.

### Step 8: NVIDIA regression

- [x] Apex/FlashAttention/Sage remain preferred when present; original configs
      and CUDA defaults unchanged. Static review done (2026-11-05): Apex is
      still imported first, the attention dispatch order is unchanged (SDPA only
      replaces the former `RuntimeError`), CUDA configs are untouched, the API
      default resolves to `"cuda"`, and `inference.py` still calls `init_dist`
      on CUDA. **CUDA run verified by the user on a separate machine
      (2026-11-05).** Visible CUDA-side differences:
      device synchronize around the timed region and an extra peak-memory line.

## Option B execution plan

**Drafted 2026-11-06.** Target: WAM action inference on one Intel Arc Pro B60
(24 GB), one process, using
[run_wam_single_gpu.py](../benchmarks/libero_plus/run_wam_single_gpu.py).
Start without the HTTP service or LIBERO-Plus simulator. Use the existing
unquantized Qwen2.5-VL-7B-Instruct encoder; the user assesses inference results.
This plan reuses the XPU environment and shared fixes recorded in Option A.
Update these checkboxes and add a dated [change.md](../change.md) entry as work
is completed. No model downloads are authorized by this plan; ask first if a
required asset is missing or needs credentials.

### Step 1: workload and local assets

- [x] Confirm one B60 is selected and record the exact input, seed, inference
  steps, config, checkpoint, VAE, and unquantized Qwen model paths. Reuse
  the LIBERO-Plus WAM checkpoint and model paths when present; ask before
  downloading any missing assets.
- [x] Keep the existing WAM dimensions and checkpoint contract: video DiT,
  action DiT, 8-value robot state, 32-step action horizon, and 7-value
  action output. Do not substitute an encoder or alter model dimensions.
- [x] Prepare a separate XPU WAM config inheriting the existing
  [LIBERO-Plus WAM config](../benchmarks/libero_plus/configs/libero_wam_infer_config.py).
  Set both DiTs to SDPA, keep single-process parallelism disabled, and
  enable model offload if needed to fit the unquantized encoder and WAM
  components in 24 GB. Leave the CUDA config unchanged.

### Step 2: reuse the Option A environment and runtime work

- [x] Use the verified Python 3.11 XPU environment and pins in
  [requirements-xpu.txt](../requirements-xpu.txt): torch 2.14.1+xpu,
  triton-xpu 3.8.0, and FLA 0.4.0. Do not reinstall CUDA dependencies or
  change FLA versions as part of this step.
- [x] Reuse Option A's explicit XPU device detection, device-aware builder and
  pipeline APIs, gloo single-process behavior where a process group is
  actually required, backend-aware cache/seed handling, RMSNorm fallback,
  and `lazy_import=False` config loading. Audit this WAM call path for
  unconditional rank/group queries before deciding whether it needs a
  process group; do not start an HTTP service.
- [x] Verify strict loading of the combined WAM checkpoint, including both
  `video_dit.*` and `action_dit.*` weights. Preserve checkpoint keys and
  shapes.

### Step 3: SDPA and dense WAM masks

- [x] Add an `sdpa` attention method for WAM in
  [mot_mask_utils.py](../kairos/modules/dits/mot_mask_utils.py) and
  [mot.py](../kairos/modules/dits/mot.py). Materialize dense boolean masks
  from the existing region `mask_mod` definitions using
  `torch.nn.attention.flex_attention.create_mask`; do not compile or use
  FlexAttention for the first XPU run.
- [x] Preserve FA, SWA, and DSWA video visibility; history-frame restrictions
  and visibility; action-to-action visibility; action-with-video-cache;
  and the existing video/action region shapes. Keep video-to-action
  visibility masked as it is today. Use PyTorch SDPA with the correct
  tensor layout and mask polarity.
- [x] Remove the hard-coded CUDA autocast context from the active WAM path or
  make it device-aware, retaining its intended FP32 computation. Keep
  existing CUDA FlashAttention/FlexAttention dispatch and defaults intact.

### Step 4: focused operator checks

- [x] Add or extend a small check only for the replaced WAM mask/attention
  component: compare each materialized mask with direct evaluation of its
  existing `mask_mod`, then compare masked SDPA output against a CPU
  reference on small tensors. Cover FA/SWA/DSWA and the history/action
  regions used by the inference path.
- [x] Run only cheap operator checks for components actually replaced. Do not
  repeat Option A RMSNorm, RoPE, or FLA checks unless their implementation
  changes. Record shape, dtype, device, and observed error.

### Step 5: standalone single-process inference

- [x] Adapt
  [run_wam_single_gpu.py](../benchmarks/libero_plus/run_wam_single_gpu.py)
  to select `xpu:0` while retaining its current CUDA behavior. Keep the
  single-process execution path; do not launch the service, clients, or
  simulator. Use the XPU config and synchronize/report memory through the
  selected device backend.
- [x] First run the existing deterministic synthetic-input smoke case and
  confirm strict checkpoint loading, XPU placement, action shape `(1, 32,
  7)`, and finite output. Treat synthetic input as a plumbing check only;
  use a suitable local image/instruction for the user's result assessment.
- [x] Keep Qwen unquantized. If memory is insufficient, investigate the
  existing text-encoder/model offload path before proposing quantization;
  ask before any download or destructive environment change.
- [ ] Have the user assess the resulting WAM inference output. Record the
  input/seed, action output or artifact, warmup and steady-state latency,
  peak memory, and assessment. Do not claim LIBERO-Plus task success from
  synthetic-input inference.

### Step 6: regression and handoff

- [x] Verify the default NVIDIA launcher/config and attention dispatch remain
  unchanged; run a CUDA smoke if that hardware is available. Record any
  limitation if runtime regression testing is unavailable.
- [x] Add a dated [change.md](../change.md) entry with files changed, pinned
  environment, launch command, validation, user assessment, and known gaps.

**Explicitly deferred:** HTTP service portability, LIBERO-Plus simulator and
benchmark success-rate evaluation, multi-XPU execution, quantization,
FlexAttention/compilation, and performance optimization.

### Progress 2026-11-09

- Added `configs/libero_wam_infer_config_xpu.py` beneath `benchmarks/libero_plus`,
  inheriting the CUDA model architecture with both attention methods set to
  `sdpa`, CPU-first unquantized encoder loading/offload, and the existing VAE at
  `models/Wan2.1-T2V-14B/Wan2.1_VAE.pth`. Config inheritance was checked against
  both original DiT dictionaries; only their attention methods differ.
- Runner selects CUDA when available, otherwise XPU, with explicit `--device`
  and `--config` overrides. Timings are synchronized; iteration 1 is labelled
  warmup and peak allocated accelerator memory is reported cumulatively.
- `.venv/bin/python -m tools.xpu.op_checks --wam-only` passed 336 XPU vs CPU
  float64 comparisons: FA/SWA/DSWA, four mask regions, history flags, zero
  video/action-length cases, FP32 and BF16; batch 1, two heads, head dimension
  16, 24 video tokens and four action tokens. Maximum absolute error:
  FP32 `6.46e-7`, BF16 `8.31e-3`. Also checked DiTV2 full/window SDPA fallback
  against CPU float64 separately. Existing CUDA attention defaults remain.
- The user downloaded the matching checkpoint to
  `models/Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus/kairos-4B-robot-LIBERO-plus.safetensors`.
  Strict loading of both DiTs succeeded. Environment unchanged: torch
  `2.14.1+xpu`; one Intel Arc Pro B60 on `xpu:0`; no process group needed.
  Encoder: `models/Qwen/Qwen2.5-VL-7B-Instruct` (unquantized).
- Full inference exposed two existing offload-order assumptions. Robot-state
  encoding now uses the proprioception encoder's actual device and returns its
  output to the context device, rather than bringing the full DiT onto XPU
  alongside Qwen. Action inference onloads the DiT before video preprocessing
  and cache construction, not after them. Saved regression checks cover both
  cases in `op_checks.py --wam-only` and pass for FP32/BF16 state encoding.
- Workload: seed 50, NumPy `default_rng(50)` synthetic uint8 RGB image of shape
  `(224, 448, 3)`, zero robot state `(1, 8)`, horizon 32, action mode,
  one input frame, tiled VAE, CFG 8, empty negative prompt. Prompt:
  `A video recorded from a robot's point of view executing the following instruction: pick up the object`.
- One-step smoke passed: finite `(1, 32, 7)` actions, 171.48 s with initial
  Triton compilation, peak allocated memory 15.64 GiB. Log:
  `output/logs/wam_xpu_smoke.log`.
- Three iterations of ten inference steps passed with finite `(1, 32, 7)`
  actions each: 35.52 s warmup, then 30.16 s and 29.92 s steady-state
  (mean 30.04 s). Peak allocated memory: 15.72 GiB, including model loading.
  Log: `output/logs/wam_xpu_3x10.log`. Command:

  ```bash
  HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python -u \
    benchmarks/libero_plus/run_wam_single_gpu.py \
    --device xpu:0 --iterations 3 --num-inference-steps 10
  ```

- Original CUDA config/launcher and optimized attention dispatch remain
  unchanged. No CUDA device is available for runtime regression. Synthetic
  inputs verify execution only: user assessment on meaningful inputs and
  LIBERO-Plus success-rate evaluation remain outstanding, not claimed.

### Codebase facts for the implementing agent

- Single-process `KairosDiT` uses the **installed** `fla.layers.GatedDeltaNet`;
  vendored `kairos.third_party.fla` TP variants are used only when `world > 1`.
  If `fla` is missing, the failure is a later `NameError`.
- `kairos_dit.py` imports `triton` and `fla.utils` at module import for a
  MetaX-only RoPE kernel, so Triton must import cleanly on XPU.
- `KairosDiT` window size passed to attention is `(L*window_size, L*window_size)`
  with `L` = tokens per frame (1,200 at 480x640); dilation is a rearrangement
  before the call.
- [manage_libs.py](../kairos/third_party/manage_libs.py), run by
  [inference.sh](../examples/inference.sh), skips SageAttention on non-CUDA.
- `transformers==5.2.0` loads AWQ through `gptqmodel`; this is why
  `inference.py` imports it.
- [kairos_4b_config.py](../kairos/configs/kairos_4b_config.py) points to a
  distilled checkpoint with the non-DMD pipeline; unconfirmed whether intended.
  Not used by Option A.
- Repository convention: dated entries in [change.md](../change.md) for every
  local adaptation.

## Option C execution plan: LIBERO-Plus benchmark on XPU

**Drafted 2026-11-09.** Goal: run the LIBERO-Plus closed-loop benchmark through
[run.sh](../benchmarks/libero_plus/run.sh) with the WAM HTTP service on the four
Arc Pro B60s, and compare per-category success rates with the CUDA reference
([eval_libero_plus.png](../assets/evals/eval_libero_plus.png)). Prerequisites:
Option B (standalone WAM on XPU, commit `f4f5b70`). The CUDA launcher, configs,
and defaults must behave exactly as before; every change is either XPU-only
configuration or a branch reached only when CUDA is unavailable. Ask before any
download, `sudo` command, or long benchmark run. Update the checkboxes and add a
dated [change.md](../change.md) entry as work is completed.

### Architecture and findings (2026-11-09 audit)

- Two processes/environments: WAM server (`uvicorn wam_service.server_multi_gpu`,
  one model replica per entry in `WAM_GPU_IDS`) and the LIBERO-Plus evaluation
  client (Hydra + robosuite 1.4.0 + MuJoCo 3.3.2 rendering through EGL). The
  client sends pickled requests to `/infer`; the model runs only on the server.
- Requests from the evaluation adapter match the Option B standalone workload:
  [wam_external_model_adapter.py](../benchmarks/common/adapters/wam_external_model_adapter.py)
  sends action mode, horizon 32, CFG 8, `tiled=True`, 224x448 input, and
  `eval_num_inference_steps=10` (from `configs/train.yaml`).
- Benchmark size: LIBERO-Plus has 10,030 tasks across 7 categories, one trial
  per task (`NUM_TRIALS=1`; the `run.sh` default of 50 is wrong for LIBERO-Plus).
  Episodes run up to 520 `libero_mix` steps plus 30 wait steps and replan every
  10 steps, so up to about 52 requests per episode.
- Cost estimate at the Option B speed (about 30 s per request with offload, one
  worker per B60): 5-26 min per episode per worker, so roughly 16-48 episodes
  per hour on four workers, or about 9-26 days for all 10,030 tasks. The
  pilot (Step 6) replaces this estimate; scope is a user decision.
- Machine facts: Ubuntu 25.10, Mesa 25.2.8 (`libEGL_mesa`, GLVND vendor
  `50_mesa.json`), four B60 render nodes (`renderD128`-`renderD131`; PCI
  `18:00.0`, `36:00.0`, `54:00.0`, `72:00.0`, the same order as `xpu:0`-`xpu:3`),
  user in the `render` group, no NVIDIA libraries, 112 CPUs, 246 GB RAM. No
  conda; use `uv`. A previous `~/.libero/config.yaml` exists; `run.sh`
  overrides it with `LIBERO_CONFIG_PATH`.

### XPU blockers found in the benchmark path

| Location | Problem on XPU | Planned fix (CUDA-neutral) |
|---|---|---|
| [server_multi_gpu.py](../benchmarks/common/wam_service/server_multi_gpu.py) `_worker_main` | Pins workers only with `CUDA_VISIBLE_DEVICES`; every XPU worker would use `xpu:0`. | Also set `ZE_AFFINITY_MASK=<id>` before the worker imports torch. CUDA ignores it. |
| [wam_infer_engine.py](../benchmarks/common/wam_service/wam_infer_engine.py) `_ensure_dist_init` | MMEngine `init_dist` is NCCL/CUDA-only. | Same as Option A: keep `init_dist` on CUDA; use a single-process gloo group otherwise. |
| [run.sh](../benchmarks/libero_plus/run.sh) | `WAM_CFG_PATH` defaults to the CUDA (flex) config; the default worker layout `0,0,1,1` puts two replicas on one GPU. | Configuration only, in `.env`: XPU config, `WAM_GPU_IDS_OVERRIDE=0,1,2,3`. |
| [run.sh](../benchmarks/libero_plus/run.sh) eval GPU detection | Counts devices with `torch.cuda` in the eval env (0 here). | Configuration only: `EVAL_GPU_ID_MODE=as_is`, `EVAL_GPU_IDS_OVERRIDE=0,1,2,3`. The scheduler derives slot count from this list, so `run4`/`run7` use four slots. |
| [egl_preflight.sh](../benchmarks/common/scripts/egl_preflight.sh) | Defaults to `libEGL_nvidia.so.0` and fails without it. | Configuration only: `LIBERO_EGL_VENDOR_MODE=system` (Mesa). |
| [eval_libero_single.py](../benchmarks/libero_plus/kairos_wam/experiments/libero/eval_libero_single.py) `_normalize_mujoco_egl_device_id` | Default `local` mode maps every eval worker to EGL device 0. | Configuration: `LIBERO_EGL_DEVICE_ID_MODE=physical`, after verifying the Mesa EGL device order (Step 3). |
| `sim_libero.yaml` `EVALUATION.device: cuda` | The eval preprocessor calls `.to("cuda")`; the scheduler does not forward extra Hydra overrides to workers. | `_resolve_eval_device`: fall back to CPU only when the configured device is CUDA and CUDA is unavailable (previously a crash). |
| [requirements-eval.txt](../benchmarks/libero_plus/requirements-eval.txt) | Pins `torch==2.7.1+cu128`. | Install the same version from the CPU wheel index; the eval client does not need an accelerator. |
| Server environment | `.venv` lacks `fastapi`/`uvicorn`; `requirment_server.txt` is CUDA-only. | Add pinned `fastapi`, `uvicorn`, `starlette` to `.venv` and record them in [requirements-xpu.txt](../requirements-xpu.txt). |

### Step 1: approvals and assets

- [x] User installs the ImageMagick runtime (requires `sudo`):
  `sudo apt install libmagickwand-7.q16-10`. LIBERO-Plus
  `libero/libero/envs/env_wrapper.py` imports `wand` (ImageMagick) and
  `skimage` at module level for its sensor-noise corruptions, so every category
  needs them; original LIBERO did not. Fontconfig and expat runtimes are already
  installed. The upstream `-dev` packages are needed only if `import wand` cannot
  find the library.
- [x] Clone [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) **outside** this
  repository (for example `~/Work/LIBERO-plus`; `third_party/` is not ignored by
  Git here) and record the commit hash. Set `LIBERO_PKG_ROOT` to it.
- [x] With approval, download `assets.zip` from the
  [LIBERO-Plus Hugging Face dataset](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main)
  and unzip it to `${LIBERO_PKG_ROOT}/libero/libero/assets`. Verify the expected
  directories (`new_objects`, `textures`, `scenes`, ...) and record its size and checksum.
- [x] Confirm `libero/libero/benchmark/task_classification.json` exists and record
  task counts per category (Step 6 also produces them with `CREATE_LISTS_ONLY=1`).
  10,030 tasks: Background Textures 1,076, Robot Initial States 1,550, Camera
  Viewpoints 1,599, Language Instructions 1,537, Sensor Noise 1,601, Objects
  Layout 1,525, Light Conditions 1,142 (suites: spatial 2,402, object 2,518,
  goal 2,591, libero_10 2,519).

### Step 2: evaluation environment (CPU torch, no CUDA wheels)

- [x] Create a Python 3.10 venv outside the repository, for example
  `uv venv --python 3.10 ~/Work/venvs/libero-plus-eval`.
- [x] Install `torch==2.7.1` and `torchvision==0.22.1` from
  `https://download.pytorch.org/whl/cpu`, then the remaining
  [requirements-eval.txt](../benchmarks/libero_plus/requirements-eval.txt) pins
  without its two CUDA torch lines, then `pip install -e ${LIBERO_PKG_ROOT}` and
  LIBERO-Plus `extra_requirements.txt`. Do not modify `requirements-eval.txt`.
  Record the exact commands and any additional pins in
  [change.md](../change.md).
- [x] Import check: `libero.libero.benchmark`, `robosuite`, `mujoco`, `wand`,
  `hydra`, and `kairoswam` on the `run.sh` `PYTHONPATH`.

### Step 3: headless rendering on Intel (Mesa EGL)

- [x] With `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`, check `eglQueryDevicesEXT()`.
  Expect at least the four B60 devices, and possibly a software device. For each
  index, query the DRM device file (`EGL_DRM_DEVICE_FILE_EXT`) and renderer
  string. Confirm indices 0-3 are hardware B60 devices (`iris`), not `llvmpipe`,
  and record the index-to-PCI mapping.
- [x] Create one LIBERO-Plus environment per category (`OffScreenRenderEnv`, two
  224x224 cameras), step dummy actions, and save frames. Visually confirm
  textures, lighting, and camera perturbations render correctly.
  (2026-11-10: first `libero_spatial` task of each category, 256x256 as in
  `get_libero_env`, Mesa EGL device 3, 10 dummy steps; all 7 OK, 1.6-9.6 s per
  env. Frames in `output/logs/libero_render/`; textures, sensor noise blur, and
  camera shift visible. User review pending.)
- [x] Run the `run.sh` preflight functions with `LIBERO_EGL_VENDOR_MODE=system`,
  `LIBERO_EGL_DEVICE_ID_MODE=physical`, and GPU IDs `0,1,2,3`.
  (2026-11-10: system GLVND, 5 EGL devices, render contexts OK on 0-3.)
- [ ] Fallback only if Mesa EGL fails: `MUJOCO_GL=osmesa` (CPU rendering; needs
  `libosmesa6`, which requires `sudo`). Record which backend was used, because
  rendering can affect results.

### Step 4: WAM service on XPU

- [x] Install the server packages into `.venv` (`fastapi==0.128.0`,
  `uvicorn==0.40.0`, `starlette==0.50.0` per
  [requirment_server.txt](../benchmarks/common/requirment_server.txt)), and add
  them to [requirements-xpu.txt](../requirements-xpu.txt). Do not install
  anything else from `requirment_server.txt`.
- [x] Apply the two server fixes from the blocker table (`ZE_AFFINITY_MASK`; gloo
  instead of `init_dist` when CUDA is absent). Leave the CUDA branches as they are.
- [x] Single-worker smoke: start the server with
  `WAM_CFG_PATH=benchmarks/libero_plus/configs/libero_wam_infer_config_xpu.py`
  and `WAM_GPU_IDS=0`. Wait for `/health`, post the Option B synthetic request,
  and compare the action with the standalone runner (same seed; expect a close
  match). Record load time and per-request latency.
- [x] Four-worker smoke: `WAM_GPU_IDS=0,1,2,3`. Confirm each worker uses a
  distinct B60 (`xpu-smi` or per-device memory), concurrent requests succeed,
  and host RAM stays within limits (offload keeps CPU copies of Qwen and the DiTs
  per worker).

### Step 5: evaluation client fix and single-task end-to-end run

- [x] Apply the `_resolve_eval_device` CPU fallback (CUDA-unavailable branch only).
- [x] Create `benchmarks/libero_plus/.env` from `env.example` (Git-ignored):
  `SERVER_PYTHON`/`KAIROS_WAM_PYTHON=.venv/bin/python`, `EVAL_PYTHON`,
  `LIBERO_PKG_ROOT`, `KAIROS_MODEL_DIR`, `WAM_CFG_PATH` (XPU config),
  `WAM_GPU_IDS_OVERRIDE=0,1,2,3`, `EVAL_GPU_IDS_OVERRIDE=0,1,2,3`,
  `EVAL_GPU_ID_MODE=as_is`, `LIBERO_EGL_VENDOR_MODE=system`,
  `LIBERO_EGL_DEVICE_ID_MODE=physical`, `NUM_TRIALS=1`.
- [x] Run one task with one trial directly through `eval_libero_single.py` against
  a one-worker server. Save the rollout video. Confirm the episode completes,
  actions are finite, and a results JSON is written. The user reviews the video.
  Record the number of requests, time per request, and episode time.
  (2026-11-10: `libero_mix`, Background Textures, task 0, server on `xpu:0`,
  EGL device 0. **Success** at about step 107 of 550: 8 requests, `infer_ms`
  28.3-34.7 s (median 28.4 s), episode 243 s, eval client 1.9 GB RSS. Results
  and video in `output/libero_plus_e2e/libero_mix/Background_Textures/`.
  Video review by the user pending.)

### Step 6: pilot and scope decision

- [x] `CREATE_LISTS_ONLY=1 bash run.sh <category>` for all seven categories;
  record task counts.
  (2026-11-10: generated with `run_libero_plus_by_category.py --create-lists-only`
  directly, the call `run.sh` makes, to avoid seven server loads; it needs
  `LIBERO_PKG_ROOT`. `output/libero_plus_pilot/category_task_lists/`: counts
  match `task_classification.json`, 10,030 total.)
- [x] Pilot: one category, a fixed small task subset (for example the first 20
  task IDs, or a stratified sample by difficulty from `task_classification.json`),
  four workers. Measure episodes per hour, server utilization, and success rate;
  check that results and `summarize_results.py` output are produced.
  (2026-11-10: Background Textures, `libero_mix` task IDs 0-19 (all
  `libero_spatial`), 4 WAM workers on `xpu:0-3`, 4 eval slots on EGL 0-3, via
  `/tmp/libero_pilot.sh`, which mirrors `run.sh` `run_category` but calls
  `run_libero_parallel_test.sh` on a 20-line task file, because
  `run_libero_manager.py` always regenerates the full category list.
  **20/20 success**; episodes 144-239 s (median 186 s); 1,196 s wall time,
  about 60 episodes/hour. 160 requests, all OK, no queueing. Mean request time
  differs by card: `xpu:0` 29.7 s, `xpu:1` 29.9 s, `xpu:2` 17.2 s, `xpu:3`
  17.3 s (single NUMA node; cause not yet profiled). Results, videos, per-task
  logs, and summary in `output/libero_plus_pilot/`. Not representative of the
  category: all 20 tasks are from the first suite and succeeded early;
  failing episodes run to 550 steps, about 55 requests.)
- [x] **Decision (user):** full benchmark, a fixed stratified subset per category,
  or performance work first. If needed, candidate optimizations are: caching text
  embeddings per prompt (the prompt is constant within an episode), avoiding Qwen
  onload/offload per request, or splitting the encoder and DiTs across XPUs.
  (2026-11-10: user accepted the single-task run and the 20/20 pilot as the
  initial functionality check, 95% Wilson interval 84-100% on these tasks; no
  full benchmark. Step 7 is not planned; the optimizations remain candidates.)
  Profile one request (text encoding, offload transfers, DiT steps, VAE) before
  choosing. Implement any optimization as a separate, validated step.

### Step 7: benchmark run and comparison

- [ ] Run the selected categories/subset with `bash run.sh <category>`, keeping
  `.env`, the commit hash, LIBERO-Plus commit, and asset checksum fixed for the
  whole run. Use `START_FROM` to resume after interruptions.
- [ ] Summarize with `summarize_results.py`. Compare per-category success with the
  CUDA reference. Report sample size and uncertainty for subsets; do not present
  subset results as full-benchmark scores.
- [ ] Investigate material gaps before attributing them to XPU numerics
  (rendering backend, offload, BF16 SDPA vs flex). If needed, compare a few
  fixed-seed episodes against a CUDA run of the same tasks, if CUDA hardware
  is available.

### Step 8: regression and handoff

- [x] Confirm by diff that the CUDA paths are unchanged: `run.sh` defaults, CUDA
  configs, NVIDIA EGL default mode, `CUDA_VISIBLE_DEVICES` pinning, and
  `init_dist` on CUDA. A CUDA smoke run is optional, if hardware is available.
  (2026-11-10: tracked code changes are only the three blocker-table fixes and
  the `requirements-xpu.txt` pins; `run.sh`, `egl_preflight.sh`, and all configs
  are unmodified. CUDA smoke run not done.)
- [ ] Optional: add a commented XPU block to
  [env.example](../benchmarks/libero_plus/env.example).
- [x] Dated [change.md](../change.md) entry: files changed, environments and pins,
  LIBERO-Plus commit and assets, `.env` (without secrets), commands, timings,
  results, and known gaps.

**Explicitly deferred:** RoboTwin, multi-XPU tensor/CFG parallelism,
quantization, FlexAttention/compilation, and any optimization not approved at
the Step 6 decision.

### Progress 2026-11-09 (Option C)

- LIBERO-Plus cloned beside the user's LIBERO at `/home/nahuja/Work/pai/LIBERO-plus`
  (commit `4976dc3`). Added an untracked empty `libero/__init__.py`; without it
  the editable install finds no packages (the user's LIBERO clone needed the same).
- `assets.zip` (6,395,849,578 bytes, SHA-256
  `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf`, verified)
  stores files under a long `inspire/.../LIBERO-plus-0/assets/` prefix. It was
  moved to `libero/libero/assets` (9.5 GB, 448,799 files, expected directories).
  `assets.zip` remains in the clone and can be deleted.
- Eval venv `/home/nahuja/Work/pai/LIBERO-plus/.venv`, CPython 3.10.20:
  `uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu`;
  then `requirements-eval.txt` without its torch lines, plus `wand==0.7.2`,
  `scikit-image==0.25.2`, `future==0.18.2`, `cloudpickle==2.1.0`
  (the last two are LIBERO-Plus pins that `bddl`/LIBERO need but are missing from
  `requirements-eval.txt`); `uv pip install --no-deps -e .`. No NVIDIA packages.
  Import check is blocked: `wand` needs `libmagickwand-7.q16-10` (user `sudo`).
- Mesa EGL: 5 devices. EGL 0-3 are B60s (`Mesa Intel(R) Arc(tm) Pro B60 Graphics
  (BMG G21)`), EGL 4 is `llvmpipe`. EGL order is the reverse of PCI/XPU order:
  EGL 0 = `72:00.0` (`xpu:3`), 1 = `54:00.0`, 2 = `36:00.0`, 3 = `18:00.0` (`xpu:0`).
  This only changes which card renders; IDs 0-3 never select `llvmpipe`.
- Server: `fastapi`/`uvicorn`/`starlette` pins added to `.venv` and
  [requirements-xpu.txt](../requirements-xpu.txt). One worker on `xpu:0`:
  gloo group created, the synthetic request returns finite `(1, 32, 7)` actions
  **bit-identical** to the standalone pipeline on `xpu:1`, deterministic across
  requests, 34.4 s first and 28.3-28.5 s steady. Four workers (`0,1,2,3`): one
  replica per B60 (about 11.6 GB device memory each by `xpu-smi`), 8 concurrent
  requests from 4 clients all bit-identical to the reference, 18-36 s per
  request, host RAM about 129 GB of 246 GB. Logs:
  `output/logs/wam_server_xpu_{1w,4w}.log`.
- Latency breakdown from the server log: the 10 denoising steps take about 0.3 s
  and VAE encoding under 0.1 s, so nearly all of the ~28 s per request is
  per-request model onload/offload and Qwen text encoding. This dominates the
  Step 6 cost estimate.
- `.env` created beside `run.sh` (Git-ignored), with `WAM_HOST=127.0.0.1` because
  the service unpickles request bodies (`run.sh` defaults to `0.0.0.0`).

### Progress 2026-11-10 (Option C import check)

- ImageMagick still not installed (`libmagickwand-7.q16-10` candidate
  `8:7.1.2.3+dfsg1-1ubuntu0.1`); `wand` cannot load, so `libero.libero.envs`,
  `libero.libero.benchmark`, `libero_utils`, and `eval_libero_single` fail.
- Import check otherwise passes: `mujoco 3.3.2`, `robosuite 1.4.0`,
  `hydra 1.2.0`, `skimage`, `kairoswam`, `libero_plus_eval_utils`. Two packages
  missing from `requirements-eval.txt` were added to the eval venv:
  `gitpython==3.1.53` (+`gitdb`, `smmap`) and `rich==14.0.0`.
- `torch.load` blocker: LIBERO-Plus `get_task_init_states()` uses the torch 2.7.1
  default `weights_only=True`; all 206 sampled init files (of 4,320) fail on
  `numpy.core.multiarray._reconstruct`, `numpy.ndarray`, `numpy.dtype`, and load
  with `weights_only=False`. This is not XPU-specific. Fix pending a user decision.
- ImageMagick installed (`libmagickwand-7.q16-10` 8:7.1.2.3+dfsg1-1ubuntu0.1).
  `wand.image`, `libero.libero.envs`, `libero.libero.benchmark`, and
  `experiments.libero.libero_utils` now import. `eval_libero_single` imports
  `action_ensembler` from its own directory, which resolves when run as a script
  (as the scheduler does); the diagnostic import-as-module failure is not a bug.
- **New blocker (not XPU-specific):** the Kairos harness calls
  `get_benchmark_dict()["libero_mix"](category_value=...)` (and base suites with
  `category_value`) in `eval_libero_single.py` and `run_libero_manager.py`.
  Upstream LIBERO-Plus `4976dc3` (all commits checked) has no `category_value`
  argument and no `libero_mix` entry in `libero_task_map`, so
  `LIBERO_MIX()` raises `KeyError: 'libero_mix'`. The CUDA machine's clone is
  locally patched (its `torch.load` lines are 28 lines later than upstream), so
  the same patch is needed here to keep task IDs and order identical to the
  reference. Waiting for the user's `git diff` from that clone.
- Render check (Step 3) passed with base-suite tasks, loading init states with
  `weights_only=False` in a diagnostic script only (clone unchanged).
- Resolved: the user's CUDA-machine clone is the same upstream commit
  (`4976dc3`) with an uncommitted patch to `README.md` and
  `libero/libero/benchmark/__init__.py`, plus an untracked
  `tests/test_benchmark_compat.py`. The patch adds `libero_mix` (the four
  classified suites concatenated in `task_classification.json` order, appended
  after the existing suites so their task orders are unchanged), an optional
  `category_value` filter that keeps suite order, and `weights_only=False` on
  both init-state loaders. Applied unchanged with `git apply` (copy kept in
  `/home/nahuja/Work/pai/libero_plus_cuda/`); the compatibility tests pass
  (78 passed). Import check now passes for every module, including
  `eval_libero_single`; `libero_mix` has 10,030 tasks and task 0 init states
  load as a `(50, 92)` array.

## First steps on the new machine

- [ ] Transfer this document and any required uncommitted source/config changes.
      An uncommitted document does not appear automatically in another clone.
- [ ] Record the Intel GPU model, device count, memory per device, OS/kernel,
      driver versions, Python version, and selected XPU PyTorch build.
      (GPU, count, memory, kernel recorded 2026-11-05; Python/PyTorch pending.)
- [ ] Record the exact launch command, input JSON, config, checkpoint versions,
      model paths, target resolution/frame count, and whether prompt rewriting
      or multi-device execution is required.
- [ ] Preserve the matching text encoder/tokenizer/processor for each checkpoint.
- [ ] Establish a reproducible baseline on the original supported machine if
      available: input assets, seeds, intermediate tensors, output artifacts,
      synchronized latency, and peak device memory.
- [ ] Create an isolated XPU environment; do not copy the CUDA environment or
      install all existing requirements blindly.
- [ ] Verify device discovery and basic XPU operations before loading Kairos.

Use the official [PyTorch Intel GPU guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
to select a supported driver and wheel combination for the specific GPU. Do not
assume all Intel GPU families have identical precision or kernel capabilities.

After installing the selected XPU PyTorch build, a minimal smoke check is:

```python
import torch

assert torch.xpu.is_available(), "Intel XPU is unavailable"
torch.xpu.set_device(0)
print(torch.__version__)
print(torch.xpu.get_device_name(0))

x = torch.randn(128, 128, device="xpu", dtype=torch.bfloat16)
y = x @ x.T
torch.xpu.synchronize()
assert y.device.type == "xpu"
assert torch.isfinite(y).all().item()
```

This only checks basic availability and BF16 matrix multiplication. It does not
establish that attention, FLA, quantization, or the full model works.

## Required changes and validation targets

| Priority | Surface | Evidence and action |
| --- | --- | --- |
| Blocker | Import-time model dependencies | [kairos_dit.py](../kairos/modules/dits/kairos_dit.py) and [kairos_dit_v2.py](../kairos/modules/dits/kairos_dit_v2.py) unconditionally import Apex `FusedRMSNorm`. Replace or dispatch to an XPU-capable/native implementation, preserving parameter names, epsilon, and precision behavior. Both also access `os.environ` without importing `os` when CUDA is unavailable, an XPU-only startup failure to fix as part of this port. |
| Blocker | Device selection and construction | [builder.py](../kairos/apis/builder.py) forwards only `config` to the model API; [kairos_embodied_api.py](../kairos/apis/kairos_embodied_api.py) defaults its separate device argument to CUDA. Adding a device field to a config alone does not currently select XPU. Wire the selected device through construction, pipelines, encoders, and VAE. |
| Blocker | Entry point and distributed bootstrap | [inference.py](../examples/inference.py) unconditionally selects CUDA and calls MMEngine distributed initialization, even with one process. The pinned MMEngine initializer defaults to NCCL and internally selects CUDA. Replace or adapt bootstrap explicitly; changing only its backend argument is insufficient. |
| Blocker / high risk | Attention | [kairos_dit.py](../kairos/modules/dits/kairos_dit.py) and [kairos_dit_v2.py](../kairos/modules/dits/kairos_dit_v2.py) dispatch to FlashAttention/SageAttention and otherwise raise outside compatibility/masked branches. Provide an XPU-capable path preserving global, sliding-window, and dilated-window semantics. |
| High risk; validate before replacing | GatedDeltaNet / FLA | [gated_deltanet_with_tp.py](../kairos/third_party/fla/layers/gated_deltanet_with_tp.py) uses custom recurrence, normalization, and convolution kernels. [FLA utilities](../kairos/third_party/fla/utils.py) already recognize XPU and map device contexts/autocast. Validate the actual reachable kernels with compatible Intel Triton support; this is not automatically a full rewrite. |
| High risk; checkpoint-dependent | Quantized text encoder | Older configs select Qwen2.5-VL AWQ weights. [text_encoder_qwenvl.py](../kairos/modules/text_encoders/text_encoder_qwenvl.py) has AWQ handling and requirements include AutoAWQ. Start with the matching unquantized model if memory permits, or validate an XPU-compatible quantization loader. Investigate the unconditional, otherwise directly unused `gptqmodel` import in [inference.py](../examples/inference.py); do not assume that import proves which quantization backend is actually selected. |
| Required | Platform detection | [flags.py](../kairos/modules/utils/flags.py) recognizes NVIDIA and MetaX only. Add explicit XPU detection/capability handling without aliasing XPU to CUDA or enabling MetaX-specific patches. |
| Required | Runtime APIs | [base_pipeline.py](../kairos/pipelines/base_pipeline.py) and [the distilled pipeline](../kairos/pipelines/kairos_embodied_pipeline_dmd.py) contain CUDA cache, memory, or seed calls. Make these backend-aware, along with entry-point memory reporting and synchronization. |
| Required for multi-device VAE | VAE movement and synchronization | [parallel_vae_wrapper.py](../kairos/modules/vaes/parallel_vae_wrapper.py) moves CPU output to a CUDA device before gathering. [wan_video_vae.py](../kairos/modules/vaes/wan_video_vae.py) also contains CUDA synchronization in distributed decoding. Use the actual selected device and validated communication backend. |
| Hardware-dependent | Precision and compilation | DiT positional embeddings use complex and float64 operations; original DiT also constructs complex values from float16. Validate on the target GPU. CUDA availability currently controls global compilation disabling. [mot.py](../kairos/modules/dits/mot.py) also explicitly names CUDA in autocast contexts. Make policies capability-based while retaining numerically sensitive FP32 computation. |
| Required | Environment and deployment | [Docker instructions](../docker/DOCKER.md) assume NVIDIA/MetaX images and NVIDIA device exposure. [benchmark server requirements](../benchmarks/common/requirment_server.txt) pin CUDA PyTorch, CUDA wheel indexes, and Triton. Prepare separately validated XPU dependencies and Intel render-device access in containers. |

### Critical implementation cautions

1. **Registry imports are eager.** [The DiT package](../kairos/modules/dits/__init__.py)
   imports both DiT versions and the video/action wrapper. An unused model
   implementation can therefore prevent startup.
2. **Attention dispatch and masks must migrate together.**
   [mot.py](../kairos/modules/dits/mot.py) has a compatibility branch, but
   [mot_mask_utils.py](../kairos/modules/dits/mot_mask_utils.py) accepts only
   `flash` or `flex` at its wrapper. Merely switching to `torch_compat` is not a
   complete WAM migration. Preserve video/action/history masks as well as local
   and dilated windows.
3. **Avoid quadratic-memory fallbacks.** A dense attention mask can make a
   small smoke test pass but exhaust memory at production video token counts.
   Never replace local attention with unrestricted global attention.
4. **FLA is not optional model logic.** Do not remove GatedDeltaNet or disable its
   short convolution to get a run to finish. Validate or port the operators while
   retaining model semantics. The [convolution implementation](../kairos/third_party/fla/modules/convolution.py)
   has a Triton path; avoid requiring the CUDA causal-convolution extension.
5. **Account for both installed and vendored FLA.** The original DiT imports
   `fla.layers.GatedDeltaNet` for its non-TP path, while other paths use
   `kairos.third_party.fla`. A patch to the vendored copy alone may not affect
   the active single-device path. Record which implementation is used.
6. **Preserve checkpoint compatibility.** The older
   [4B config](../kairos/configs/kairos_4b_config.py) expects text features of
   width 3584, whereas the newer
   [video-only config](../kairos/configs/kairos_4b_video_only_config.py) expects
   2048. Replacing an encoder family is not a portability shortcut.
7. **Separate eager execution from required compiled kernels.** Ordinary model
   compilation can initially be deferred, but FlexAttention and FLA kernels
   require their own validated strategy. Globally disabling compilation is not
   a general solution.
8. **Audit actual runtime paths, not every CUDA search hit.** Vendored third-party
   code includes examples and unused architectures. Prioritize reachable
   imports/operators rather than rewriting the entire third-party tree.

## Ordered implementation plan

### Phase 1: Target definition and source-platform baseline

Choose exactly one checkpoint/config/input combination and document the target
machine inventory. Obtain a reproducible baseline where possible.

**Exit:** a fixed workload, matching model assets, and reference outputs/tensors.
If source hardware is unavailable, label cross-device numerical parity unverified
and retain CPU/reference-operator tests where practical.

### Phase 2: Isolated XPU environment

Select mutually compatible XPU PyTorch, Transformers, FLA, and Intel-capable
Triton versions. Preserve NVIDIA dependencies as optional backend dependencies
rather than deleting existing support.

Validate:

- Device enumeration and allocation.
- FP32, BF16, and FP16 operations as needed.
- Basic scaled-dot-product attention.
- Triton kernel execution on the intended device.
- Imports without CUDA-only binaries being required.

**Exit:** primitives execute on XPU without unintended CPU fallback. Record the
working package versions and installation sources.

### Phase 3: Resolve kernel feasibility before broad refactoring

Test independently:

0. FP64 and complex arithmetic on the target GPU.
1. RMS normalization replacement, including checkpoint loading.
2. Global, sliding-window, and dilated attention with representative masks.
3. GatedDeltaNet chunk and recurrent modes, including cached state.
4. Short convolution and gated normalization.
5. Positional embeddings and complex/float64 operations.
6. FlexAttention and video/action/history masks, if using WAM.

**Exit:** required operators run on XPU, return finite results, preserve shapes
and state, and satisfy numerical tolerances selected against reference outputs.
Record actual errors rather than assuming a universal tolerance. Small operator
tests must be followed by representative production-shape memory checks.

### Phase 4: Single-XPU end-to-end inference

Implement explicit backend/device propagation and backend-aware runtime APIs.
For the first run:

- Use one XPU.
- Disable prompt rewriting.
- Use a matching unquantized text encoder where memory permits.
- Disable CFG, sequence, and tensor parallelism explicitly in the config.
- Start with a small valid image/video shape, then increase to production size.
- Preserve the warmup and image/video saving behavior of the supplied flow.

Do not simply remove distributed initialization: audit unconditional rank/group
queries first. Either maintain a valid single-process group with a supported
backend or consistently support uninitialized distributed execution.

Synchronize the selected device before and after the timed inference region;
the supplied `perf_counter` region has no explicit device synchronization.
Report warmup/compile time separately from steady-state latency.

**Exit:** the chosen production input completes, produces correctly shaped and
finite tensors, and saves a decodable image/video with the expected dimensions
and frame count. Confirm actual device placement and peak memory.

### Phase 5: Optional components

#### Prompt rewriting and quantization

[PromptRewriter](../kairos/modules/utils/prompt_rewriter.py) uses automatic device
mapping and hardcodes its loader options rather than honoring its constructor
arguments. Validate placement and memory separately before enabling it.
If using multiple ranks, also validate rank-zero rewriting and prompt sharing.

Add quantization only after the matching unquantized workload is correct. Verify
the actual loader/kernel selected, numerical effect, and memory benefit.

#### Multi-XPU inference

Use a communication backend supported by the selected XPU PyTorch build.
Current PyTorch documents XCCL for XPU communication; verify availability in the
installed build before choosing it.

Validate all-to-all, gathers, reductions (including the reduction operations used
by parallel normalization), barriers, and subgroup creation. Relevant code:

- [tp_utils.py](../kairos/modules/utils/tp_utils.py)
- [parallel_utils.py](../kairos/modules/utils/parallel_utils.py)
- [gated_deltanet_with_tp.py](../kairos/third_party/fla/layers/gated_deltanet_with_tp.py)
- [parallel_vae_wrapper.py](../kairos/modules/vaes/parallel_vae_wrapper.py)

Use local rank for physical device selection. The
[standard pipeline](../kairos/pipelines/kairos_embodied_pipeline.py) currently
constructs a CUDA device from global rank in its TeaCache synchronization path.
Retain existing device-count restrictions unless separately validated: launch
scripts advertise 2/4/8 devices, and CFG parallelism requires 4 or 8.

**Exit:** the chosen supported device counts complete without hangs and agree
with single-device execution within documented tolerances.

### Phase 6: Deployment, regression coverage, and optimization

- Update XPU installation/container instructions and a reproducible environment.
- Add Intel validation alongside the existing
  [CI matrix](../.github/workflows/ci.yml).
- Keep [the CI inference copy](../.github/commons/examples/inference.py)
  consistent with the production entry point.
- Validate both original and distilled pipelines if both are required.
- Validate video/action inference modes separately if WAM is required.
- Re-test existing NVIDIA behavior after introducing backend dispatch.
- Only then tune compilation, quantization, VAE tiling/offload, and parallelism.

**Exit:** repeatable setup and production-shape tests on the target machine,
with numerical, memory, and synchronized-latency results recorded.

## Additional scope only if needed

### HTTP inference service

[server_multi_gpu.py](../benchmarks/common/wam_service/server_multi_gpu.py) isolates
workers using `CUDA_VISIBLE_DEVICES`. Replace that with validated Intel device
selection/isolation before worker imports initialize the runtime.

[WamInferEngine](../benchmarks/common/wam_service/wam_infer_engine.py) initializes
MMEngine distributed state and stores a `device` argument without forwarding it
to model construction. Port both surfaces. These service workers are separate
model replicas; do not confuse them with tensor-parallel inference.

### Training

[train_kairos.py](../examples/train_kairos.py) has CUDA-specific selection, while
[KairosTrainer](../kairos/training/trainer.py) accepts only `NO`, `MULTI_GPU`, and
`DEEPSPEED` distributed types. Support the actual XPU distributed type reported
by the selected Accelerate stack.

Validate backward kernels, gradients, optimizer updates, mixed precision,
gradient checkpointing/offload, checkpoint save/resume, and distributed behavior.
Treat the [DeepSpeed configuration](../examples/accelerate_zero1.yaml) as a
separate compatibility exercise rather than a prerequisite for initial inference.

### Robotics benchmarks and rendering

[LIBERO launch logic](../benchmarks/libero_plus/run.sh) assumes CUDA device
enumeration/visibility, and [EGL preflight](../benchmarks/common/scripts/egl_preflight.sh)
defaults to NVIDIA graphics libraries. Port rendering/device mapping separately
from model inference.

RoboTwin/SAPIEN simulator compatibility is not established by this code audit.
The benchmark already separates an HTTP model server from the simulator, so an
XPU inference server and a separately supported simulation host may be preferable
to porting both at once.

## Completion checklist

- [ ] Target hardware/software inventory recorded.
- [ ] Exact checkpoint/config/input pairing preserved.
- [ ] XPU package environment documented and reproducible.
- [ ] No mandatory CUDA-only import on the selected execution path.
- [ ] Device selection reaches all model and tensor construction paths.
- [ ] Attention masks/windows and GatedDeltaNet state semantics preserved.
- [ ] Operator parity and production-shape memory validated.
- [ ] Single-XPU inference saves a valid output artifact.
- [ ] Timings synchronize the selected device and exclude warmup appropriately.
- [ ] Quantization/rewriting tested separately if enabled.
- [ ] Multi-XPU/service/training/rendering tested only where required.
- [ ] Existing supported backend behavior retained.

## Suggested handoff prompt

> Read docs/XPU_MIGRATION.md, especially "Revision 2026-11-05" and "Option A
> execution plan", plus change.md, and check `git status`/`git log` before
> changing anything. Continue the Intel XPU migration of examples/inference.py
> with the DMD config on a single Arc Pro B60, starting at the first unchecked
> step of the Option A checklist. Decisions already made: Option A first, SDPA
> (no FlexAttention yet), unquantized Qwen2.5-VL with text-encoder offload, I
> assess output quality myself, and only the cheap operator checks are required.
> Do not redo the analysis. Preserve checkpoint semantics and NVIDIA behavior.
> Tick checkboxes and add change.md entries as steps complete, and stop to ask
> me before downloads that need credentials or anything destructive.

## References

- [PyTorch Intel GPU setup and support](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
- [PyTorch distributed backends](https://docs.pytorch.org/docs/stable/distributed.html)
- [MMEngine v0.10.7 distributed initializer](https://github.com/open-mmlab/mmengine/blob/v0.10.7/mmengine/dist/utils.py)
- [Existing quickstart](./QUICKSTART.md)
- [Existing training guide](./TRAINING.md)

Recheck upstream compatibility information when implementing; no exact XPU
package combination or target Intel GPU was validated during preparation.
