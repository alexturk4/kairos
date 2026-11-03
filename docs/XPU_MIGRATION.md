# Intel XPU migration handoff

## Status and scope

- Prepared: 2026-11-03.
- Repository revision inspected: `39812f7aa787dc2882a775474bc4afcd35a2ce93`.
- This is a static assessment and implementation plan, not an XPU compatibility
  certification. No migration code or environment changes have been made.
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
  They were included in the assessment and left untouched. A clone of the
  revision above alone will not include those local changes.

**Bottom line:** this is feasible in principle, but not a global replacement of
`cuda` with `xpu`. The main feasibility risks are attention kernels, GatedDeltaNet
and its Triton dependencies, and quantized text-encoder loading.

## First steps on the new machine

- [ ] Transfer this document and any required uncommitted source/config changes.
      An uncommitted document does not appear automatically in another clone.
- [ ] Record the Intel GPU model, device count, memory per device, OS/kernel,
      driver versions, Python version, and selected XPU PyTorch build.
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

> Read docs/XPU_MIGRATION.md and inspect the current working tree before changing
> anything. We are migrating the examples/inference.py flow to this Intel XPU
> machine. First establish hardware/software capabilities and the exact selected
> config/checkpoint/input, then validate the attention and GatedDeltaNet kernel
> risks. Aim for correct single-XPU inference before enabling optional features
> or optimizing. Preserve checkpoint semantics and existing NVIDIA behavior;
> distinguish verified results from assumptions.

## References

- [PyTorch Intel GPU setup and support](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
- [PyTorch distributed backends](https://docs.pytorch.org/docs/stable/distributed.html)
- [MMEngine v0.10.7 distributed initializer](https://github.com/open-mmlab/mmengine/blob/v0.10.7/mmengine/dist/utils.py)
- [Existing quickstart](./QUICKSTART.md)
- [Existing training guide](./TRAINING.md)

Recheck upstream compatibility information when implementing; no exact XPU
package combination or target Intel GPU was validated during preparation.
