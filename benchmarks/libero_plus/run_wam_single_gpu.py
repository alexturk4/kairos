import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPILE_TARGETS = ("flex_attn", "text_encoder", "vae_encoder", "video_dit", "action_dit")
# Stages whose latency each compile target is expected to change.
TARGET_STAGES = {
    "flex_attn": ("dit.video.cache", "dit.action"),
    "text_encoder": ("WanVideoUnit_PromptEmbedder",),
    "vae_encoder": ("WanVideoUnit_ImageEmbedderFused",),
    "video_dit": ("dit.video.cache",),
    "action_dit": ("dit.action",),
}
PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"
# LIBERO-Plus BDDL instructions at roughly the min/p2/p25/p50/p75/max word-count percentiles (6-54 words).
TASK_INSTRUCTIONS = (
    "position the bowl atop the cupboard",
    "Activate the cooking appliance for heating food",
    "Could you arrange the black bowl from the ramekin onto the plate",
    "Lift the darkcolored container located on the cooking appliance and set it on the dish",
    "Grasp the darkcolored rounded container from the middle of the eating surface and set it upon the flat dish",
    "place the porcelain container for hot beverages which predominantly features a white color on the ceramic "
    "disc designated for eating that is situated to the left and position the container characterized by a "
    "combination of yellow and white tones designed to hold beverages on the ceramic disc used for meals "
    "positioned on the right",
)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def compile_targets(value):
    if value == "none":
        return ()
    if value == "all":
        return COMPILE_TARGETS
    targets = tuple(dict.fromkeys(t.strip() for t in value.split(",") if t.strip()))
    unknown = [t for t in targets if t not in COMPILE_TARGETS]
    if not targets or unknown:
        raise argparse.ArgumentTypeError(
            f"expected 'none', 'all' or a comma list of {', '.join(COMPILE_TARGETS)}; got {value!r}")
    return targets


class StageTimer:
    """Records host wall time and current-stream device events per named stage."""

    def __init__(self, device):
        self.backend = torch.get_device_module(device)
        self.device = device
        self.records = []
        self.active = []

    def current(self):
        return self.active[-1] if self.active else (None, None)

    @contextlib.contextmanager
    def __call__(self, stage, step=None):
        stream = self.backend.current_stream(self.device)
        start = self.backend.Event(enable_timing=True)
        end = self.backend.Event(enable_timing=True)
        start.record(stream)
        self.active.append((stage, step))
        cpu_started = time.perf_counter()
        try:
            yield
        finally:
            cpu_wall_ms = (time.perf_counter() - cpu_started) * 1000
            end.record(stream)
            self.active.pop()
            self.records.append({"stage": stage, "step": step, "cpu_wall_ms": cpu_wall_ms,
                                 "start": start, "end": end})

    def summarize(self):
        # Events must have completed: call only after synchronizing the device.
        samples = [
            {"stage": r["stage"], "step": r["step"], "cpu_wall_ms": r["cpu_wall_ms"],
             "device_ms": r["start"].elapsed_time(r["end"])}
            for r in self.records
        ]
        stages = {}
        for sample in samples:
            stages.setdefault(sample["stage"], []).append(sample)
        summaries = {}
        for name, values in stages.items():
            summary = {"count": len(values)}
            for metric in ("cpu_wall_ms", "device_ms"):
                costs = [value[metric] for value in values]
                summary[metric] = {
                    "total": sum(costs), "mean": sum(costs) / len(costs),
                    "min": min(costs), "max": max(costs),
                }
            summaries[name] = summary
        return {"stages": summaries, "samples": samples,
                "step_count": summaries.get("denoising.step", {}).get("count", 0)}


@contextlib.contextmanager
def record_compilations(samples, current_stage=lambda: (None, None)):
    """Appends each torch.compile event (Dynamo/Inductor) with its host wall time and enclosing stage to `samples`."""
    from torch._dynamo.callback import callback_handler
    pending = []

    def on_start(*callback_args):
        trigger = getattr(callback_args[0], "callback_trigger", None) if callback_args else None
        pending.append((time.perf_counter(), getattr(trigger, "name", "DYNAMO"), current_stage()))

    def on_end(*callback_args):
        started, trigger, (stage, step) = pending.pop()
        samples.append({"trigger": trigger, "stage": stage, "step": step,
                        "cpu_wall_ms": (time.perf_counter() - started) * 1000})

    callback_handler.register_start_callback(on_start)
    callback_handler.register_end_callback(on_end)
    try:
        yield
    finally:
        callback_handler.remove_start_callback(on_start)
        callback_handler.remove_end_callback(on_end)


def check_action(output):
    action = output["action"]
    if not isinstance(action, torch.Tensor) or action.shape != (1, 32, 7):
        raise ValueError(f"Unexpected action output: {type(action)}, shape={getattr(action, 'shape', None)}")
    if not torch.isfinite(action).all().item():
        raise ValueError("Action output contains non-finite values")
    return action


def dynamo_disabled():
    import torch._dynamo
    return os.environ.get("TORCHDYNAMO_DISABLE") == "1" or bool(torch._dynamo.config.disable)


def apply_compile(model, targets, mode):
    """Compile `targets` in place; returns {name: code object} whose Dynamo cache entries count compiled variants."""
    from kairos.modules.dits import mot
    kwargs = {} if mode is None else {"mode": mode}
    mot.set_flex_attn_compile({"dynamic": False, **kwargs} if "flex_attn" in targets else None)
    codes = {}
    for target, module in (("text_encoder", getattr(model.prompter, "text_encoder", None)),
                           ("vae_encoder", getattr(getattr(model.vae, "model", None), "encoder", None))):
        if target not in targets:
            continue
        if not isinstance(module, torch.nn.Module):
            raise RuntimeError(f"Cannot compile {target}: module not found on this pipeline")
        # Instance-level forward keeps nn.Module.__call__ (and its hooks) while compiling the module body.
        forward = module.forward
        module.forward = torch.compile(forward, **kwargs)
        codes[target] = forward.__code__
    for target in ("video_dit", "action_dit"):
        if target in targets:
            mot.compile_dit_blocks(getattr(model.dit, target), **kwargs)
    if "video_dit" in targets or "action_dit" in targets:
        codes["dit_block.get_qkv"] = mot.real_dit_block_forward_get_qkv.__code__
        codes["dit_block.cross_ffn"] = mot.real_dit_block_forward_cross_ffn.__code__
    return codes


def effective_compile_targets(requested):
    from kairos.modules.dits import mot
    if requested is not None:
        return list(requested)
    return ["flex_attn"] if mot.flex_attn_compiled is not mot._flex_attn else []


def count_compiled_variants(codes):
    get_entries = getattr(torch._C._dynamo.eval_frame, "_debug_get_cache_entry_list", None)
    if get_entries is None:
        return None
    return {name: len(get_entries(code)) for name, code in codes.items()}


def describe_environment(model):
    from kairos.modules.dits import kairos_dit_v2
    return {
        "torch": torch.__version__,
        "text_encoder_device": None if model.text_encoder_device is None else str(model.text_encoder_device),
        "dynamo_disabled": dynamo_disabled(),
        "inductor_caches_disabled": os.environ.get("TORCHINDUCTOR_FORCE_DISABLE_CACHES") == "1",
        "attn_method": {name: getattr(getattr(model.dit, name, None), "attn_method", None)
                        for name in ("video_dit", "action_dit")},
        "attention_libraries": {
            "flash_attn_2": kairos_dit_v2.FLASH_ATTN_2_AVAILABLE,
            "flash_attn_3": kairos_dit_v2.FLASH_ATTN_3_AVAILABLE,
            "sageattention": kairos_dit_v2.SAGE_ATTN_AVAILABLE,
        },
    }


def stage_compile_status(targets, reports):
    """Per affected stage: targets expected to change it, observed compile events over the run, and a status label."""
    events = {}
    for report in reports:
        for sample in report["compilation_samples"]:
            events[sample["stage"]] = events.get(sample["stage"], 0) + 1
    stages = {stage: [] for stage in events}
    for target in targets:
        for stage in TARGET_STAGES[target]:
            stages.setdefault(stage, []).append(target)
    status = {}
    for stage, stage_targets in stages.items():
        count = events.get(stage, 0)
        if stage_targets:
            label = "compiled" if count else "requested-but-not-compiled"
        else:
            # e.g. eager flex_attention traces its HOP through Dynamo with the eager backend.
            label = "untargeted-compile" if count else "eager"
        status[str(stage)] = {"targets": stage_targets, "compile_events": count, "status": label}
    return status


def action_error(action, reference):
    action, reference = action.detach().float().cpu(), reference.float()
    diff = (action - reference).abs()
    return {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
            "rel_l2": (diff.norm() / reference.norm().clamp_min(1e-12)).item()}


def print_profile(report):
    print(f"  End-to-end: wall {report['end_to_end_wall_ms']:.3f} ms; "
          f"device {report['end_to_end_device_ms']:.3f} ms; "
          f"compiler callbacks {report['compilation_count']} "
          f"({report['compilation_wall_ms']:.3f} ms host wall)", flush=True)
    print("  Stage                                    Count  CPU wall total/mean ms  Device total/mean ms", flush=True)
    for name, costs in report["stages"].items():
        cpu, device = costs["cpu_wall_ms"], costs["device_ms"]
        print(f"  {name:40s} {costs['count']:5d}  "
              f"{cpu['total']:10.3f}/{cpu['mean']:9.3f}  "
              f"{device['total']:10.3f}/{device['mean']:9.3f}", flush=True)
    for sample in report["samples"]:
        if sample["stage"] == "denoising.step":
            print(f"  Denoising step {sample['step'] + 1}/{report['step_count']}: "
                  f"CPU wall {sample['cpu_wall_ms']:.3f} ms; device {sample['device_ms']:.3f} ms", flush=True)
    if report["compilation_samples"]:
        by_stage = {}
        for sample in report["compilation_samples"]:
            key = sample["stage"] if sample["step"] is None else f"{sample['stage']}[step {sample['step']}]"
            by_stage.setdefault(key, []).append(sample["trigger"])
        print("  Compile events by stage: " + "; ".join(
            f"{stage}: {', '.join(triggers)}" for stage, triggers in by_stage.items()), flush=True)
    if report.get("compiled_variants") is not None:
        print("  Compiled variants: " + ", ".join(
            f"{name}={count}" for name, count in report["compiled_variants"].items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run single-device WAM inference on synthetic LIBERO inputs.")
    parser.add_argument("--device", default=None, help="CUDA or XPU device, e.g. cuda:0 or xpu:0 (auto-detected by default)")
    parser.add_argument("--text-encoder-device", default=None,
                        help="Host the text encoder on this device (e.g. xpu:3) and disable VRAM offloading")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("KAIROS_MODEL_DIR", REPO_ROOT / "models")))
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("WAM_PRETRAINED_DIT"))
    parser.add_argument("--iterations", type=positive_int, default=None,
                        help="Total calls normally; measured calls after first-call/warm-up when profiling "
                             "(default: one per prompt)")
    parser.add_argument("--profile", action="store_true", help="Report WAM action pipeline/module latency")
    parser.add_argument("--warmup-iterations", type=positive_int, default=None,
                        help="Warm-up calls after the initial lazy-compilation call when profiling "
                             "(default: enough for every prompt to run once before steady state)")
    parser.add_argument("--prompt-index", type=int, default=None, choices=range(len(TASK_INSTRUCTIONS)),
                        help="Pin one of the built-in task instructions instead of rotating through all of them")
    parser.add_argument("--profile-output", type=Path, help="Optional JSON report (requires --profile)")
    parser.add_argument("--num-inference-steps", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--compile", type=compile_targets, default=None, metavar="TARGETS",
                        help="'none', 'all' or comma list of " + ",".join(COMPILE_TARGETS) +
                             ". Omit to keep repo defaults (flex_attn compiled with max-autotune when Dynamo is enabled). "
                             "When given, flex_attn is compiled only if listed.")
    parser.add_argument("--compile-mode", default=None,
                        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
                        help="torch.compile mode for --compile targets (torch default if omitted)")
    parser.add_argument("--save-action", type=Path,
                        help="Save {instruction: last action tensor} (.pt) for every prompt used, as a reference")
    parser.add_argument("--reference-action", type=Path,
                        help="Compare every call's action against the same instruction's action in this saved file")
    args = parser.parse_args()
    instructions = TASK_INSTRUCTIONS if args.prompt_index is None else (TASK_INSTRUCTIONS[args.prompt_index],)
    if args.iterations is None:
        args.iterations = len(instructions)
    if args.warmup_iterations is None:
        args.warmup_iterations = max(len(instructions) - 1, 1)
    if args.profile_output and not args.profile:
        parser.error("--profile-output requires --profile")
    if args.compile_mode and args.compile is None:
        parser.error("--compile-mode requires --compile")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This runner supports standalone single-process execution only")
    if args.compile and os.environ.get("TORCHDYNAMO_DISABLE") == "1":
        parser.error("TORCHDYNAMO_DISABLE=1 is set in the environment; unset it to use --compile")
    reference = torch.load(args.reference_action, map_location="cpu") if args.reference_action else None
    if reference is not None and not isinstance(reference, dict):
        parser.error("--reference-action must be a {instruction: action} file saved by --save-action")

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "xpu:0"))
    if device.type not in ("cuda", "xpu"):
        parser.error("--device must select a CUDA or XPU device")
    text_encoder_device = torch.device(args.text_encoder_device) if args.text_encoder_device else None
    if text_encoder_device is not None and (text_encoder_device.type != device.type or text_encoder_device == device):
        parser.error("--text-encoder-device must be a different device of the same type as --device")
    if args.compile and not torch.cuda.is_available():
        # Must be set before kairos DiT modules are imported; otherwise they disable Dynamo without CUDA.
        os.environ["KAIROS_ENABLE_COMPILE_WITHOUT_CUDA"] = "1"
    from kairos.apis.builder import build_model_pipeline
    from kairos.modules.dits import mot
    backend = torch.get_device_module(device)
    if not backend.is_available():
        raise RuntimeError(f"Requested accelerator is unavailable: {device}")
    backend.set_device(device)
    config_path = args.config or REPO_ROOT / "benchmarks/libero_plus/configs" / (
        "libero_wam_infer_config_xpu.py" if device.type == "xpu" else "libero_wam_infer_config.py"
    )
    print(f"Device: {device} ({backend.get_device_name(device)}); config: {config_path}", flush=True)

    model_dir = args.model_dir.expanduser().resolve()
    checkpoint = args.checkpoint or model_dir / "Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus/kairos-4B-robot-LIBERO-plus.safetensors"
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"WAM checkpoint not found: {checkpoint}")
    os.environ["KAIROS_MODEL_DIR"] = str(model_dir)
    os.environ["WAM_PRETRAINED_DIT"] = str(checkpoint)

    config = Config.fromfile(str(config_path), lazy_import=False)
    if config.pipeline.get("use_cfg_parallel", False) or config.pipeline.get("parallel_mode"):
        parser.error("The single-device runner requires a non-distributed pipeline config")
    if text_encoder_device is not None:
        config.pipeline.pipeline_args.text_encoder_device = str(text_encoder_device)
        config.pipeline.pipeline_args.vram_management_enabled = False
        print(f"Text encoder device: {text_encoder_device} ({backend.get_device_name(text_encoder_device)}); "
              "VRAM offloading disabled", flush=True)
    backend.synchronize(device)
    loading_started = time.perf_counter()
    model = build_model_pipeline(config.pipeline, device=str(device)).eval()
    loading_host_ms = (time.perf_counter() - loading_started) * 1000
    backend.synchronize(device)
    loading_wall_ms = (time.perf_counter() - loading_started) * 1000
    print(f"Model loading: host wall {loading_host_ms:.3f} ms; synchronized wall {loading_wall_ms:.3f} ms", flush=True)

    variant_codes = {"flex_attn": mot._flex_attn.__code__}
    if args.compile is not None:
        if args.compile and dynamo_disabled():
            raise RuntimeError("Dynamo is disabled in this process; --compile targets would silently run eagerly")
        variant_codes.update(apply_compile(model.pipe, args.compile, args.compile_mode))
    targets = effective_compile_targets(args.compile)
    environment = describe_environment(model.pipe)
    compile_info = {
        "requested_targets": None if args.compile is None else list(args.compile),
        "effective_targets": targets, "mode": args.compile_mode,
    }
    print(f"Compile: targets {targets or 'none'} "
          f"({'repo default' if args.compile is None else 'explicit'}; mode {args.compile_mode or 'torch default'}); "
          f"Dynamo disabled {environment['dynamo_disabled']}; attn_method {environment['attn_method']}; "
          f"attention libraries {environment['attention_libraries']}", flush=True)

    input_started = time.perf_counter()
    image = Image.fromarray(np.random.default_rng(args.seed).integers(0, 256, (224, 448, 3), dtype=np.uint8))
    inputs = {
        "robot_state": torch.zeros((1, 8), dtype=torch.float32),
        "robot_state_mask": None,
        "robot_action_horizon": 32,
        "wam_infer_mode": "action",
        "input_image": image,
        "negative_prompt": "",
        "seed": args.seed,
        "tiled": True,
        "height": 224,
        "width": 448,
        "num_frames": 1,
        "num_inference_steps": args.num_inference_steps,
        "cfg_scale": 8.0,
    }
    input_wall_ms = (time.perf_counter() - input_started) * 1000

    reports = []
    compilations = []
    saved_actions = {}
    print(f"Prompts: {'rotating ' + str(len(instructions)) if args.prompt_index is None else 'pinned #' + str(args.prompt_index)} "
          f"instruction(s), word counts {[len(task.split()) for task in instructions]}", flush=True)
    if args.profile:
        phases = ["first-call-compilation"] + ["warmup"] * args.warmup_iterations + ["steady-state"] * args.iterations
        print("Profiling WAM action only; compilation is lazy and included in first-call latency. "
              "CPU stage times include dispatch/existing waits; device events include stream idle gaps. "
              "'pipeline' is the whole model call and 'denoising.step' contains its child stages; "
              "do not sum nested rows.", flush=True)
    else:
        phases = ["warmup"] + ["steady-state"] * (args.iterations - 1)

    timer = None
    compile_recorder = record_compilations(
        compilations, lambda: timer.current() if timer else (None, None)) if args.profile else contextlib.nullcontext()
    with torch.inference_mode(), compile_recorder:
        for iteration, phase in enumerate(phases, start=1):
            prompt_index = (iteration - 1) % len(instructions)
            task = instructions[prompt_index]
            inputs["prompt"] = PROMPT_TEMPLATE.format(task=task)
            timer = StageTimer(device) if args.profile else None
            compilations.clear()
            backend.synchronize(device)
            backend.reset_peak_memory_stats(device)
            started = time.perf_counter()
            with timer("pipeline") if timer else contextlib.nullcontext():
                output = model(**inputs, stage_timer=timer)
            backend.synchronize(device)
            elapsed_ms = (time.perf_counter() - started) * 1000
            action = check_action(output)
            saved_actions[task] = action.detach().float().cpu()
            error = None
            if reference is not None:
                if task not in reference:
                    raise KeyError(f"Reference file has no action for instruction: {task!r}")
                if reference[task].shape != action.shape:
                    raise ValueError(f"Reference action shape {tuple(reference[task].shape)} != {tuple(action.shape)}")
                error = action_error(action, reference[task])
            if timer and phase == "steady-state" and compilations:
                phase = "late-compilation"
            peak_gib = backend.max_memory_allocated(device) / 1024 ** 3
            print(f"Iteration {iteration}/{len(phases)} ({phase}; prompt #{prompt_index}, {len(task.split())} words): "
                  f"action shape {tuple(action.shape)}, all finite; "
                  f"{elapsed_ms / 1000:.2f} s; peak allocated {peak_gib:.2f} GiB"
                  + ("" if error is None else
                     f"; vs reference max abs {error['max_abs']:.3e}, rel L2 {error['rel_l2']:.3e}"), flush=True)
            if timer:
                report = timer.summarize()
                report.update({
                    "iteration": iteration, "phase": phase, "prompt": task,
                    "end_to_end_wall_ms": elapsed_ms,
                    "end_to_end_device_ms": report["stages"]["pipeline"]["device_ms"]["total"],
                    "compilation_count": len(compilations),
                    "compilation_wall_ms": sum(sample["cpu_wall_ms"] for sample in compilations),
                    "compilation_samples": list(compilations), "peak_allocated_gib": peak_gib,
                    "compiled_variants": count_compiled_variants(variant_codes),
                    "action_error": error,
                })
                reports.append(report)
                print_profile(report)
    if args.save_action:
        args.save_action.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved_actions, args.save_action)
        print(f"Saved actions for {len(saved_actions)} instruction(s): {args.save_action}", flush=True)

    if args.profile:
        steady = [report for report in reports if report["phase"] == "steady-state"]
        summary = {
            "count": len(steady),
            "end_to_end_wall_mean_ms": sum(report["end_to_end_wall_ms"] for report in steady) / len(steady) if steady else None,
            "end_to_end_device_mean_ms": sum(report["end_to_end_device_ms"] for report in steady) / len(steady) if steady else None,
        }
        stage_status = stage_compile_status(targets, reports)
        print("Stage compile status: " + ("; ".join(
            f"{stage}: {s['status']} ({s['compile_events']} events; targets {s['targets'] or '-'})"
            for stage, s in stage_status.items()) or "no compile targets or events"), flush=True)
        if args.profile_output:
            args.profile_output.parent.mkdir(parents=True, exist_ok=True)
            args.profile_output.write_text(json.dumps({
                "device": str(device), "device_name": backend.get_device_name(device),
                "config": str(config_path), "seed": args.seed, "prompts": list(instructions),
                "requested_num_inference_steps": args.num_inference_steps,
                "environment": environment, "compile": compile_info, "stage_compile_status": stage_status,
                "reference_action": None if args.reference_action is None else str(args.reference_action),
                "model_loading_host_wall_ms": loading_host_ms, "model_loading_wall_ms": loading_wall_ms,
                "input_preparation_wall_ms": input_wall_ms, "iterations": reports, "steady_state": summary,
            }, indent=2) + "\n")
            print(f"Profile report: {args.profile_output}", flush=True)
        if not steady:
            raise RuntimeError("No compilation-free steady-state calls; increase --warmup-iterations and rerun")
        print(f"Steady-state mean ({len(steady)} calls): wall {summary['end_to_end_wall_mean_ms']:.3f} ms; "
              f"device {summary['end_to_end_device_mean_ms']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()