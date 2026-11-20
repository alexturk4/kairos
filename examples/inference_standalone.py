import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mmengine
import torch
from mmengine import Config
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import gptqmodel  # noqa: F401
except ImportError:
    gptqmodel = None

from kairos.apis.builder import build_model_pipeline
from kairos.modules.utils import FLAGS_KAIROS_DEVICE_TYPE, parallel_state, save_image, save_video
from kairos.modules.utils.profiling import (
    StageTimer, compile_targets_type, count_compiled_variants, dynamo_disabled, print_profile, record_compilations,
    stage_compile_status,
)
from kairos.modules.utils.prompt_rewriter import PromptRewriter

COMPILE_TARGETS = ("dit_blocks", "text_encoder", "vae_encoder", "vae_decoder")
# Stages whose latency each compile target is expected to change.
TARGET_STAGES = {
    "dit_blocks": ("dit", "dit.positive", "dit.negative"),
    "text_encoder": ("WanVideoUnit_PromptEmbedder",),
    "vae_encoder": ("WanVideoUnit_InputVideoEmbedder", "WanVideoUnit_ImageEmbedderVAE", "WanVideoUnit_ImageEmbedderFused"),
    "vae_decoder": ("vae.decode",),
}


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def apply_compile(pipe, targets, mode):
    """Compile `targets` in place; returns {name: code object} whose Dynamo cache entries count compiled variants."""
    from kairos.modules.dits import kairos_dit
    kwargs = {} if mode is None else {"mode": mode}
    vae_model = getattr(pipe.vae, "model", None)
    codes = {}
    for target, module in (("text_encoder", getattr(pipe.prompter, "text_encoder", None)),
                           ("vae_encoder", getattr(vae_model, "encoder", None)),
                           ("vae_decoder", getattr(vae_model, "decoder", None))):
        if target not in targets:
            continue
        if not isinstance(module, torch.nn.Module):
            raise RuntimeError(f"Cannot compile {target}: module not found on this pipeline")
        # Instance-level forward keeps nn.Module.__call__ (and its hooks) while compiling the module body.
        forward = module.forward
        module.forward = torch.compile(forward, **kwargs)
        codes[target] = forward.__code__
    if not all(isinstance(block, kairos_dit.DiTBlock) for block in pipe.dit.blocks):
        if "dit_blocks" in targets:
            raise RuntimeError("Cannot compile dit_blocks: only KairosDiT blocks are supported")
        return codes
    # Rebinding also replaces the repo-default class-level compile, so unlisted dit_blocks run eagerly.
    kairos_dit.set_dit_blocks_compile(pipe.dit, kwargs if "dit_blocks" in targets else None)
    return codes


def describe_environment(pipe):
    from kairos.modules.dits import kairos_dit
    return {
        "torch": torch.__version__,
        "dit": type(pipe.dit).__name__,
        "dynamo_disabled": dynamo_disabled(),
        "inductor_caches_disabled": os.environ.get("TORCHINDUCTOR_FORCE_DISABLE_CACHES") == "1",
        "vram_management_enabled": pipe.vram_management_enabled,
        "text_encoder_device": None if getattr(pipe, "text_encoder_device", None) is None else str(pipe.text_encoder_device),
        "attention_libraries": {
            "flash_attn_2": kairos_dit.FLASH_ATTN_2_AVAILABLE,
            "flash_attn_3": kairos_dit.FLASH_ATTN_3_AVAILABLE,
            "sageattention": kairos_dit.SAGE_ATTN_AVAILABLE,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Profile single-device video inference without distributed initialization.")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--config_file", default="kairos/configs/kairos_4b_config_DMD.py")
    parser.add_argument("--device", default=f"{FLAGS_KAIROS_DEVICE_TYPE}:0")
    parser.add_argument("--vae-path", help="Override the VAE checkpoint path in the config")
    parser.add_argument("--text-encoder-device",
                        help="Place the text encoder on another device of the same type (disables VRAM offloading)")
    parser.add_argument("--warmup", type=positive_int, default=1)
    parser.add_argument("--iterations", type=positive_int, default=3)
    parser.add_argument("--save-output", action="store_true", help="Save the last output using the input's output_dir")
    parser.add_argument("--profile", action="store_true", help="Report per-stage pipeline/module latency")
    parser.add_argument("--profile-output", type=Path, help="Optional JSON report (requires --profile)")
    parser.add_argument("--compile", type=compile_targets_type(COMPILE_TARGETS), default=None, metavar="TARGETS",
                        help="'none', 'all' or comma list of " + ",".join(COMPILE_TARGETS) +
                             ". Omit to keep repo defaults (KairosDiT blocks compiled with max-autotune-no-cudagraphs "
                             "when Dynamo is enabled). When given, dit_blocks is compiled only if listed.")
    parser.add_argument("--compile-mode", default=None,
                        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
                        help="torch.compile mode for --compile targets (torch default if omitted)")
    parser.add_argument("--attention", default="auto", choices=("auto", "sdpa"),
                        help="KairosDiT attention: 'auto' picks FlashAttention/SageAttention when available; "
                             "'sdpa' forces the PyTorch SDPA path")
    args = parser.parse_args()
    if args.profile_output and not args.profile:
        parser.error("--profile-output requires --profile")
    if args.compile_mode and args.compile is None:
        parser.error("--compile-mode requires --compile")
    if args.compile and os.environ.get("TORCHDYNAMO_DISABLE") == "1":
        parser.error("TORCHDYNAMO_DISABLE=1 is set in the environment; unset it to use --compile")

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("standalone profiling requires a single process")
    device = torch.device(args.device)
    if device.type not in ("cuda", "xpu"):
        parser.error("--device must select a CUDA or XPU device")
    if device.type != FLAGS_KAIROS_DEVICE_TYPE:
        parser.error(f"device type must match the detected backend: {FLAGS_KAIROS_DEVICE_TYPE}")
    text_encoder_device = torch.device(args.text_encoder_device) if args.text_encoder_device else None
    if text_encoder_device is not None and (text_encoder_device.type != device.type or text_encoder_device == device):
        parser.error("--text-encoder-device must be a different device of the same type as --device")
    backend = torch.get_device_module(device)
    if not backend.is_available():
        raise RuntimeError(f"Requested accelerator is unavailable: {device}")
    backend.set_device(device)

    config = Config.fromfile(args.config_file, lazy_import=False)
    if args.vae_path:
        config.pipeline.pipeline_args.vae_path = args.vae_path
    if text_encoder_device is not None:
        config.pipeline.pipeline_args.text_encoder_device = str(text_encoder_device)
        config.pipeline.pipeline_args.vram_management_enabled = False
        print(f"Text encoder device: {text_encoder_device} ({backend.get_device_name(text_encoder_device)}); "
              "VRAM offloading disabled", flush=True)
    inputs = mmengine.load(args.input_file)
    output_dir = inputs.pop("output_dir", None)
    use_prompt_rewriter = inputs.pop("use_prompt_rewriter", False)
    if args.save_output and not output_dir:
        parser.error("--save-output requires output_dir in the input file")

    raw_prompt = inputs.get("prompt", "")
    if raw_prompt.strip() and use_prompt_rewriter:
        rewriter = PromptRewriter(config.prompt_rewriter_path)
        inputs["prompt"] = rewriter.rewrite_prompt(raw_prompt, image_path=inputs.get("input_image", ""))
    if "input_image" in inputs and isinstance(inputs["input_image"], str):
        if inputs["input_image"]:
            inputs["input_image"] = [Image.open(inputs["input_image"])]
        else:
            inputs.pop("input_image")
    inputs.pop("raw_prompt", None)
    if raw_prompt.strip() and "input_image" in inputs:
        inputs["prompt"] = "high-quality video, realistic motion, single continuous shot, no jump cuts, smooth motion. " + inputs["prompt"]

    parallel_state.reset_cfg()
    print(f"Device: {device} ({backend.get_device_name(device)}); config: {args.config_file}", flush=True)
    if args.compile and not torch.cuda.is_available():
        # Must be set before kairos DiT modules are imported; otherwise they disable Dynamo without CUDA.
        os.environ["KAIROS_ENABLE_COMPILE_WITHOUT_CUDA"] = "1"
    if args.attention == "sdpa":
        from kairos.modules.dits import kairos_dit
        # Read when attention modules are constructed and on each flash_attention() call.
        kairos_dit.FLASH_ATTN_2_AVAILABLE = kairos_dit.FLASH_ATTN_3_AVAILABLE = kairos_dit.SAGE_ATTN_AVAILABLE = False
    backend.synchronize(device)
    loading_started = time.perf_counter()
    pipeline = build_model_pipeline(config.pipeline, device=str(device)).eval()
    loading_host_ms = (time.perf_counter() - loading_started) * 1000
    backend.synchronize(device)
    loading_wall_ms = (time.perf_counter() - loading_started) * 1000
    print(f"Model loading: host wall {loading_host_ms:.3f} ms; synchronized wall {loading_wall_ms:.3f} ms", flush=True)

    from kairos.modules.dits import kairos_dit
    kairos_dit_blocks = all(isinstance(block, kairos_dit.DiTBlock) for block in pipeline.pipe.dit.blocks)
    variant_codes = {"dit_blocks": kairos_dit.dit_block_forward.__code__} if kairos_dit_blocks else {}
    if args.compile is not None:
        if args.compile and dynamo_disabled():
            raise RuntimeError("Dynamo is disabled in this process; --compile targets would silently run eagerly")
        variant_codes.update(apply_compile(pipeline.pipe, args.compile, args.compile_mode))
        targets = list(args.compile)
    else:
        targets = ["dit_blocks"] if kairos_dit_blocks and not dynamo_disabled() else []
    environment = describe_environment(pipeline.pipe)
    environment["attention"] = args.attention
    compile_info = {
        "requested_targets": None if args.compile is None else list(args.compile),
        "effective_targets": targets, "mode": args.compile_mode,
    }
    print(f"Compile: targets {targets or 'none'} "
          f"({'repo default' if args.compile is None else 'explicit'}; mode {args.compile_mode or 'torch default'}); "
          f"Dynamo disabled {environment['dynamo_disabled']}; "
          f"attention libraries {environment['attention_libraries']}", flush=True)

    phases = ["warmup"] * args.warmup + ["steady-state"] * args.iterations
    if args.profile:
        print("Profiling video generation; compilation is lazy and included in first-call latency. "
              "CPU stage times include dispatch/existing waits; device events include stream idle gaps. "
              "'pipeline' is the whole model call and 'denoising.step' contains its child stages; "
              "do not sum nested rows.", flush=True)

    timings = []
    peak_gib = 0.0
    reports = []
    compilations = []
    timer = None
    compile_recorder = record_compilations(
        compilations, lambda: timer.current() if timer else (None, None)) if args.profile else contextlib.nullcontext()
    with torch.inference_mode(), compile_recorder:
        for iteration, phase in enumerate(phases, start=1):
            timer = StageTimer(device) if args.profile else None
            compilations.clear()
            backend.synchronize(device)
            backend.reset_peak_memory_stats(device)
            started = time.perf_counter()
            with timer("pipeline") if timer else contextlib.nullcontext():
                output = pipeline(**inputs, stage_timer=timer)
            backend.synchronize(device)
            elapsed = time.perf_counter() - started
            iteration_peak_gib = backend.max_memory_allocated(device) / 1024 ** 3
            if phase == "warmup":
                print(f"Warmup {iteration}/{args.warmup}: {elapsed:.4f} s", flush=True)
            else:
                timings.append(elapsed)
                peak_gib = max(peak_gib, iteration_peak_gib)
                if timer and compilations:
                    phase = "late-compilation"
                print(f"Inference {iteration - args.warmup}/{args.iterations}"
                      f"{' (late-compilation)' if phase == 'late-compilation' else ''}: {elapsed:.4f} s", flush=True)
            if timer:
                report = timer.summarize()
                report.update({
                    "iteration": iteration, "phase": phase,
                    "end_to_end_wall_ms": elapsed * 1000,
                    "end_to_end_device_ms": report["stages"]["pipeline"]["device_ms"]["total"],
                    "compilation_count": len(compilations),
                    "compilation_wall_ms": sum(sample["cpu_wall_ms"] for sample in compilations),
                    "compilation_samples": list(compilations), "peak_allocated_gib": iteration_peak_gib,
                    "compiled_variants": count_compiled_variants(variant_codes),
                })
                reports.append(report)
                print_profile(report)

    print(f"Mean: {statistics.mean(timings):.4f} s; median: {statistics.median(timings):.4f} s; "
          f"peak allocated: {peak_gib:.2f} GiB", flush=True)

    if args.profile:
        steady = [report for report in reports if report["phase"] == "steady-state"]
        summary = {
            "count": len(steady),
            "end_to_end_wall_mean_ms": sum(report["end_to_end_wall_ms"] for report in steady) / len(steady) if steady else None,
            "end_to_end_device_mean_ms": sum(report["end_to_end_device_ms"] for report in steady) / len(steady) if steady else None,
        }
        stage_status = stage_compile_status(targets, TARGET_STAGES, reports)
        print("Stage compile status: " + ("; ".join(
            f"{stage}: {s['status']} ({s['compile_events']} events; targets {s['targets'] or '-'})"
            for stage, s in stage_status.items()) or "no compile targets or events"), flush=True)
        if args.profile_output:
            args.profile_output.parent.mkdir(parents=True, exist_ok=True)
            args.profile_output.write_text(json.dumps({
                "device": str(device), "device_name": backend.get_device_name(device),
                "config": args.config_file, "input_file": args.input_file,
                "environment": environment, "compile": compile_info, "stage_compile_status": stage_status,
                "model_loading_host_wall_ms": loading_host_ms, "model_loading_wall_ms": loading_wall_ms,
                "iterations": reports, "steady_state": summary,
            }, indent=2) + "\n")
            print(f"Profile report: {args.profile_output}", flush=True)
        if not steady:
            raise RuntimeError("No compilation-free steady-state calls; increase --warmup and rerun")
        print(f"Steady-state mean ({len(steady)} calls): wall {summary['end_to_end_wall_mean_ms']:.3f} ms; "
              f"device {summary['end_to_end_device_mean_ms']:.3f} ms", flush=True)

    if args.save_output:
        video = output.get("video") if isinstance(output, dict) else output
        if video is None or len(video) == 0:
            raise ValueError("Pipeline did not return a video")
        os.makedirs(output_dir, exist_ok=True)
        if len(video) == 1:
            save_image(video[0], os.path.join(output_dir, "output.jpg"))
        else:
            save_video(video, os.path.join(output_dir, "output.mp4"), fps=16, quality=5)


if __name__ == "__main__":
    main()