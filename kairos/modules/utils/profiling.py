import argparse
import contextlib
import os
import time

import torch


def compile_targets_type(choices):
    """argparse type for 'none', 'all' or a comma list drawn from `choices`."""
    def parse(value):
        if value == "none":
            return ()
        if value == "all":
            return tuple(choices)
        targets = tuple(dict.fromkeys(t.strip() for t in value.split(",") if t.strip()))
        unknown = [t for t in targets if t not in choices]
        if not targets or unknown:
            raise argparse.ArgumentTypeError(
                f"expected 'none', 'all' or a comma list of {', '.join(choices)}; got {value!r}")
        return targets
    return parse


def dynamo_disabled():
    import torch._dynamo
    return os.environ.get("TORCHDYNAMO_DISABLE") == "1" or bool(torch._dynamo.config.disable)


def count_compiled_variants(codes):
    get_entries = getattr(torch._C._dynamo.eval_frame, "_debug_get_cache_entry_list", None)
    if get_entries is None:
        return None
    return {name: len(get_entries(code)) for name, code in codes.items()}


def stage_compile_status(targets, target_stages, reports):
    """Per affected stage: targets expected to change it, observed compile events over the run, and a status label."""
    events = {}
    for report in reports:
        for sample in report["compilation_samples"]:
            events[sample["stage"]] = events.get(sample["stage"], 0) + 1
    stages = {stage: [] for stage in events}
    for target in targets:
        for stage in target_stages[target]:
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
