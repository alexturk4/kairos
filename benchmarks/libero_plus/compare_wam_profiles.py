"""Compare per-stage steady-state latency of two run_wam_single_gpu.py --profile-output reports."""
import argparse
import json
import statistics
from pathlib import Path


def load(path):
    report = json.loads(Path(path).read_text())
    steady = [it for it in report["iterations"] if it["phase"] == "steady-state"]
    if not steady:
        raise SystemExit(f"{path}: no steady-state iterations")
    return report, steady


def per_call(steady, stage):
    values = [it["stages"][stage]["device_ms"]["total"] for it in steady if stage in it["stages"]]
    return (statistics.mean(values), statistics.pstdev(values)) if values else (None, None)


def describe(path, report):
    env = report.get("environment", {})
    comp = report.get("compile", {})
    targets = comp.get("effective_targets", "unknown")
    return (f"{path}: {report['device_name']}; compile {targets or 'none'} "
            f"(mode {comp.get('mode') or 'torch default'}); Dynamo disabled {env.get('dynamo_disabled', '?')}; "
            f"attn_method {env.get('attn_method', '?')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-ms", type=float, default=0.1, help="Hide stages below this per-call device time in both runs")
    args = parser.parse_args()

    base, base_steady = load(args.baseline)
    cand, cand_steady = load(args.candidate)
    print("Baseline:  " + describe(args.baseline, base))
    print("Candidate: " + describe(args.candidate, cand))
    for key in ("requested_num_inference_steps", "seed", "config"):
        if base.get(key) != cand.get(key):
            print(f"WARNING: {key} differs: {base.get(key)} vs {cand.get(key)}")
    if base_steady[0]["step_count"] != cand_steady[0]["step_count"]:
        print(f"WARNING: denoising step count differs: {base_steady[0]['step_count']} vs {cand_steady[0]['step_count']}")

    first = lambda r: r["iterations"][0]
    print(f"\nFirst call wall ms: {first(base)['end_to_end_wall_ms']:.1f} vs {first(cand)['end_to_end_wall_ms']:.1f} "
          f"(compile events {first(base)['compilation_count']} vs {first(cand)['compilation_count']}; "
          f"compile host ms {first(base)['compilation_wall_ms']:.1f} vs {first(cand)['compilation_wall_ms']:.1f})")

    status = cand.get("stage_compile_status", {})
    stages = list(dict.fromkeys([*base_steady[0]["stages"], *cand_steady[0]["stages"]]))
    print(f"\nSteady-state device ms per call ({len(base_steady)} vs {len(cand_steady)} calls); "
          "nested rows (pipeline, denoising.step) contain their children")
    print(f"{'stage':40s} {'baseline':>17s} {'candidate':>17s} {'speedup':>8s}  candidate compile status")
    for stage in stages:
        (bm, bs), (cm, cs) = per_call(base_steady, stage), per_call(cand_steady, stage)
        if max(bm or 0, cm or 0) < args.min_ms:
            continue
        fmt = lambda m, s: f"{m:9.3f} ± {s:5.2f}" if m is not None else f"{'-':>17s}"
        speedup = f"{bm / cm:7.2f}x" if bm and cm else f"{'-':>8s}"
        print(f"{stage:40s} {fmt(bm, bs)} {fmt(cm, cs)} {speedup}  {status.get(stage, {}).get('status', '')}")

    errors = [it["action_error"] for it in cand_steady if it.get("action_error")]
    if errors:
        print(f"\nCandidate action vs reference ({cand.get('reference_action')}): "
              f"max abs {max(e['max_abs'] for e in errors):.3e}, max rel L2 {max(e['rel_l2'] for e in errors):.3e}")


if __name__ == "__main__":
    main()
