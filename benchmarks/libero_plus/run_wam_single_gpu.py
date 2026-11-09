import argparse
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

from kairos.apis.builder import build_model_pipeline


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Run single-device WAM inference on synthetic LIBERO inputs.")
    parser.add_argument("--device", default=None, help="CUDA or XPU device, e.g. cuda:0 or xpu:0 (auto-detected by default)")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("KAIROS_MODEL_DIR", REPO_ROOT / "models")))
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("WAM_PRETRAINED_DIT"))
    parser.add_argument("--iterations", type=positive_int, default=3)
    parser.add_argument("--num-inference-steps", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "xpu:0"))
    if device.type not in ("cuda", "xpu"):
        parser.error("--device must select a CUDA or XPU device")
    backend = torch.get_device_module(device)
    if not backend.is_available():
        raise RuntimeError(f"Requested accelerator is unavailable: {device}")
    backend.set_device(device)
    config_path = args.config or REPO_ROOT / "benchmarks/libero_plus/configs" / (
        "libero_wam_infer_config_xpu.py" if device.type == "xpu" else "libero_wam_infer_config.py"
    )
    print(f"Device: {device} ({backend.get_device_name(device)}); config: {config_path}", flush=True)
    backend.reset_peak_memory_stats(device)

    model_dir = args.model_dir.expanduser().resolve()
    checkpoint = args.checkpoint or model_dir / "Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus/kairos-4B-robot-LIBERO-plus.safetensors"
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"WAM checkpoint not found: {checkpoint}")
    os.environ["KAIROS_MODEL_DIR"] = str(model_dir)
    os.environ["WAM_PRETRAINED_DIT"] = str(checkpoint)

    config = Config.fromfile(str(config_path), lazy_import=False)
    model = build_model_pipeline(config.pipeline, device=str(device)).eval()

    image = Image.fromarray(np.random.default_rng(args.seed).integers(0, 256, (224, 448, 3), dtype=np.uint8))
    inputs = {
        "robot_state": torch.zeros((1, 8), dtype=torch.float32),
        "robot_state_mask": None,
        "robot_action_horizon": 32,
        "wam_infer_mode": "action",
        "input_image": image,
        "prompt": "A video recorded from a robot's point of view executing the following instruction: pick up the object",
        "negative_prompt": "",
        "seed": args.seed,
        "tiled": True,
        "height": 224,
        "width": 448,
        "num_frames": 1,
        "num_inference_steps": args.num_inference_steps,
        "cfg_scale": 8.0,
    }

    with torch.inference_mode():
        for iteration in range(args.iterations):
            backend.synchronize(device)
            started = time.perf_counter()
            output = model(**inputs)
            backend.synchronize(device)
            elapsed = time.perf_counter() - started
            action = output["action"]
            if not isinstance(action, torch.Tensor) or action.shape != (1, 32, 7):
                raise ValueError(f"Unexpected action output: {type(action)}, shape={getattr(action, 'shape', None)}")
            if not torch.isfinite(action).all().item():
                raise ValueError("Action output contains non-finite values")
            phase = "warmup" if iteration == 0 else "steady-state"
            peak_gib = backend.max_memory_allocated(device) / 1024 ** 3
            print(f"Iteration {iteration + 1}/{args.iterations} ({phase}): action shape {tuple(action.shape)}, all finite; "
                f"{elapsed:.2f} s; peak allocated {peak_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()