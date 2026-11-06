import argparse
import os
import sys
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
    parser = argparse.ArgumentParser(description="Run single-GPU WAM inference on synthetic LIBERO inputs.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "benchmarks/libero_plus/configs/libero_wam_infer_config.py")
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("KAIROS_MODEL_DIR", REPO_ROOT / "models")))
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("WAM_PRETRAINED_DIT"))
    parser.add_argument("--iterations", type=positive_int, default=3)
    parser.add_argument("--num-inference-steps", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this WAM configuration.")

    model_dir = args.model_dir.expanduser().resolve()
    checkpoint = args.checkpoint or model_dir / "Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus/kairos-4B-robot-LIBERO-plus.safetensors"
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"WAM checkpoint not found: {checkpoint}")
    os.environ["KAIROS_MODEL_DIR"] = str(model_dir)
    os.environ["WAM_PRETRAINED_DIT"] = str(checkpoint)

    config = Config.fromfile(str(args.config), lazy_import=False)
    model = build_model_pipeline(config.pipeline, device="cuda:0").eval()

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
            output = model(**inputs)
            action = output["action"]
            if not isinstance(action, torch.Tensor) or action.shape != (1, 32, 7):
                raise ValueError(f"Unexpected action output: {type(action)}, shape={getattr(action, 'shape', None)}")
            if not torch.isfinite(action).all().item():
                raise ValueError("Action output contains non-finite values")
            print(f"Iteration {iteration + 1}/{args.iterations}: action shape {tuple(action.shape)}, all finite", flush=True)


if __name__ == "__main__":
    main()