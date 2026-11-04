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
