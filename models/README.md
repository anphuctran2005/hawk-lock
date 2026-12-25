# Local ONNX Models

Place your open-vocabulary YOLO-World `.onnx` model file in this directory (for example, `models/yolo_world_v2_s.onnx`).

- Model binaries (`*.onnx`, `*.ort`, `*.bin`, `*.pt`) are ignored by Git via `.gitignore`.
- If no `.onnx` file is present at runtime, `rust_core` gracefully falls back to deterministic **Mock Mode** without panicking so the PC CLI and Android pipeline can still be verified end-to-end.
