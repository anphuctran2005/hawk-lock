"""Export YOLOv8n (80-class COCO) to ONNX for HawkLock PC CLI and Android APK.

Usage:
    uv run --python 3.12 --with ultralytics --with onnx python scripts/export_yolov8n.py
"""

from pathlib import Path
import shutil
import tempfile

from ultralytics import YOLO


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pc_out = repo_root / "models" / "yolov8n.onnx"
    android_assets_out = (
        repo_root / "android_app" / "app" / "src" / "main" / "assets" / "models" / "yolov8n.onnx"
    )
    pc_out.parent.mkdir(parents=True, exist_ok=True)
    android_assets_out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        model = YOLO(str(tmp / "yolov8n.pt"))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=640,
                opset=12,
                dynamic=False,
                simplify=False,
            )
        )
        shutil.copy2(exported, pc_out)
        shutil.copy2(exported, android_assets_out)

    print(f"Exported ONNX model:")
    print(f"  PC      : {pc_out} ({pc_out.stat().st_size:,} bytes)")
    print(f"  Android : {android_assets_out} ({android_assets_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
