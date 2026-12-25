"""Export YOLOv8s-OIV7 (600 OpenImages V7 classes) to ONNX + labels file
for HawkLock PC CLI and Android APK.

Usage:
    uv run --python 3.12 --with ultralytics --with onnx python scripts/export_yolov8s_oiv7.py
"""

from pathlib import Path
import shutil
import tempfile

from ultralytics import YOLO


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pc_dir = repo_root / "models"
    android_dir = repo_root / "android_app" / "app" / "src" / "main" / "assets" / "models"
    pc_dir.mkdir(parents=True, exist_ok=True)
    android_dir.mkdir(parents=True, exist_ok=True)

    pc_onnx = pc_dir / "yolov8s_oiv7.onnx"
    pc_labels = pc_dir / "oiv7_labels.txt"
    android_onnx = android_dir / "yolov8s_oiv7.onnx"
    android_labels = android_dir / "oiv7_labels.txt"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        model = YOLO(str(tmp / "yolov8s-oiv7.pt"))

        # Save ordered 600-class label table (one lowercase label per line).
        names = model.names
        ordered = [str(names[i]).strip().lower() for i in range(len(names))]
        pc_labels.write_text("\n".join(ordered) + "\n", encoding="utf-8")
        shutil.copy2(pc_labels, android_labels)

        exported = Path(
            model.export(
                format="onnx",
                imgsz=640,
                opset=12,
                dynamic=False,
                simplify=False,
            )
        )
        shutil.copy2(exported, pc_onnx)
        shutil.copy2(exported, android_onnx)

    # Remove older 80-class yolov8n.onnx from Android assets to avoid duplicating detector weights in APK.
    old_android_yolo = android_dir / "yolov8n.onnx"
    if old_android_yolo.exists():
        old_android_yolo.unlink()

    print(f"Exported YOLOv8s-OIV7 ({len(ordered)} classes):")
    print(f"  PC ONNX      : {pc_onnx} ({pc_onnx.stat().st_size / 1e6:.2f} MB)")
    print(f"  PC Labels    : {pc_labels} ({len(ordered)} lines)")
    print(f"  Android ONNX : {android_onnx} ({android_onnx.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
