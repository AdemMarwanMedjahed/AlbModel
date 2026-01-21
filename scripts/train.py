import subprocess
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    yolov5_dir = root / "yolov5"
    if not yolov5_dir.exists():
        raise FileNotFoundError(
            "YOLOv5 repository not found. Clone it into ./yolov5 or run training from your YOLOv5 folder."
        )

    train_script = yolov5_dir / "train.py"
    if not train_script.exists():
        raise FileNotFoundError("train.py not found inside ./yolov5")

    command = [
        "python",
        str(train_script),
        "--img",
        "640",
        "--batch",
        "16",
        "--epochs",
        "80",
        "--data",
        str(root / "albion.yaml"),
        "--weights",
        "yolov5s.pt",
    ]
    print("[INFO] Running:", " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
