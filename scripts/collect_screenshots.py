import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import keyboard
import mss
import numpy as np


def load_monitor(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if "monitor" not in config:
        raise KeyError("Missing 'monitor' section in config.json")

    return config["monitor"]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "dataset" / "images" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = root / "config.json"
    monitor = load_monitor(config_path)

    csv_path = output_dir / "index.csv"
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if csv_path.stat().st_size == 0:
        csv_writer.writerow(["timestamp", "filename"])

    print("[INFO] Screenshot collector started.")
    print("[INFO] Press 's' to save, 'q' to quit.")

    with mss.mss() as sct:
        last_capture = 0.0
        while True:
            if keyboard.is_pressed("q"):
                print("[INFO] Quit requested.")
                break

            now = time.time()
            if now - last_capture < 0.1:
                time.sleep(0.01)
                continue

            last_capture = now
            frame = np.array(sct.grab(monitor))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            cv2.imshow("Albion Screenshot Collector", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Quit requested via window.")
                break

            if keyboard.is_pressed("s"):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"albion_{timestamp}.jpg"
                filepath = output_dir / filename
                cv2.imwrite(str(filepath), frame_bgr)
                csv_writer.writerow([timestamp, filename])
                csv_file.flush()
                print(f"[INFO] Saved {filename}")
                time.sleep(0.2)

    csv_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
