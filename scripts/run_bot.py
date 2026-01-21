import json
import time
from pathlib import Path

import cv2
import keyboard
import mss
import numpy as np
import pandas as pd
import pyautogui
import torch

from utils import FPSCounter, compute_fps, draw_detections, is_duplicate_click, pick_target, screen_coords


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required_keys = ["monitor", "confidence_threshold", "click_cooldown_s", "target_strategy", "display"]
    for key in required_keys:
        if key not in config:
            raise KeyError(f"Missing required config key: {key}")

    return config


def load_model(weights_path: Path):
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model = torch.hub.load("ultralytics/yolov5", "custom", path=str(weights_path), force_reload=False)
    model.conf = 0.0
    return model


def filter_detections(df: pd.DataFrame, confidence: float, allowed_classes: list[str]) -> pd.DataFrame:
    if df.empty:
        return df

    filtered = df[df["confidence"] >= confidence]
    if allowed_classes:
        filtered = filtered[filtered["name"].isin(allowed_classes)]
    return filtered


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config.json")
    weights_path = root / config.get("weights_path", "weights/best.pt")

    model = load_model(weights_path)
    monitor = config["monitor"]

    pyautogui.FAILSAFE = True

    target_strategy = config.get("target_strategy", "highest_confidence")
    confidence_threshold = float(config.get("confidence_threshold", 0.4))
    click_cooldown = float(config.get("click_cooldown_s", 0.5))
    duplicate_radius = float(config.get("duplicate_click_radius", 10))
    display = bool(config.get("display", True))
    max_fps = int(config.get("max_fps", 30))
    allowed_classes = config.get("allowed_classes", [])

    fps_counter = FPSCounter()
    last_click_time = 0.0
    last_click_pos = None
    enabled = True

    print("[INFO] Albion Resource Scanner started.")
    print("[INFO] Press F8 to toggle, 'q' to quit.")

    with mss.mss() as sct:
        while True:
            loop_start = time.time()

            if keyboard.is_pressed("q"):
                print("[INFO] Quit requested.")
                break

            if keyboard.is_pressed("f8"):
                enabled = not enabled
                state = "enabled" if enabled else "disabled"
                print(f"[INFO] Bot {state}.")
                time.sleep(0.4)

            frame = np.array(sct.grab(monitor))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            inference_start = time.time()
            results = model(frame_rgb, size=640)
            inference_ms = (time.time() - inference_start) * 1000

            detections = results.pandas().xyxy[0]
            detections = filter_detections(detections, confidence_threshold, allowed_classes)

            if enabled and not detections.empty:
                target = pick_target(detections, target_strategy, monitor)
                if target is not None:
                    cx = (target["xmin"] + target["xmax"]) / 2
                    cy = (target["ymin"] + target["ymax"]) / 2
                    screen_x, screen_y = screen_coords(cx, cy, monitor)

                    now = time.time()
                    if now - last_click_time >= click_cooldown:
                        if not is_duplicate_click(last_click_pos, (screen_x, screen_y), duplicate_radius):
                            pyautogui.moveTo(screen_x, screen_y, duration=0.02)
                            pyautogui.click()
                            last_click_time = now
                            last_click_pos = (screen_x, screen_y)
                            print(
                                f"[INFO] Clicked {target['name']} @ ({screen_x}, {screen_y}) "
                                f"conf={target['confidence']:.2f}"
                            )

            fps = compute_fps(fps_counter)
            if display:
                debug_frame = draw_detections(frame_bgr, detections, fps, inference_ms)
                cv2.imshow("Albion Resource Scanner", debug_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Quit requested via window.")
                    break

            sleep_time = max(0.0, (1 / max_fps) - (time.time() - loop_start))
            if sleep_time > 0:
                time.sleep(sleep_time)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
