from __future__ import annotations

import math
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


class FPSCounter:
    def __init__(self, max_samples: int = 30) -> None:
        self.max_samples = max_samples
        self.timestamps: Deque[float] = deque(maxlen=max_samples)

    def update(self) -> float:
        now = time.time()
        self.timestamps.append(now)
        if len(self.timestamps) < 2:
            return 0.0
        duration = self.timestamps[-1] - self.timestamps[0]
        if duration <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / duration


def compute_fps(fps_counter: FPSCounter) -> float:
    return fps_counter.update()


def pick_target(
    df: pd.DataFrame,
    strategy: str,
    monitor: Dict[str, int],
) -> Optional[pd.Series]:
    if df.empty:
        return None

    df = df.copy()
    df["cx"] = (df["xmin"] + df["xmax"]) / 2
    df["cy"] = (df["ymin"] + df["ymax"]) / 2

    if strategy == "closest_to_center":
        center_x = monitor["width"] / 2
        center_y = monitor["height"] / 2
        df["distance"] = ((df["cx"] - center_x) ** 2 + (df["cy"] - center_y) ** 2) ** 0.5
        target = df.sort_values(["distance", "confidence"], ascending=[True, False]).iloc[0]
    else:
        target = df.sort_values("confidence", ascending=False).iloc[0]

    return target


def draw_detections(
    image: np.ndarray,
    df: pd.DataFrame,
    fps: float,
    inference_ms: float,
) -> np.ndarray:
    overlay = image.copy()

    for _, row in df.iterrows():
        x1, y1, x2, y2 = int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"])
        label = f"{row['name']} {row['confidence']:.2f}"
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(
            overlay,
            (int((x1 + x2) / 2), int((y1 + y2) / 2)),
            3,
            (0, 0, 255),
            -1,
        )
        cv2.putText(overlay, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.putText(
        overlay,
        f"FPS: {fps:.1f}  Inference: {inference_ms:.1f} ms",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
    )
    return overlay


def screen_coords(cx: float, cy: float, monitor: Dict[str, int]) -> Tuple[int, int]:
    x = int(monitor["left"] + cx)
    y = int(monitor["top"] + cy)
    return x, y


def is_duplicate_click(
    last_pos: Optional[Tuple[int, int]],
    current_pos: Tuple[int, int],
    radius: float,
) -> bool:
    if last_pos is None:
        return False
    return math.dist(last_pos, current_pos) <= radius
