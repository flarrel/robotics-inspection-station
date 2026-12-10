"""Generate labeled frames for a simulated assembly tray camera."""

import csv
from pathlib import Path

import cv2
import numpy as np

LABELS = ("complete", "missing clip", "shifted cap")
SIZE = 96


def render(group, sample, label):
    rng = np.random.default_rng(np.random.SeedSequence([group, sample, label]))
    setup = np.random.default_rng(group)
    lighting = ("normal", "dim", "blurred")[group % 3]
    surface = 45 + int(setup.integers(0, 30))
    frame = np.full((SIZE, SIZE, 3), surface // 2, dtype=np.uint8)
    cv2.rectangle(frame, (10, 15), (85, 80), (surface, surface + 10, surface + 5), -1)
    cv2.rectangle(frame, (11, 16), (84, 79), (105, 110, 110), 1)
    cv2.circle(frame, (63, 47), 13, (120, 125, 125), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (22, 35), (41, 58), (120, 125, 125), 1)
    if label != 1:
        cv2.line(frame, (26, 40), (26, 54), (175, 177, 186), 4, cv2.LINE_AA)
        cv2.line(frame, (26, 53), (37, 53), (175, 177, 186), 4, cv2.LINE_AA)
        cv2.line(frame, (37, 40), (37, 54), (175, 177, 186), 4, cv2.LINE_AA)
    shift = int(rng.integers(11, 17)) if label == 2 else int(rng.integers(-2, 3))
    center = (63 + shift, 47 + int(rng.integers(-3, 4)))
    cv2.circle(frame, center, 9, (105, 172, 220), -1, cv2.LINE_AA)
    cv2.circle(frame, center, 5, (75, 124, 162), 1, cv2.LINE_AA)
    transform = cv2.getRotationMatrix2D((48, 48), rng.uniform(-9, 9), rng.uniform(.92, 1.05))
    transform[:, 2] += rng.uniform(-4, 4, 2)
    frame = cv2.warpAffine(frame, transform, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
    if lighting == "blurred":
        frame = cv2.GaussianBlur(frame, (5, 5), 1.1)
    exposure = rng.uniform(.48, .7) if lighting == "dim" else rng.uniform(.85, 1.18)
    shadow = np.linspace(rng.uniform(.8, 1.1), rng.uniform(.8, 1.1), SIZE)[None, :, None]
    frame = np.clip(frame * exposure * shadow + rng.normal(0, 4, frame.shape), 0, 255)
    return frame.astype(np.uint8), lighting


def split_for(group):
    return ("test", "validation").__getitem__(group % 10) if group % 10 < 2 else "train"


def capture(root: Path):
    frames = root / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    with (root / "captures.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("file", "group", "split", "condition", "label"))
        for group in range(60):
            for label in range(len(LABELS)):
                for sample in range(8):
                    frame, condition = render(group, sample, label)
                    name = f"{group:02d}-{label}-{sample}.png"
                    if not cv2.imwrite(str(frames / name), frame):
                        raise OSError(f"Unable to write {name}")
                    writer.writerow((name, group, split_for(group), condition, label))
