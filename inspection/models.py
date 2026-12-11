"""Shared preprocessing and inference for the lab and station."""

import re

import cv2
import numpy as np
import torch
from torch import nn

from inspection.language import ambiguous


def image_input(frame):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a readable color frame")
    h, w = frame.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    crop = frame[y:y + side, x:x + side]
    return cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def image_features(image):
    pixels = np.uint8(image * 255)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    colors = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    return np.hstack((hog.compute(gray).ravel(), colors.ravel()))


def tokens(text):
    words = re.findall(r"\w+", text.casefold())
    return [*words, *(f"#{word[:4]}" for word in words if len(word) >= 4)]


def text_features(texts, vocabulary):
    matrix = np.zeros((len(texts), len(vocabulary)), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in tokens(text):
            if token in vocabulary:
                matrix[row, vocabulary[token]] = 1
    return matrix


def intent_network(width, output_size):
    return nn.Sequential(nn.Linear(width, 24), nn.ReLU(), nn.Linear(24, output_size))


def decide_intent(texts, scores, intents, cutoff):
    return [
        intents[int(row.argmax())] if text.strip() and not ambiguous(text) and row.max() >= cutoff
        else "unknown"
        for text, row in zip(texts, scores, strict=True)
    ]


def route(label, confidence, cutoff):
    if not np.isfinite(confidence) or confidence < cutoff:
        return "review"
    return "accept" if label == 0 else "reject"
