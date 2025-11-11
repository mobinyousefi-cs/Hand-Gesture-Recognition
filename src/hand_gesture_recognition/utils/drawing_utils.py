#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: drawing_utils.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Utility functions for drawing annotations on video frames.

Usage:
from hand_gesture_recognition.utils.drawing_utils import draw_roi, draw_gesture_label

Notes:
- All drawing logic is isolated here to keep the main loop clean.
=========================================================================================================
"""

from __future__ import annotations

from typing import Iterable, Tuple

import cv2
import numpy as np


def draw_roi(frame: np.ndarray, top_left: Tuple[int, int], bottom_right: Tuple[int, int]) -> None:
    """Draw the rectangular ROI on the frame in-place."""

    cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)


def draw_gesture_label(frame: np.ndarray, label: str) -> None:
    """Overlay the predicted gesture label on the frame."""

    cv2.putText(
        frame,
        f"Gesture: {label}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )


def draw_finger_count(frame: np.ndarray, count: int) -> None:
    """Overlay the detected finger count on the frame."""

    cv2.putText(
        frame,
        f"Fingers: {count}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2,
    )


def draw_instructions(frame: np.ndarray) -> None:
    """Draw keyboard usage instructions on the frame."""

    lines = [
        "[q] quit",
        "[b] capture/reset background",
        "Keep hand inside the green box",
    ]
    y = frame.shape[0] - 60
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        y += 18


def draw_contours(
    frame: np.ndarray,
    contour: np.ndarray | None,
    hull: np.ndarray | None,
    finger_tips: Iterable[Tuple[int, int]] | None,
) -> None:
    """Draw hand contour, convex hull and fingertip keypoints if available."""

    if contour is not None:
        cv2.drawContours(frame, [contour], -1, (255, 0, 0), 2)
    if hull is not None:
        cv2.drawContours(frame, [hull], -1, (0, 0, 255), 2)
    if finger_tips:
        for (x, y) in finger_tips:
            cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)
