#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: hand_segmenter.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Low-level image processing utilities for extracting the hand contour, convex hull
and fingertip candidates from a binary foreground mask.

Usage:
from hand_gesture_recognition.hand_segmenter import extract_hand_features, HandFeatures

Notes:
- Uses convexity defects to estimate finger count.
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import BackgroundConfig


@dataclass(slots=True)
class HandFeatures:
    """Computed features of a segmented hand region."""

    contour: Optional[np.ndarray]
    hull: Optional[np.ndarray]
    finger_tips: List[Tuple[int, int]]
    finger_count: int
    contour_area: float


def _largest_contour(
    mask: np.ndarray,
    min_area: float,
) -> Optional[np.ndarray]:
    """Return the largest contour above the given minimum area, if any."""

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < min_area:
        return None
    return contour


def _compute_convexity_defects(contour: np.ndarray):
    """Compute convex hull and convexity defects for a contour."""

    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None:
        return None, None
    defects = cv2.convityDefects(contour, hull_indices) if hull_indices is not None else None
    hull_points = cv2.convexHull(contour)
    return hull_points, defects


def _finger_tips_from_defects(
    contour: np.ndarray,
    defects,
    bbox_height: float,
) -> Tuple[List[Tuple[int, int]], int]:
    """Estimate fingertip points and approximate finger count from defects."""

    finger_tips: List[Tuple[int, int]] = []
    if defects is None:
        return finger_tips, 0

    for i in range(defects.shape[0]):
        s, e, f, depth = defects[i, 0]
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        a = np.linalg.norm(np.array(end) - np.array(start))
        b = np.linalg.norm(np.array(far) - np.array(start))
        c = np.linalg.norm(np.array(end) - np.array(far))

        if b * c == 0:
            continue

        # cosine rule
        angle = np.degrees(np.arccos((b**2 + c**2 - a**2) / (2 * b * c)))

        # Heuristics: consider only reasonably separated fingers
        if angle < 80 and depth > 0.05 * bbox_height * 256:
            finger_tips.append(start)

    # Finger count is usually tips + 1 (for the thumb) when any defects exist
    finger_count = 0
    if finger_tips:
        finger_count = min(len(finger_tips) + 1, 5)

    return finger_tips, finger_count


def extract_hand_features(mask: np.ndarray, config: BackgroundConfig) -> HandFeatures:
    """Extract contour, convex hull, fingertip candidates and finger count.

    Parameters
    ----------
    mask:
        Binary foreground mask where the hand is white on a black background.
    config:
        Background configuration for min contour area and thresholds.
    """

    contour = _largest_contour(mask, config.min_contour_area)
    if contour is None:
        return HandFeatures(None, None, [], 0, 0.0)

    hull, defects = _compute_convexity_defects(contour)
    x, y, w, h = cv2.boundingRect(contour)
    finger_tips, finger_count = _finger_tips_from_defects(contour, defects, h)
    area = cv2.contourArea(contour)

    return HandFeatures(contour, hull, finger_tips, finger_count, float(area))
