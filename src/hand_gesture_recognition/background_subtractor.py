#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: background_subtractor.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Running-average background model used to segment the hand from the background.

Usage:
from hand_gesture_recognition.background_subtractor import BackgroundSubtractor

Notes:
- Assumes a static background and a moving hand in the ROI.
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import BackgroundConfig


@dataclass
class BackgroundSubtractor:
    """Background model based on OpenCV's accumulateWeighted."""

    config: BackgroundConfig
    _background: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset the internal background model."""

        self._background = None

    def update(self, gray_frame: np.ndarray) -> None:
        """Update the background using the provided grayscale frame."""

        if self._background is None:
            self._background = gray_frame.astype("float")
            return
        cv2.accumulateWeighted(gray_frame, self._background, self.config.alpha)

    def get_foreground_mask(self, gray_frame: np.ndarray) -> Optional[np.ndarray]:
        """Compute a binary mask representing the moving foreground (hand).

        Returns ``None`` if the background has not been initialized yet.
        """

        if self._background is None:
            return None

        background_uint8 = cv2.convertScaleAbs(self._background)
        diff = cv2.absdiff(gray_frame, background_uint8)
        _, thresh = cv2.threshold(
            diff,
            self.config.threshold,
            255,
            cv2.THRESH_BINARY,
        )

        # Optional: small morphological operations for noise removal
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

        return thresh
