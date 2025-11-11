#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: gesture_classifier.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Rule-based classifier that maps hand features (primarily finger count) to
high-level gesture labels.

Usage:
from hand_gesture_recognition.gesture_classifier import GestureClassifier

Notes:
- Designed to work without any external dataset for simple demo gestures.
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

from .hand_segmenter import HandFeatures


@dataclass(slots=True)
class GesturePrediction:
    """Container for a predicted gesture label and optional metadata."""

    label: str
    confidence: float
    finger_count: int


class GestureClassifier:
    """Simple rule-based classifier using finger count."""

    def predict(self, features: HandFeatures) -> GesturePrediction:
        """Predict a gesture label from extracted hand features."""

        fingers = features.finger_count

        if fingers <= 0:
            label = "FIST"
            confidence = 0.9
        elif fingers == 1:
            label = "POINT"
            confidence = 0.9
        elif fingers == 2:
            label = "PEACE"
            confidence = 0.9
        elif fingers == 3:
            label = "THREE"
            confidence = 0.85
        elif fingers == 4:
            label = "FOUR"
            confidence = 0.8
        else:
            label = "OPEN_HAND"
            confidence = 0.95

        return GesturePrediction(label=label, confidence=confidence, finger_count=fingers)
