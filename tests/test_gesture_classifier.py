#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: test_gesture_classifier.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Unit tests for the rule-based GestureClassifier.

Usage:
pytest tests/test_gesture_classifier.py

Notes:
- Tests only the mapping from finger counts to labels.
=========================================================================================================
"""

from __future__ import annotations

from hand_gesture_recognition.gesture_classifier import GestureClassifier
from hand_gesture_recognition.hand_segmenter import HandFeatures


def _features_with_fingers(fingers: int) -> HandFeatures:
    """Helper to build a minimal HandFeatures instance with a given finger count."""

    return HandFeatures(
        contour=None,
        hull=None,
        finger_tips=[],
        finger_count=fingers,
        contour_area=5000.0,
    )


def test_classifier_mapping() -> None:
    """GestureClassifier should map finger counts to expected labels."""

    clf = GestureClassifier()

    assert clf.predict(_features_with_fingers(0)).label == "FIST"
    assert clf.predict(_features_with_fingers(1)).label == "POINT"
    assert clf.predict(_features_with_fingers(2)).label == "PEACE"
    assert clf.predict(_features_with_fingers(3)).label == "THREE"
    assert clf.predict(_features_with_fingers(4)).label == "FOUR"
    assert clf.predict(_features_with_fingers(5)).label == "OPEN_HAND"
