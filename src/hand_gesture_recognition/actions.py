#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: actions.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Maps high-level gesture labels to side effects (actions), such as printing
messages or triggering hooks.

Usage:
from hand_gesture_recognition.actions import ActionDispatcher, create_default_dispatcher

Notes:
- Kept intentionally simple and side-effect light for portability.
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict

from .gesture_classifier import GesturePrediction
from .utils.logging_utils import get_logger

logger = get_logger(__name__)


ActionFn = Callable[[GesturePrediction], None]


@dataclass
class ActionDispatcher:
    """Dispatches gesture predictions to registered action callbacks."""

    _handlers: Dict[str, ActionFn] = field(default_factory=dict)

    def register(self, label: str, handler: ActionFn) -> None:
        """Register an action callback for a specific gesture label."""

        self._handlers[label.upper()] = handler

    def dispatch(self, prediction: GesturePrediction) -> None:
        """Dispatch a prediction to the appropriate registered handler, if any."""

        label = prediction.label.upper()
        handler = self._handlers.get(label)
        if handler is not None:
            handler(prediction)
        else:
            # default behaviour: just log for debugging
            logger.debug("No action registered for gesture: %s", prediction.label)


def create_default_dispatcher() -> ActionDispatcher:
    """Create a dispatcher with default logging-only handlers."""

    dispatcher = ActionDispatcher()

    def _print_action(pred: GesturePrediction) -> None:
        logger.info(
            "Gesture detected: %s (fingers=%d, conf=%.2f)",
            pred.label,
            pred.finger_count,
            pred.confidence,
        )

    for label in ["FIST", "POINT", "PEACE", "THREE", "FOUR", "OPEN_HAND"]:
        dispatcher.register(label, _print_action)

    return dispatcher
