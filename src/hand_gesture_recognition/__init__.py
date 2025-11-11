#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: __init__.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Package initialization for the hand_gesture_recognition project.

Usage:
Import this package to access gesture recognition components.

Notes:
- Exposes the main high-level interfaces for easier imports.
=========================================================================================================
"""

from __future__ import annotations

from .config import AppConfig
from .gesture_classifier import GestureClassifier
from .app import run_app

__all__ = ["AppConfig", "GestureClassifier", "run_app"]

__version__ = "0.1.0"
