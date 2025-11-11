#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Application-wide configuration dataclasses and default values.

Usage:
from hand_gesture_recognition.config import AppConfig, DEFAULT_CONFIG

Notes:
- Centralizes all tunable hyperparameters for the pipeline.
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(slots=True)
class ROIConfig:
    """Configuration for the region of interest (ROI) containing the hand."""

    top_left: Tuple[int, int] = (350, 50)
    bottom_right: Tuple[int, int] = (650, 350)


@dataclass(slots=True)
class BackgroundConfig:
    """Configuration for background modelling and foreground extraction."""

    alpha: float = 0.5  # running average factor
    threshold: int = 25  # binary segmentation threshold
    min_contour_area: float = 3000.0  # min area for a valid hand contour


@dataclass(slots=True)
class VisualizationConfig:
    """Configuration for how information is drawn on frames."""

    show_roi: bool = True
    show_contour: bool = True
    show_hull: bool = True
    show_finger_tips: bool = True


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration."""

    camera_index: int = 0
    mirror: bool = True
    use_video: bool = False
    video_path: str | None = None
    roi: ROIConfig = field(default_factory=ROIConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    window_name: str = "Hand Gesture Recognition"


DEFAULT_CONFIG = AppConfig()
