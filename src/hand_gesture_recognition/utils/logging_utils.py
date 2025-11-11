#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: logging_utils.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Helper functions to configure and obtain loggers with a consistent format.

Usage:
from hand_gesture_recognition.utils.logging_utils import configure_logging, get_logger

Notes:
- Keeps logging configuration centralized and reusable.
=========================================================================================================
"""

from __future__ import annotations

import logging
from typing import Optional


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a simple, concise format.

    Parameters
    ----------
    level:
        Logging level to use for the root logger.
    """

    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a logger instance with the given name.

    Parameters
    ----------
    name:
        Name of the logger. If ``None``, the root logger is returned.
    """

    return logging.getLogger(name)
