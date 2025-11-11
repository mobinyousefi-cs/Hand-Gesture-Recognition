#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: video_stream.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Abstraction over cv2.VideoCapture for cleaner webcam/video handling.

Usage:
from hand_gesture_recognition.video_stream import VideoStream

Notes:
- Ensures resources are released via context manager protocol.
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2

from .utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class VideoStream:
    """Simple wrapper around OpenCV's VideoCapture.

    Supports both camera indices and video file paths.
    """

    source: int | str = 0
    _capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the underlying video capture device or file."""

        logger.info("Opening video stream: %s", self.source)
        self._capture = cv2.VideoCapture(self.source)
        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source}")

    def read(self):  # type: ignore[override]
        """Read a single frame from the stream.

        Returns
        -------
        (ret, frame):
            - ret: ``True`` if a frame was read successfully.
            - frame: the image array, or ``None`` on failure.
        """

        if self._capture is None:
            raise RuntimeError("Video stream is not opened")
        ret, frame = self._capture.read()
        if not ret:
            return False, None
        return ret, frame

    def release(self) -> None:
        """Release the underlying video capture resource."""

        if self._capture is not None:
            logger.info("Releasing video stream")
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "VideoStream":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[override]
        self.release()
