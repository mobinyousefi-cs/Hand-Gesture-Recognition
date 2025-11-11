#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Hand Gesture Recognition
File: app.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-11
Updated: 2025-11-11
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Command-line entry point for running real-time hand gesture recognition using a
webcam or video file source.

Usage:
python -m hand_gesture_recognition.app
hand-gesture-recognition --camera-index 0
hand-gesture-recognition --video path/to/video.mp4

Notes:
- Press 'q' to quit.
- Press 'b' to (re)capture the background model.
=========================================================================================================
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Tuple

import cv2
import numpy as np

from .actions import create_default_dispatcher
from .background_subtractor import BackgroundSubtractor
from .config import AppConfig, DEFAULT_CONFIG
from .gesture_classifier import GestureClassifier
from .hand_segmenter import extract_hand_features
from .utils.drawing_utils import (
    draw_contours,
    draw_finger_count,
    draw_gesture_label,
    draw_instructions,
    draw_roi,
)
from .utils.logging_utils import configure_logging, get_logger
from .video_stream import VideoStream

logger = get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Real-time hand gesture recognition")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirroring of the webcam feed")
    parser.add_argument("--video", type=str, default="", help="Optional path to a video file source")
    return parser.parse_args()


def _extract_roi(frame: np.ndarray, top_left: Tuple[int, int], bottom_right: Tuple[int, int]) -> np.ndarray:
    """Slice the region of interest from the frame."""

    x1, y1 = top_left
    x2, y2 = bottom_right
    return frame[y1:y2, x1:x2]


def run_app(config: AppConfig) -> None:
    """Run the main gesture recognition loop using the given configuration."""

    configure_logging()

    if config.use_video and config.video_path:
        source: int | str = config.video_path
    else:
        source = config.camera_index

    bg_subtractor = BackgroundSubtractor(config.background)
    classifier = GestureClassifier()
    dispatcher = create_default_dispatcher()

    with VideoStream(source=source) as stream:
        logger.info("Starting capture loop")
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                logger.info("End of stream or read error, exiting loop")
                break

            if config.mirror and not config.use_video:
                # Mirroring is typically only desired for live webcam feeds
                frame = cv2.flip(frame, 1)

            roi_top_left = config.roi.top_left
            roi_bottom_right = config.roi.bottom_right

            roi = _extract_roi(frame, roi_top_left, roi_bottom_right)
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (7, 7), 0)

            mask = bg_subtractor.get_foreground_mask(gray)
            hand_features = None

            if mask is not None:
                hand_features = extract_hand_features(mask, config.background)

            if hand_features is not None and hand_features.contour is not None:
                prediction = classifier.predict(hand_features)
                dispatcher.dispatch(prediction)

                # Visualization
                draw_gesture_label(frame, prediction.label)
                draw_finger_count(frame, prediction.finger_count)
                draw_contours(
                    frame,
                    hand_features.contour if config.visualization.show_contour else None,
                    hand_features.hull if config.visualization.show_hull else None,
                    hand_features.finger_tips if config.visualization.show_finger_tips else None,
                )
            else:
                draw_gesture_label(frame, "NO_HAND")
                draw_finger_count(frame, 0)

            if config.visualization.show_roi:
                draw_roi(frame, roi_top_left, roi_bottom_right)

            draw_instructions(frame)

            cv2.imshow(config.window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("'q' pressed, exiting")
                break
            if key == ord("b"):
                logger.info("Resetting background model")
                bg_subtractor.reset()
                bg_subtractor.update(gray)

    cv2.destroyAllWindows()


def main() -> None:
    """Entrypoint for the ``hand-gesture-recognition`` console script."""

    args = _parse_args()

    config = replace(
        DEFAULT_CONFIG,
        camera_index=args.camera_index,
        mirror=not args.no_mirror,
    )

    if args.video:
        config = replace(
            config,
            use_video=True,
            video_path=args.video,
        )

    run_app(config)


if __name__ == "__main__":
    main()
