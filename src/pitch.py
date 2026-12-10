"""Pitch geometry (FIFA standard 120 x 70 m, in centimetres) and top-down radar drawing."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass(frozen=True)
class PitchConfig:
    width: int = 7000           # touchline to touchline [cm]
    length: int = 12000         # goal line to goal line [cm]
    penalty_box_width: int = 4100
    penalty_box_length: int = 2015
    goal_box_width: int = 1832
    goal_box_length: int = 550
    centre_circle_radius: int = 915
    penalty_spot_distance: int = 1100
    goal_width: int = 732

    @property
    def vertices(self) -> np.ndarray:
        """32 pitch landmarks, in the same order as the keypoints predicted by the pose model."""
        W, L = self.width, self.length
        pbw, pbl = self.penalty_box_width, self.penalty_box_length
        gbw, gbl = self.goal_box_width, self.goal_box_length
        r, ps = self.centre_circle_radius, self.penalty_spot_distance
        pts = [
            (0, 0), (0, (W - pbw) / 2), (0, (W - gbw) / 2), (0, (W + gbw) / 2), (0, (W + pbw) / 2), (0, W),
            (gbl, (W - gbw) / 2), (gbl, (W + gbw) / 2),
            (ps, W / 2),
            (pbl, (W - pbw) / 2), (pbl, (W - gbw) / 2), (pbl, (W + gbw) / 2), (pbl, (W + pbw) / 2),
            (L / 2, 0), (L / 2, W / 2 - r), (L / 2, W / 2 + r), (L / 2, W),
            (L - pbl, (W - pbw) / 2), (L - pbl, (W - gbw) / 2), (L - pbl, (W + gbw) / 2), (L - pbl, (W + pbw) / 2),
            (L - ps, W / 2),
            (L - gbl, (W - gbw) / 2), (L - gbl, (W + gbw) / 2),
            (L, 0), (L, (W - pbw) / 2), (L, (W - gbw) / 2), (L, (W + gbw) / 2), (L, (W + pbw) / 2), (L, W),
            (L / 2 - r, W / 2), (L / 2 + r, W / 2),
        ]
        return np.array(pts, dtype=np.float32)


PITCH = PitchConfig()


class Radar:
    """Draws a stylised top-down pitch and maps pitch coordinates (cm) to radar pixels."""

    def __init__(self, scale: float = 0.05, padding: int = 22,
                 grass=(38, 33, 29), stripe=(44, 39, 34), line=(215, 220, 225)):
        self.scale, self.padding = scale, padding
        self.grass, self.stripe, self.line = grass, stripe, line
        self.w = int(PITCH.length * scale) + 2 * padding
        self.h = int(PITCH.width * scale) + 2 * padding

    def to_px(self, xy_cm: np.ndarray) -> np.ndarray:
        return np.asarray(xy_cm, dtype=np.float32) * self.scale + self.padding

    @lru_cache(maxsize=1)
    def base(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), self.grass, np.uint8)
        # mowing stripes
        n = 12
        for i in range(0, n, 2):
            x0 = self.padding + int(i * PITCH.length * self.scale / n)
            x1 = self.padding + int((i + 1) * PITCH.length * self.scale / n)
            cv2.rectangle(img, (x0, self.padding), (x1, self.h - self.padding), self.stripe, -1)

        P, s, c, t = PITCH, self.scale, self.line, 2
        px = lambda x, y: (int(x * s + self.padding), int(y * s + self.padding))  # noqa: E731
        L, W = P.length, P.width
        cv2.rectangle(img, px(0, 0), px(L, W), c, t, cv2.LINE_AA)
        cv2.line(img, px(L / 2, 0), px(L / 2, W), c, t, cv2.LINE_AA)
        cv2.circle(img, px(L / 2, W / 2), int(P.centre_circle_radius * s), c, t, cv2.LINE_AA)
        cv2.circle(img, px(L / 2, W / 2), 3, c, -1, cv2.LINE_AA)
        for side in (0, 1):
            f = (lambda x: x) if side == 0 else (lambda x: L - x)  # noqa: E731
            cv2.rectangle(img, px(f(0), (W - P.penalty_box_width) / 2),
                          px(f(P.penalty_box_length), (W + P.penalty_box_width) / 2), c, t, cv2.LINE_AA)
            cv2.rectangle(img, px(f(0), (W - P.goal_box_width) / 2),
                          px(f(P.goal_box_length), (W + P.goal_box_width) / 2), c, t, cv2.LINE_AA)
            cv2.circle(img, px(f(P.penalty_spot_distance), W / 2), 3, c, -1, cv2.LINE_AA)
            # penalty arc: part of a 9.15 m circle around the spot that lies outside the box
            ang = np.degrees(np.arccos((P.penalty_box_length - P.penalty_spot_distance) / P.centre_circle_radius))
            start = -ang if side == 0 else 180 - ang
            cv2.ellipse(img, px(f(P.penalty_spot_distance), W / 2),
                        (int(P.centre_circle_radius * s),) * 2, 0, start, start + 2 * ang, c, t, cv2.LINE_AA)
            # goal frame
            depth = 180
            cv2.rectangle(img, px(f(0), (W - P.goal_width) / 2),
                          px(f(-depth), (W + P.goal_width) / 2), c, t, cv2.LINE_AA)
        return img
