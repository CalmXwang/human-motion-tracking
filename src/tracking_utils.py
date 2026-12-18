"""Geometry utilities for image-only tracking."""
import numpy as np


def clip_box(box, shape):
    height, width = shape[:2]
    x, y, w, h = map(float, box)
    w, h = min(width, max(4, w)), min(height, max(4, h))
    x, y = np.clip(x, 0, width-w), np.clip(y, 0, height-h)
    return tuple(map(int, np.rint((x,y,w,h))))
