"""Background-weighted Mean Shift with HS appearance and grayscale fallback.

The window stays fixed-size and is moved with cv2.meanShift, not CamShift.
All appearance statistics come from the initialization image, never GT.
"""
import cv2
import numpy as np


class HistogramAppearanceTracker:
    PARAMS = dict(hs_bins=[30, 32], gray_bins=32, min_saturation=40,
                  min_value=20, min_color_fraction=0.1, background_margin_fraction=0.25,
                  blur_size=5, iterations=10, epsilon=1)

    def __init__(self, frame, box):
        self.window = tuple(map(int, box))
        x, y, w, h = self.window
        height, width = frame.shape[:2]
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > width or y+h > height:
            raise ValueError("Initial box is outside the image")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        color_mask = cv2.inRange(hsv, (0, 40, 20), (179, 255, 255))
        fraction = np.count_nonzero(color_mask[y:y+h, x:x+w]) / (w*h)
        self.mode = "HS" if fraction >= self.PARAMS["min_color_fraction"] else "GRAY"
        image = hsv if self.mode == "HS" else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.channels = [0, 1] if self.mode == "HS" else [0]
        self.bins = [30, 32] if self.mode == "HS" else [32]
        self.ranges = [0, 180, 0, 256] if self.mode == "HS" else [0, 256]
        foreground = np.zeros((height, width), np.uint8)
        foreground[y:y+h, x:x+w] = 255
        margin = max(8, round(max(w, h) * 0.25))
        background = np.zeros_like(foreground)
        background[max(0,y-margin):min(height,y+h+margin), max(0,x-margin):min(width,x+w+margin)] = 255
        background[y:y+h, x:x+w] = 0
        if self.mode == "HS":
            foreground = cv2.bitwise_and(foreground, color_mask)
            background = cv2.bitwise_and(background, color_mask)
        target = cv2.calcHist([image], self.channels, foreground, self.bins, self.ranges)
        surround = cv2.calcHist([image], self.channels, background, self.bins, self.ranges)
        self.active = bool(target.sum() > 0)
        target /= max(float(target.sum()), 1.0)
        surround /= max(float(surround.sum()), 1.0)
        # Suppress colors shared with the local background while preserving
        # target frequency so rare histogram bins do not dominate the search.
        weighted = target * target / (target + surround + 1e-6)
        self.histogram = (weighted * (255.0 / max(float(weighted.max()), 1e-6))).astype(np.float32)
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

    def update(self, frame):
        if not self.active:
            return None
        if self.mode == "HS":
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(image, (0, 40, 20), (179, 255, 255))
        else:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mask = None
        probability = cv2.calcBackProject([image], self.channels, self.histogram, self.ranges, 1)
        if mask is not None:
            probability = cv2.bitwise_and(probability, mask)
        probability = cv2.GaussianBlur(probability, (5, 5), 0)
        _, candidate = cv2.meanShift(probability, self.window, self.criteria)
        x, y, w, h = candidate
        if not np.any(probability[y:y+h, x:x+w]):
            self.active = False
            return None
        self.window = tuple(map(int, candidate))
        return self.window
