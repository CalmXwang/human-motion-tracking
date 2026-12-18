import csv
import math

import cv2
import numpy as np


# ==================== 配置 ====================

SEARCH_MARGIN = 80
MIN_KLT_POINTS = 8

LK_PARAMS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        30,
        0.01,
    ),
}

MEAN_SHIFT_CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    10,
    1,
)


# ==================== 评价函数 ====================

def calculate_iou(predicted, truth):
    px, py, pw, ph = predicted
    gx, gy, gw, gh = truth

    intersection_w = max(
        0, min(px + pw, gx + gw) - max(px, gx)
    )
    intersection_h = max(
        0, min(py + ph, gy + gh) - max(py, gy)
    )
    intersection = intersection_w * intersection_h
    union = pw * ph + gw * gh - intersection

    return intersection / union if union > 0 else 0.0


def calculate_center_error(predicted, truth):
    px, py, pw, ph = predicted
    gx, gy, gw, gh = truth

    return math.hypot(
        px + pw / 2 - gx - gw / 2,
        py + ph / 2 - gy - gh / 2,
    )


# ==================== 三个基础跟踪器 ====================

class KLTTracker:
    def __init__(self, frame, box):
        self.x, self.y, self.w, self.h = box
        self.previous_gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        mask = np.zeros_like(self.previous_gray)
        mask[
            self.y:self.y + self.h,
            self.x:self.x + self.w,
        ] = 255

        self.points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=7,
            mask=mask,
        )

        self.active = (
            self.points is not None
            and len(self.points) >= MIN_KLT_POINTS
        )

        if not self.active:
            print("Warning: KLT has too few initial feature points.")

    def update(self, frame):
        # 丢失后保持丢失，不使用 GT 重新初始化
        if not self.active:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            self.points,
            None,
            **LK_PARAMS,
        )

        if next_points is None or status is None:
            self.active = False
            return None

        old_points = self.points.reshape(-1, 2)
        new_points = next_points.reshape(-1, 2)

        valid = (
            (status.reshape(-1) == 1)
            & np.isfinite(old_points).all(axis=1)
            & np.isfinite(new_points).all(axis=1)
        )

        old_good = old_points[valid]
        new_good = new_points[valid]

        if len(new_good) < MIN_KLT_POINTS:
            self.active = False
            return None

        dx, dy = np.median(new_good - old_good, axis=0)
        self.x += int(round(float(dx)))
        self.y += int(round(float(dy)))

        self.previous_gray = gray
        self.points = new_good.reshape(-1, 1, 2).astype(
            np.float32
        )

        return self.x, self.y, self.w, self.h


class MeanShiftTracker:
    def __init__(self, frame, box):
        self.window = box
        x, y, w, h = box

        roi = frame[y:y + h, x:x + w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(
            hsv_roi,
            np.array((0, 60, 32), dtype=np.uint8),
            np.array((180, 255, 255), dtype=np.uint8),
        )

        self.histogram = cv2.calcHist(
            [hsv_roi], [0], mask, [180], [0, 180]
        )

        self.active = float(self.histogram.sum()) > 0

        if self.active:
            cv2.normalize(
                self.histogram,
                self.histogram,
                0,
                255,
                cv2.NORM_MINMAX,
            )
        else:
            print("Warning: Mean Shift initial histogram is empty.")

    def update(self, frame):
        if not self.active:
            return None

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        probability = cv2.calcBackProject(
            [hsv],
            [0],
            self.histogram,
            [0, 180],
            1,
        )

        _, self.window = cv2.meanShift(
            probability,
            self.window,
            MEAN_SHIFT_CRITERIA,
        )

        return tuple(int(value) for value in self.window)


class TemplateTracker:
    def __init__(self, frame, box):
        self.x, self.y, self.w, self.h = box

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.template = gray[
            self.y:self.y + self.h,
            self.x:self.x + self.w,
        ].copy()

        self.active = float(self.template.std()) > 0

        if not self.active:
            print("Warning: Initial template has no intensity variation.")

    def update(self, frame):
        if not self.active:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_h, frame_w = gray.shape

        left = max(0, self.x - SEARCH_MARGIN)
        top = max(0, self.y - SEARCH_MARGIN)
        right = min(
            frame_w, self.x + self.w + SEARCH_MARGIN
        )
        bottom = min(
            frame_h, self.y + self.h + SEARCH_MARGIN
        )

        search_area = gray[top:bottom, left:right]

        if (
            search_area.shape[0] < self.h
            or search_area.shape[1] < self.w
        ):
            self.active = False
            return None

        result = cv2.matchTemplate(
            search_area,
            self.template,
            cv2.TM_CCOEFF_NORMED,
        )

        _, score, _, location = cv2.minMaxLoc(result)

        if not math.isfinite(score):
            self.active = False
            return None

        self.x = left + location[0]
        self.y = top + location[1]

        return self.x, self.y, self.w, self.h


# ==================== 文件读取与保存 ====================

def load_ground_truth(path):
    ground_truth = {}

    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            frame_number = int(row["frame"])

            if frame_number in ground_truth:
                raise RuntimeError(
                    f"Duplicate GT frame: {frame_number}"
                )

            box = (
                int(row["x"]),
                int(row["y"]),
                int(row["width"]),
                int(row["height"]),
            )

            if box[2] <= 0 or box[3] <= 0:
                raise RuntimeError(
                    f"Invalid GT box at frame {frame_number}"
                )

            ground_truth[frame_number] = box

    return ground_truth


def save_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ==================== 主程序 ====================

def main():
    from experiments import main as run_experiments
    run_experiments()


if __name__ == "__main__":
    main()
