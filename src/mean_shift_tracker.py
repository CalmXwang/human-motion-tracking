import json
from pathlib import Path

import cv2
import numpy as np


box_data = json.loads(
    Path("data/initial_box.json").read_text(encoding="utf-8")
)

video_path = Path("data/videos") / box_data["video"]
start_frame = int(box_data["frame"])
x = int(box_data["x"])
y = int(box_data["y"])
w = int(box_data["width"])
h = int(box_data["height"])

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {video_path}")

cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
success, frame = cap.read()
if not success:
    cap.release()
    raise RuntimeError(f"Cannot read frame {start_frame}")

# 从最初选中的人物区域提取颜色信息
roi = frame[y:y + h, x:x + w]
if roi.size == 0:
    cap.release()
    raise RuntimeError("The selected box is outside the video frame.")

hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(
    hsv_roi,
    np.array((0, 60, 32)),
    np.array((180, 255, 255)),
)

roi_hist = cv2.calcHist([hsv_roi], [0], mask, [180], [0, 180])
cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

track_window = (x, y, w, h)
term_criteria = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    10,
    1,
)

frame_number = start_frame
print(f"Video: {video_path}")
print(f"Start frame: {start_frame}")
print("Press Q in the video window to quit.")

try:
    while True:
        success, frame = cap.read()
        if not success:
            print("Reached the end of the video.")
            break

        frame_number += 1

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        probability = cv2.calcBackProject(
            [hsv], [0], roi_hist, [0, 180], 1
        )

        _, track_window = cv2.meanShift(
            probability, track_window, term_criteria
        )

        x, y, w, h = track_window
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Mean Shift | frame {frame_number}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Mean Shift Human Tracking", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()