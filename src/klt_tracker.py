import json
from pathlib import Path

import cv2
import numpy as np


# 读取选框时保存的视频名称、帧号和位置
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

previous_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# 只在选中的人物框内寻找适合跟踪的角点
mask = np.zeros_like(previous_gray)
mask[y:y + h, x:x + w] = 255

points = cv2.goodFeaturesToTrack(
    previous_gray,
    maxCorners=100,
    qualityLevel=0.01,
    minDistance=7,
    mask=mask,
)

if points is None or len(points) < 8:
    cap.release()
    raise RuntimeError(
        "Too few feature points inside the box. Try selecting a clearer person."
    )

print(f"Video: {video_path}")
print(f"Start frame: {start_frame}")
print(f"Initial feature points: {len(points)}")
print("Press Q in the video window to quit.")

frame_number = start_frame

try:
    while True:
        success, frame = cap.read()
        if not success:
            print("Reached the end of the video.")
            break

        frame_number += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Lucas–Kanade：寻找上一帧角点在当前帧的位置
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )

        if next_points is None or status is None:
            print(f"Tracking lost at frame {frame_number}.")
            break

        valid = status.reshape(-1) == 1
        old_good = points.reshape(-1, 2)[valid]
        new_good = next_points.reshape(-1, 2)[valid]

        if len(new_good) < 8:
            print(f"Too few points remain at frame {frame_number}.")
            break

        # 用多数特征点的位移估计人物整体移动距离
        movement = np.median(new_good - old_good, axis=0)
        dx, dy = movement

        x += int(round(float(dx)))
        y += int(round(float(dy)))

        # 当前阶段保持框的宽和高不变
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )

        for px, py in new_good:
            cv2.circle(
                frame,
                (int(px), int(py)),
                3,
                (0, 0, 255),
                -1,
            )

        cv2.putText(
            frame,
            f"KLT | frame {frame_number} | points {len(new_good)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("KLT Human Tracking", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

        previous_gray = gray
        points = new_good.reshape(-1, 1, 2).astype(np.float32)

finally:
    cap.release()
    cv2.destroyAllWindows()