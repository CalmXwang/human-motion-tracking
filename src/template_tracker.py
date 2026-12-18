import json
from pathlib import Path

import cv2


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
success, first_frame = cap.read()
if not success:
    cap.release()
    raise RuntimeError(f"Cannot read frame {start_frame}")

first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
template = first_gray[y:y + h, x:x + w].copy()

if template.size == 0 or template.shape != (h, w):
    cap.release()
    raise RuntimeError("Initial box is outside the video frame.")

# 每帧只搜索上一次位置附近，避免在整张图里匹配到别人
search_margin = 80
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
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_h, frame_w = gray.shape

        left = max(0, x - search_margin)
        top = max(0, y - search_margin)
        right = min(frame_w, x + w + search_margin)
        bottom = min(frame_h, y + h + search_margin)

        search_area = gray[top:bottom, left:right]

        if search_area.shape[0] < h or search_area.shape[1] < w:
            print(f"Search area too small at frame {frame_number}.")
            break

        result = cv2.matchTemplate(
            search_area,
            template,
            cv2.TM_CCOEFF_NORMED,
        )
        _, score, _, best_location = cv2.minMaxLoc(result)

        # best_location 是相对于搜索区域的坐标，转换回整帧坐标
        x = left + best_location[0]
        y = top + best_location[1]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Template | frame {frame_number} | score {score:.2f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Template Matching Human Tracking", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()