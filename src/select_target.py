import argparse
from pathlib import Path

import cv2
from project_io import save_initial

parser = argparse.ArgumentParser(description="Select a video and its initial tracking target.")
parser.add_argument("video", nargs="?", help="Video filename inside data/videos, e.g. walking.mp4")
parser.add_argument("--frame", type=int, default=0, help="Initialization frame, default 0; use when no person is visible initially")
args = parser.parse_args()
if args.frame < 0:
    parser.error("--frame must be nonnegative")

project_dir = Path(__file__).resolve().parent.parent
video_dir = project_dir / "data" / "videos"
videos = sorted(
    path for path in video_dir.iterdir()
    if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}
) if video_dir.is_dir() else []

if args.video:
    video_path = video_dir / args.video
    if not video_path.is_file():
        parser.error(f"Video does not exist: {video_path}")
else:
    if not videos:
        parser.error("No videos found. Add a video to data/videos first.")
    print("Available videos:")
    for index, path in enumerate(videos, start=1):
        print(f"  {index}. {path.name}")
    while True:
        choice = input("Select video number (Q to quit): ").strip()
        if choice.lower() == "q":
            raise SystemExit(0)
        if choice.isdigit() and 1 <= int(choice) <= len(videos):
            video_path = videos[int(choice) - 1]
            break
        print(f"Enter a number from 1 to {len(videos)}.")

print(f"Selected video: {video_path}")
output_path = project_dir / "data" / "initial_box.json"

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Cant open video：{video_path}")

cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
success, first_frame = cap.read()
cap.release()

if not success:
    raise RuntimeError("cant read first frame")

print("Use the mouse to draw a box around the entire person you want to track.")
print("Press Enter or Space to confirm; press C to cancel.")

box = cv2.selectROI("Select the person", first_frame, False, False)
cv2.destroyAllWindows()

x, y, w, h = [int(value) for value in box]

if w == 0 or h == 0:
    print("Selection cancelled; initial box was not changed.")
    raise SystemExit(0)

data = {
    "video": video_path.name,
    "frame": args.frame,
    "x": x,
    "y": y,
    "width": w,
    "height": h,
}

save_initial(data)

print(f"Initial box：x={x}, y={y}, width={w}, height={h}")
print(f"save to：{output_path}")
print(f"Video-specific copy: data/annotations/{video_path.stem}/initial_box.json")
