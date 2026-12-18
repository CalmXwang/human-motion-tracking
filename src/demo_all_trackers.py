"""Compare all five trackers in one window on the project's annotated clips."""
import argparse
import json

import cv2
import numpy as np

from evaluate_trackers import calculate_iou, load_ground_truth
from experiments import METHODS
from project_io import DATA, VIDEOS, annotation_dir, box_tuple, load_initial


WINDOW = "Human Motion Tracking | Live comparison"
PANEL_WIDTH, PANEL_HEIGHT = 400, 255
METHOD_ORDER = ("KLT", "Mean Shift", "Template Matching", "Improved Mean Shift", "Improved Template")


def panel(frame, box, title, status, color):
    image = frame.copy()
    if box is not None:
        x, y, width, height = box
        cv2.rectangle(image, (x, y), (x + width, y + height), color, 3)
    canvas = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 28, np.uint8)
    height, width = image.shape[:2]
    scale = min((PANEL_WIDTH - 4) / width, (PANEL_HEIGHT - 58) / height)
    image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    height, width = image.shape[:2]
    x = (PANEL_WIDTH - width) // 2
    y = 54 + (PANEL_HEIGHT - 54 - height) // 2
    canvas[y:y + height, x:x + width] = image
    cv2.putText(canvas, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, status, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, .47, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def draw(frame, number, initial_frame, predictions, truth, video, presenter, video_keys, paused, ended):
    reference = truth.get(number)
    state = "End of evaluated clip" if ended else "Paused" if paused else "Playing"
    reference_status = "Saved starting box" if number == initial_frame else (
        "Reference annotation" if reference is not None else "No reference on this frame")
    panels = [panel(frame, predictions[0] if number == initial_frame else reference,
                    "Input / reference", reference_status, (245, 245, 245))]
    for name, box in zip(METHOD_ORDER, predictions):
        status = "Same starting box" if number == initial_frame else "Tracking" if box is not None else "No prediction"
        if reference is not None and number != initial_frame:
            overlap = calculate_iou(box, reference) if box is not None else 0.0
            status += f" | IoU {overlap:.2f}"
        color = (80, 225, 125) if name.startswith("Improved") else (250, 165, 245)
        panels.append(panel(frame, box, name, status, color))
    heading = np.full((82, 3 * PANEL_WIDTH, 3), 20, np.uint8)
    caption = f"{video}  |  Frame {number}  |  {state}"
    if presenter:
        caption += f"  |  Presenter: {presenter}"
    for y, line, size in [(23, caption, .60), (47, video_keys, .45),
                          (70, "Space Play/Pause   N Next frame   R Restart clip   Q Quit", .49)]:
        cv2.putText(heading, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, (242, 242, 242), 1, cv2.LINE_AA)
    top = np.hstack([panels[i] for i in (0, 2, 3)])
    bottom = np.hstack([panels[i] for i in (1, 4, 5)])
    return np.vstack((heading, top, bottom))


def play_clip(videos, index, presenter, headless):
    video = videos[index]
    initial = load_initial(video)
    start, box = int(initial["frame"]), box_tuple(initial)
    truth = load_ground_truth(annotation_dir(video) / "ground_truth.csv")
    last = max(truth)
    if last <= start:
        raise ValueError(f"No reference frame after initialization for {video}")
    cap = cv2.VideoCapture(str(VIDEOS / video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read starting frame {start} in {video}")
        cv2.setRNGSeed(0)
        trackers = [METHODS[name](frame, box) for name in METHOD_ORDER]
        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = max(20, round(1000 / fps)) if fps > 0 else 33
        number, predictions = start, [box] * len(trackers)
        paused = True
        video_keys = "   ".join(f"{i + 1} {name.removesuffix('.mp4')}" for i, name in enumerate(videos))
        while True:
            if not headless:
                cv2.imshow(WINDOW, draw(frame, number, start, predictions, truth, video, presenter,
                                        video_keys, paused, number == last))
                key = cv2.waitKey(50 if paused or number == last else delay) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return None
                if ord("1") <= key < ord("1") + len(videos):
                    return key - ord("1")
                if key == ord("r"):
                    return index
                if key == ord(" "):
                    paused = not paused
                if number == last or (paused and key != ord("n")):
                    continue
            elif number == last:
                print(f"{video}: {len(trackers)} trackers, frames {start}-{last}")
                return None
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"{video} ended before reference frame {last}")
            number += 1
            predictions = [tracker.update(frame) for tracker in trackers]
    finally:
        cap.release()


def main():
    experiments = json.loads((DATA / "experiments.json").read_text(encoding="utf-8"))
    videos = [item["video"] for item in experiments["videos"]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", choices=videos, default="Scale.mp4")
    parser.add_argument("--presenter", default="Yijia Gao", help="Name shown in the demo window")
    parser.add_argument("--headless", action="store_true", help="Check tracker execution without opening a window")
    args = parser.parse_args()
    index = videos.index(args.video)
    if args.headless:
        play_clip(videos, index, args.presenter, headless=True)
        return
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1200, 592)
    try:
        while index is not None:
            index = play_clip(videos, index, args.presenter, headless=False)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
