"""Run this file to watch original and improved Mean Shift side by side."""
import argparse

import cv2
import numpy as np

from evaluate_trackers import MeanShiftTracker, TemplateTracker
from improved_mean_shift import ImprovedMeanShiftTracker
from improved_template import ImprovedTemplateTracker
from project_io import VIDEOS, load_initial, box_tuple


def main(default_algorithm="meanshift"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", help="Video filename, or current selection")
    parser.add_argument("--headless", action="store_true", help="Process without displaying a window")
    parser.add_argument("--algorithm", choices=["meanshift", "template"], default=default_algorithm)
    parser.add_argument("--presenter", help="Presenter name displayed during a live demonstration")
    args = parser.parse_args()
    initial = load_initial(args.video)
    cap = cv2.VideoCapture(str(VIDEOS / initial["video"]))
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open video")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(initial["frame"]))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Cannot read initialization frame")
        box = box_tuple(initial)
        if args.algorithm == "meanshift":
            trackers = [MeanShiftTracker(frame, box), ImprovedMeanShiftTracker(frame, box)]
            names = ["Original Mean Shift", f"V2 DCF + Mean Shift ({trackers[1].mode})"]
        else:
            trackers = [TemplateTracker(frame, box), ImprovedTemplateTracker(frame, box)]
            names = ["Original Template Matching", "V2 Adaptive DCF Template"]
        print(f"Video: {initial['video']} | {names[0]} vs {names[1]}")
        print("Left: original; right: improved. Q: quit; Space: pause/resume.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = max(1, round(1000 / fps)) if fps > 0 else 30
        number = int(initial["frame"])
        count = 0
        while ok:
            panels = []
            for index, tracker in enumerate(trackers):
                predicted = box if count == 0 else tracker.update(frame)
                if args.headless:
                    continue
                view = frame.copy()
                color = (255, 0, 255) if index == 0 else (0, 220, 0)
                if predicted is not None:
                    x, y, w, h = predicted
                    cv2.rectangle(view, (x, y), (x+w, y+h), color, 2)
                height = max(2, round(frame.shape[0] * 640 / frame.shape[1]))
                view = cv2.resize(view, (640, height))
                header = np.full((66, 640, 3), 24, np.uint8)
                name = names[index]
                cv2.putText(header, name, (12, 25), 0, .6, color, 1, cv2.LINE_AA)
                status = f"Frame {number}" + (" | NO PREDICTION" if predicted is None else "")
                if args.presenter:
                    status += f" | {args.presenter}"
                cv2.putText(header, status,
                            (12, 52), 0, .5, (255,255,255), 1, cv2.LINE_AA)
                panels.append(np.vstack([header, view]))
            count += 1
            if not args.headless:
                cv2.imshow("Tracking: original vs V2", np.hstack(panels))
                key = cv2.waitKey(delay) & 0xFF
                if key == ord(" "):
                    key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break
            ok, frame = cap.read()
            number += 1
        print(f"Processed {count} frames")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
