"""Render synchronized baseline/multi-scale comparison videos from saved predictions."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from project_io import DATA, VIDEOS, ROOT, box_tuple

METHODS = ("Template Matching", "Improved Template")
COLORS = ((255, 0, 255), (0, 220, 0))


def export(video, results, output, panel_width, algorithm="template"):
    methods = METHODS if algorithm == "template" else ("Mean Shift", "Improved Mean Shift")
    folder = results / Path(video).stem
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata["video"] != video:
        raise ValueError(f"Saved results belong to another video: {folder}")
    initial = metadata["initial_box"]
    start, end = int(initial["frame"]), int(metadata["last_evaluated_frame"])
    truth = {int(n): tuple(b) for n, b in metadata["ground_truth"].items()}
    predictions = {}
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in methods:
                key = int(row["frame"]), row["method"]
                if key in predictions:
                    raise ValueError(f"Duplicate prediction: {key}")
                predictions[key] = None if int(row["missing"]) else box_tuple(row)
    for number in range(start + 1, end + 1):
        for method in methods:
            if (number, method) not in predictions:
                raise ValueError(f"Missing saved prediction for frame {number}, {method}")
    cap = cv2.VideoCapture(str(VIDEOS / video))
    writer = None
    suffix = {"template": "template_v2_comparison", "meanshift": "meanshift_v2_comparison"}[algorithm]
    path = output / f"{Path(video).stem}_{suffix}.mp4"
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS for {video}")
        width, height = int(cap.get(3)), int(cap.get(4))
        panel_height = max(2, round(height * panel_width / width / 2) * 2)
        header, footer = 80, 56
        size = (panel_width * 2, panel_height + header + footer)
        output.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create {path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for number in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read {video} frame {number}")
            canvas = np.full((size[1], size[0], 3), 24, np.uint8)
            for index, method in enumerate(methods):
                panel = frame.copy()
                pred = box_tuple(initial) if number == start else predictions[number, method]
                if number in truth:
                    x, y, w, h = truth[number]
                    cv2.rectangle(panel, (x, y), (x+w, y+h), (255, 255, 255), 2)
                if pred is not None:
                    x, y, w, h = pred
                    cv2.rectangle(panel, (x, y), (x+w, y+h), COLORS[index], 2)
                left = index * panel_width
                canvas[header:header+panel_height, left:left+panel_width] = cv2.resize(panel, (panel_width, panel_height))
                title = "ORIGINAL: fixed-size template" if index == 0 else "V2: adaptive DCF template"
                if algorithm == "meanshift":
                    title = "ORIGINAL: Mean Shift" if index == 0 else "V2: DCF-guided Mean Shift"
                cv2.putText(canvas, title, (left+12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, COLORS[index], 1, cv2.LINE_AA)
                cv2.putText(canvas, f"{video} | frame {number} | {(number-start)/fps:.2f}s", (left+12, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1, cv2.LINE_AA)
                status = "Initialization" if number == start else ("No prediction" if pred is None else "Tracking prediction")
                cv2.putText(canvas, status, (left+12, header+panel_height+21), cv2.FONT_HERSHEY_SIMPLEX,
                            .48, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.putText(canvas, "White: sampled reference (audit pending)" if number in truth else "No reference on this frame",
                            (left+12, header+panel_height+43), cv2.FONT_HERSHEY_SIMPLEX, .42, (210, 210, 210), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    # Decode every output frame to detect truncated/unreadable exports.
    check = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, decoded = check.read()
            if not ok:
                break
            if (decoded.shape[1], decoded.shape[0]) != size:
                raise RuntimeError(f"Unexpected output size: {path}")
            count += 1
    finally:
        check.release()
    if count != end - start + 1:
        raise RuntimeError(f"Video verification failed: expected {end-start+1}, decoded {count}")
    print(f"Saved {path} ({count} frames, {fps:.2f} fps)", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", help="Filename, e.g. Occlusion.mp4")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--algorithm", choices=["template", "meanshift"], default="template")
    parser.add_argument("--results", default=str(DATA / "results" / "v2"))
    parser.add_argument("--output", default=str(DATA / "results" / "comparison_videos"))
    parser.add_argument("--panel-width", type=int, default=640)
    args = parser.parse_args()
    if bool(args.video) == args.all:
        parser.error("Provide one video filename or --all")
    if args.panel_width < 480 or args.panel_width % 2:
        parser.error("--panel-width must be an even number >= 480")
    results, output = ROOT / args.results, ROOT / args.output
    if args.all:
        status_path = results / "status.csv"
        if status_path.exists():
            with status_path.open(newline="", encoding="utf-8") as stream:
                videos = [row["video"] for row in csv.DictReader(stream) if row["status"] == "complete"]
        else:
            folders = sorted(results.glob("*/metadata.json"))
            videos = [json.loads(p.read_text(encoding="utf-8"))["video"] for p in folders]
        if not videos:
            parser.error("No saved evaluations found. Run evaluate_trackers.py first.")
    else:
        videos = [args.video]
    for video in videos:
        export(video, results, output, args.panel_width, args.algorithm)


if __name__ == "__main__":
    main()
