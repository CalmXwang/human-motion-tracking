"""Manually label the same person; annotations are isolated per video."""
import argparse
import csv
import json

import cv2

from project_io import VIDEOS, annotation_dir, box_tuple, load_initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", help="Video filename; defaults to current selection")
    parser.add_argument("--step", type=int, default=20, help="Sample interval, default 20 frames")
    parser.add_argument("--frames", type=int, nargs="+", help="Explicit zero-based frame numbers")
    parser.add_argument("--reset", action="store_true", help="Replace this video's existing labels")
    parser.add_argument("--review", action="store_true", help="Revisit existing labeled frames for manual correction")
    args = parser.parse_args()
    if args.step <= 0:
        parser.error("--step must be positive")
    initial = load_initial(args.video)
    video = initial["video"]
    folder = annotation_dir(video)
    if not (folder / "initial_box.json").exists():
        parser.error("Run select_target.py for this video first.")
    path = folder / "ground_truth.csv"
    rows = {}
    if path.exists() and not args.reset:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = {int(row["frame"]): {k: int(v) for k, v in row.items()}
                    for row in csv.DictReader(stream)}
    start = int(initial["frame"])
    keys = ["frame", "x", "y", "width", "height"]
    if start in rows and tuple(rows[start][key] for key in keys[1:]) != box_tuple(initial):
        parser.error("Initial target changed. Use --reset to replace this video's old labels.")
    rows[start] = dict(zip(keys, (start, *box_tuple(initial))))

    def save():
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows[n] for n in sorted(rows))

    cap = cv2.VideoCapture(str(VIDEOS / video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = sorted(set(args.frames if args.frames is not None else
                            [*range(start + args.step, total, args.step), total - 1]))
        if any(n <= start or n >= total for n in frames):
            parser.error(f"Frames must be greater than {start} and less than {total}")
        print("Label the SAME person. Enter/Space: confirm; C: skip. Existing labels are retained.")
        save()
        for number in frames:
            if number in rows and not args.review:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {number}")
            box = tuple(map(int, cv2.selectROI(f"{video} | frame {number}", frame, False, False)))
            cv2.destroyAllWindows()
            if box[2] > 0 and box[3] > 0:
                rows[number] = dict(zip(keys, (number, *box)))
                save()
                provenance_path = folder / "provenance.json"
                provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
                reviewed = set(provenance.get("manually_labeled_frames", []))
                reviewed.add(number)
                provenance["manually_labeled_frames"] = sorted(reviewed)
                provenance["validation"] = "Partially manually reviewed; verify initialization and remaining frames"
                provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"Saved {len(rows)} labels: {path}")


if __name__ == "__main__":
    main()
