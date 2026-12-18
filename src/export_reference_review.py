"""Export all reference boxes as contact sheets for independent human audit."""
import csv
import math
import json

import cv2
import numpy as np

from project_io import ANNOTATIONS, VIDEOS, load_initial


def main():
    for folder in sorted(ANNOTATIONS.iterdir()):
        path = folder / "ground_truth.csv"
        if not path.is_file():
            continue
        initial = json.loads((folder / "initial_box.json").read_text(encoding="utf-8"))
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        sheet = np.full((math.ceil(len(rows) / 3) * 350, 1260, 3), 245, np.uint8)
        cap = cv2.VideoCapture(str(VIDEOS / initial["video"]))
        try:
            for i, row in enumerate(rows):
                cap.set(cv2.CAP_PROP_POS_FRAMES, row["frame"])
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Cannot read {initial['video']} frame {row['frame']}")
                x, y, w, h = (row[k] for k in ("x", "y", "width", "height"))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                scale = min(410 / frame.shape[1], 310 / frame.shape[0])
                small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
                left, top = i % 3 * 420, i // 3 * 350
                cv2.putText(sheet, f"Frame {row['frame']} | {x},{y},{w},{h}", (left+4, top+24),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
                sheet[top+35:top+35+small.shape[0], left:left+small.shape[1]] = small
            if not cv2.imwrite(str(folder / "reference_review.jpg"), sheet):
                raise OSError(f"Cannot save review for {folder.name}")
        finally:
            cap.release()


if __name__ == "__main__":
    main()
