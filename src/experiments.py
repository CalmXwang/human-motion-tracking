"""Compare KLT, two original trackers, and two V2 trackers."""
import argparse
import csv
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from time import perf_counter

import cv2
import numpy as np

from evaluate_trackers import (KLTTracker, MeanShiftTracker, TemplateTracker,
                               calculate_iou, calculate_center_error,
                               load_ground_truth, save_csv, SEARCH_MARGIN)
from project_io import ROOT, DATA, VIDEOS, annotation_dir, load_initial, box_tuple
from improved_mean_shift import ImprovedMeanShiftTracker
from improved_template import ImprovedTemplateTracker

METHODS = {"KLT": KLTTracker, "Mean Shift": MeanShiftTracker,
           "Template Matching": TemplateTracker}
COLORS = [(255, 150, 0), (0, 210, 255), (255, 0, 200), (0, 140, 255), (255, 255, 0)]
METHODS["Improved Mean Shift"] = ImprovedMeanShiftTracker
METHODS["Improved Template"] = ImprovedTemplateTracker


def valid_box(box, width, height):
    x, y, w, h = box
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height


def summarize(video, condition, metrics, times):
    summaries = []
    for method in METHODS:
        rows = [r for r in metrics if r["method"] == method]
        errors = [r["center_error_px"] for r in rows if r["center_error_px"] != ""]
        failures = sum(r["failed"] for r in rows)
        # With sparse GT this counts failed sampled frames, not continuous loss events.
        summaries.append(dict(video=video, condition=condition, method=method,
                              evaluated_frames=len(rows), mean_iou=np.mean([r["iou"] for r in rows]),
                              mean_center_error_px=np.mean(errors) if errors else "",
                              center_error_frames=len(errors), failure_count=failures,
                              failure_rate_percent=100 * failures / len(rows),
                              success_rate_percent=100 * (len(rows)-failures) / len(rows),
                              precision20_percent=100 * sum(r["center_error_px"] != "" and r["center_error_px"] <= 20 for r in rows) / len(rows),
                              missing_predictions=sum(r["missing"] for r in rows),
                              mean_processing_ms=np.mean(times[method]) if times[method] else "",
                              timed_frames=len(times[method])))
    return summaries


def write_rows(path, rows):
    if rows:
        save_csv(path, rows, list(rows[0]))


def plot_results(folder, metrics, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method in METHODS:
        rows = [r for r in metrics if r["method"] == method]
        axes[0].plot([r["frame"] for r in rows], [r["iou"] for r in rows], ".-", label=method)
    axes[0].set(xlabel="Annotated frame (zero-based)", ylabel="IoU", ylim=(0, 1.05))
    axes[0].legend(fontsize=8)
    axes[1].bar(range(len(summaries)), [r["failure_rate_percent"] for r in summaries])
    axes[1].set(xticks=range(len(summaries)), xticklabels=[r["method"] for r in summaries],
                ylabel="Failed annotated frames (%)", ylim=(0, 105))
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


def evaluate(video, condition, output, threshold, allow_initial_roi_change=False):
    initial = load_initial(video)
    start, box = int(initial["frame"]), box_tuple(initial)
    gt_path = annotation_dir(video) / "ground_truth.csv"
    provenance_path = annotation_dir(video) / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {
        "validation": "Legacy manual annotations; independent audit pending"}
    truth = load_ground_truth(gt_path)
    reference_initial = truth.get(start)
    initial_overlap = calculate_iou(box, reference_initial) if reference_initial else 0.0
    if reference_initial != box and not (allow_initial_roi_change and initial_overlap >= 0.5):
        raise ValueError("GT initialization does not match initial_box.json; recheck annotations")
    frames = sorted(n for n in truth if n > start)
    if not frames:
        raise ValueError("At least one annotated frame after initialization is required")
    cap = cv2.VideoCapture(str(VIDEOS / video))
    folder = output / (VIDEOS / video).stem
    predictions, metrics = [], []
    times = defaultdict(list)
    selected = {frames[0], frames[len(frames) // 2], frames[-1]}
    metadata = {}
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ok, first = cap.read()
        if not ok:
            raise ValueError(f"Cannot read initialization frame {start}")
        height, width = first.shape[:2]
        if start < 0 or not valid_box(box, width, height):
            raise ValueError("Invalid initialization frame or box")
        if any(n < 0 or not valid_box(b, width, height) for n, b in truth.items()):
            raise ValueError("GT contains a negative frame or out-of-bounds box")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "frames").mkdir(exist_ok=True)
        cv2.setRNGSeed(0)
        trackers = {name: cls(first, box) for name, cls in METHODS.items()}
        for number in range(start + 1, frames[-1] + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video ended before annotated frame {number}")
            overlay = frame.copy() if number in selected else None
            for index, (method, tracker) in enumerate(trackers.items()):
                active = tracker.active
                begin = perf_counter()
                pred = tracker.update(frame)
                elapsed = (perf_counter() - begin) * 1000
                if active:
                    times[method].append(elapsed)
                predictions.append(dict(frame=number, method=method,
                                        **dict(zip(("x", "y", "width", "height"), pred or ("",) * 4)),
                                        missing=int(pred is None), time_ms=elapsed if active else ""))
                if number in truth:
                    overlap = calculate_iou(pred, truth[number]) if pred is not None else 0.0
                    metrics.append(dict(frame=number, method=method, iou=overlap,
                                        center_error_px=calculate_center_error(pred, truth[number]) if pred is not None else "",
                                        failed=int(pred is None or overlap < threshold),
                                        missing=int(pred is None), time_ms=elapsed if active else ""))
                if overlay is not None:
                    color = COLORS[index]
                    if pred is not None:
                        x, y, w, h = pred
                        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(overlay, method + (" missing" if pred is None else ""), (8, 20 + index * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            if overlay is not None:
                x, y, w, h = truth[number]
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 255, 255), 2)
                cv2.putText(overlay, f"GT white | frame {number}", (8, 20 + len(METHODS) * 18), cv2.FONT_HERSHEY_SIMPLEX,
                            0.42, (255, 255, 255), 1, cv2.LINE_AA)
                if not cv2.imwrite(str(folder / "frames" / f"frame_{number:06d}.jpg"), overlay):
                    raise OSError("Could not save representative frame")
        metadata = dict(video=video, condition=condition, initial_box=initial, reference_provenance=provenance,
                        initial_reference_iou=initial_overlap,
                        allow_initial_roi_change=allow_initial_roi_change,
                        ground_truth={str(k): list(v) for k, v in truth.items()},
                        failure_iou_threshold=threshold, search_margin=SEARCH_MARGIN,
                        scale_factors=ImprovedTemplateTracker.PARAMS["correlation"]["scale_factors"], improved_mean_shift=ImprovedMeanShiftTracker.PARAMS,
                        improved_template=ImprovedTemplateTracker.PARAMS,
                        mean_shift_appearance_mode=trackers["Improved Mean Shift"].mode,
                        python=platform.python_version(), platform=platform.platform(),
                        opencv=cv2.__version__, numpy=np.__version__, threads=cv2.getNumThreads(),
                        utc=datetime.now(timezone.utc).isoformat(), last_evaluated_frame=frames[-1],
                        protocol="One-pass, no GT reset; initialization excluded; sparse GT only; active update timing including preprocessing, excluding IO/visualization")
    finally:
        cap.release()
    summaries = summarize(video, condition, metrics, times)
    for row in summaries:
        row["reference_status"] = provenance["validation"]
    write_rows(folder / "predictions.csv", predictions)
    write_rows(folder / "metrics.csv", metrics)
    write_rows(folder / "summary.csv", summaries)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_results(folder, metrics, summaries)
    return summaries


def condition_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["method"])].append(row)
    output = []
    for (condition, method), values in sorted(groups.items()):
        output.append(dict(condition=condition, method=method, videos=len(values),
                           macro_mean_iou=np.mean([v["mean_iou"] for v in values]),
                           macro_failure_rate_percent=np.mean([v["failure_rate_percent"] for v in values]),
                           macro_processing_ms=np.mean([v["mean_processing_ms"] for v in values if v["mean_processing_ms"] != ""])
                           if any(v["mean_processing_ms"] != "" for v in values) else ""))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", help="Defaults to currently selected video")
    parser.add_argument("--all", action="store_true", help="Evaluate every entry in data/experiments.json")
    parser.add_argument("--status", action="store_true", help="Inspect video and annotation readiness without tracking")
    parser.add_argument("--output", type=str, default=str(DATA / "results" / "v2"))
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--allow-initial-roi-change", action="store_true",
                        help="After checking target identity, allow a changed initialization ROI with frame-0 GT IoU >= 0.5; initialization remains excluded")
    args = parser.parse_args()
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1]")
    entries = json.loads((DATA / "experiments.json").read_text(encoding="utf-8"))["videos"]
    if args.video and args.all:
        parser.error("Use a video or --all")
    if not args.all and not args.status:
        video = args.video or load_initial()["video"]
        entries = [next((entry for entry in entries if entry["video"] == video),
                        dict(video=video, condition="unclassified"))]
    if args.status:
        for entry in entries:
            video = entry["video"]
            folder = annotation_dir(video)
            state = "reference files present (check provenance)" if all((folder / f).is_file() for f in ("initial_box.json", "ground_truth.csv")) else "needs annotations"
            print(f"{video:24} {entry['condition']:18} {state}")
        return
    cv2.setNumThreads(1)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    summaries, statuses = [], []
    for entry in entries:
        video, condition = entry["video"], entry["condition"]
        print(f"Evaluating {video} ({condition})", flush=True)
        try:
            summaries.extend(evaluate(video, condition, output, args.iou_threshold, args.allow_initial_roi_change))
            statuses.append(dict(video=video, condition=condition, status="complete", reason=""))
        except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
            statuses.append(dict(video=video, condition=condition, status="incomplete", reason=str(error)))
            print(f"  Incomplete: {error}", flush=True)
    write_rows(output / "status.csv", statuses)
    # Always replace aggregates, so a run with no complete videos cannot leave stale summaries.
    save_csv(output / "all_summary.csv", summaries, list(summaries[0]) if summaries else ["video", "condition", "method"])
    conditions = condition_summary(summaries)
    save_csv(output / "condition_summary.csv", conditions, list(conditions[0]) if conditions else ["condition", "method", "videos"])
    print(f"Results: {output}")
    if any(r["status"] != "complete" for r in statuses):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
