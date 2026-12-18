"""Create paired CSV summaries and figures from the current measured results."""
import csv
import math
from pathlib import Path

import numpy as np

PAIRS = [("Mean Shift", "Improved Mean Shift"), ("Template Matching", "Improved Template")]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    rows = read_csv(folder / "all_summary.csv")
    details, totals = [], []
    for baseline, variant in PAIRS:
        originals = {r["video"]: r for r in rows if r["method"] == baseline}
        variants = {r["video"]: r for r in rows if r["method"] == variant}
        videos = sorted(originals.keys() & variants.keys())
        if not videos:
            raise ValueError(f"Missing paired results for {baseline}")
        for video in videos:
            before, after = originals[video], variants[video]
            b, a = float(before["mean_iou"]), float(after["mean_iou"])
            details.append(dict(
                video=video, baseline=baseline, variant=variant, original_iou=b, v2_iou=a, delta_iou=a-b,
                original_success_percent=float(before["success_rate_percent"]),
                v2_success_percent=float(after["success_rate_percent"]),
                original_precision20_percent=float(before["precision20_percent"]),
                v2_precision20_percent=float(after["precision20_percent"]),
                original_ms=before["mean_processing_ms"], v2_ms=after["mean_processing_ms"],
                original_center_error_px=before["mean_center_error_px"],
                v2_center_error_px=after["mean_center_error_px"],
                original_valid_centers=int(before["center_error_frames"]),
                v2_valid_centers=int(after["center_error_frames"]),
                evaluated_frames=int(before["evaluated_frames"])))
        paired = [r for r in details if r["baseline"] == baseline]
        b = float(np.mean([r["original_iou"] for r in paired]))
        a = float(np.mean([r["v2_iou"] for r in paired]))
        differences = np.array([r["delta_iou"] for r in paired])
        wins = int(np.sum(differences > 1e-9))
        losses = int(np.sum(differences < -1e-9))
        n = wins + losses
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n) if n else 1.0
        totals.append(dict(
            baseline=baseline, variant=variant, videos=len(paired), macro_original_iou=b, macro_v2_iou=a,
            delta_iou=a-b, relative_iou_gain_percent=100*(a-b)/b if b else "",
            improved_videos=wins, regressed_videos=losses, exploratory_two_sided_sign_p=p,
            macro_original_success_percent=np.mean([r["original_success_percent"] for r in paired]),
            macro_v2_success_percent=np.mean([r["v2_success_percent"] for r in paired]),
            macro_original_precision20_percent=np.mean([r["original_precision20_percent"] for r in paired]),
            macro_v2_precision20_percent=np.mean([r["v2_precision20_percent"] for r in paired])))
    write_csv(folder / "comparison_summary.csv", details)
    write_csv(folder / "gain_summary.csv", totals)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for axis, (baseline, _) in zip(axes, PAIRS):
        values = [r for r in details if r["baseline"] == baseline]
        x = np.arange(len(values))
        axis.bar(x-.18, [r["original_iou"] for r in values], .36, label="Original")
        axis.bar(x+.18, [r["v2_iou"] for r in values], .36, label="V2")
        axis.set(xticks=x, xticklabels=[Path(r["video"]).stem for r in values], ylim=(0, 1),
                 ylabel="Mean IoU", title=baseline)
        axis.tick_params(axis="x", rotation=15)
        axis.legend()
    fig.suptitle("Development videos: paired IoU; reference audit pending")
    fig.tight_layout()
    fig.savefig(folder / "v2_gains.png", dpi=160)
    plt.close(fig)
    return rows, details, totals
