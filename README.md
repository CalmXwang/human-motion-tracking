<p align="center">
  <img src="assets/cover.png" alt="Human Motion Tracking — ELG5163 Machine Vision" width="100%">
</p>

<p align="center">
  <img src="assets/tracker-comparison.gif" alt="Five trackers follow a cyclist in Scale.mp4. The original video is at top left. Amber boxes show KLT, Mean Shift and Template Matching. Teal boxes show the two improved trackers." width="100%">
  <br>
  <em>All five trackers start from the same box in Scale.mp4. Amber shows the three baselines and teal shows the two improved trackers.</em>
</p>

# Human Motion Tracking

**ELG5163 · Machine Vision · University of Ottawa**

Classical single-person tracking with Python and OpenCV. This course project compares KLT optical flow, Mean Shift, and template matching with two improved trackers on eight video clips. The clips cover normal and rapid motion, scale variation, lighting changes, and partial occlusion.

[Quick start](#quick-start) · [Methods](#methods) · [Evaluation](#evaluation) · [Project report](output/pdf/project_report.pdf)

All eight videos, saved target boxes, reference annotations, and the report are included. No pretrained model or separate video download is needed.

## Methods

| Method | Approach |
| --- | --- |
| KLT | Tracks local image features with optical flow |
| Mean Shift | Follows the target's color distribution |
| Template Matching | Searches for a matching image patch |
| Improved Mean Shift | Combines a correlation-filter guide with bounded appearance-based position refinement |
| Improved Template | Uses an online correlation filter with HOG, intensity, and Lab features |

The improved methods are hybrid/adaptive implementations; they extend the baseline methods substantially. See [the source](src/) and [report](output/pdf/project_report.pdf) for details.

## Quick start

Clone the repository, or download and extract the entire ZIP. Python 3 is required; the original project was tested with Python 3.13.9.

```powershell
git clone https://github.com/CalmXwang/human-motion-tracking.git
cd human-motion-tracking
.\run_demo.bat Scale.mp4
```

On Windows, the launcher creates `.venv` and installs the dependencies on first use, which requires an internet connection. It opens a side-by-side comparison of baseline and improved Mean Shift. Press **Space** to pause/resume and **Q** to quit.

To compare template trackers:

```powershell
.\run_demo.bat Normalmotion.mp4 --algorithm template
```

To display all five trackers alongside the reference:

```powershell
.\run_demo.bat --all-trackers Scale.mp4 --presenter ""
```

The five-tracker viewer starts paused. **Space** plays/pauses, **N** advances one frame, **1–8** switches clips, **R** restarts, and **Q** exits. Clips end at their last evaluated frame. IoU is shown where reference labels are available.

### Manual setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/improved_mean_shift_tracker.py Scale.mp4
```

On macOS/Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The batch launcher is Windows-specific; use the Python scripts directly on other systems.

## Evaluation

Run all five methods on the eight supplied clips:

```powershell
.\.venv\Scripts\python.exe src/evaluate_trackers.py --all --allow-initial-roi-change --output data/results/teacher_run
.\.venv\Scripts\python.exe -c "from pathlib import Path; import sys; sys.path.insert(0, 'src'); from summarize_results import summarize; summarize(Path('data/results/teacher_run'))"
```

Outputs include `status.csv`, `all_summary.csv`, per-video predictions, metrics, plots, and metadata.

The ROI flag allows the supplied reviewed initialization for `Occlusion.mp4`, which differs from its reference box. It still requires initial IoU ≥ 0.5; the initialization frame is excluded from scoring. Tracking proceeds through intervening frames without reference resets. Labels can be sparse, and their provenance and review limits are recorded in `data/annotations/*/provenance.json` where available. These eight clips form a course experiment, rather than a large benchmark.

Export comparison videos after evaluation:

```powershell
.\.venv\Scripts\python.exe src/export_comparison_video.py --all --algorithm meanshift --results data/results/teacher_run
.\.venv\Scripts\python.exe src/export_comparison_video.py --all --algorithm template --results data/results/teacher_run
```

Exports are saved in `data/results/comparison_videos/`.

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The nine synthetic tests cover metric geometry, initialization checks, sparse-label evaluation, appearance handling, and correlation-filter behavior.

For a headless execution check of the five-tracker viewer:

```powershell
.\.venv\Scripts\python.exe src/demo_all_trackers.py Scale.mp4 --headless
```

## Repository layout

```text
human-motion-tracking/
├── assets/                  # README cover
├── src/                     # Trackers, viewers, annotation and evaluation tools
├── tests/                   # Synthetic correctness tests
├── data/
│   ├── videos/              # Eight input clips
│   ├── annotations/         # Reference labels, initial boxes and provenance
│   ├── experiments.json     # Video list and condition assignments
│   └── initial_box.json     # Default saved target selection
├── output/pdf/              # Project report
├── requirements.txt
└── run_demo.bat             # Windows setup and demo launcher
```

Generated results, virtual environments, caches, and local working files are excluded from version control. The report is a completed course artifact; historical `build_report.py` and `export_report_pdf.py` commands mentioned in it refer to scripts absent from this source tree.

The cover is an AI-generated conceptual illustration, not an experimental tracking result. Included course materials and video clips retain their respective ownership; no third-party license is implied.
