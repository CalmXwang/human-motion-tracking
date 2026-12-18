"""Project paths and video-specific annotations."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VIDEOS = DATA / "videos"
ANNOTATIONS = DATA / "annotations"


def annotation_dir(video):
    return ANNOTATIONS / Path(video).stem


def load_initial(video=None):
    path = annotation_dir(video) / "initial_box.json" if video else DATA / "initial_box.json"
    box = json.loads(path.read_text(encoding="utf-8"))
    if video and box["video"] != Path(video).name:
        raise ValueError(f"Video mismatch in {path}")
    return box


def save_initial(box):
    folder = annotation_dir(box["video"])
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(box, indent=2)
    (folder / "initial_box.json").write_text(text, encoding="utf-8")
    (DATA / "initial_box.json").write_text(text, encoding="utf-8")


def box_tuple(box):
    return tuple(int(box[key]) for key in ("x", "y", "width", "height"))
