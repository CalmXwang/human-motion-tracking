import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments import evaluate, METHODS
from improved_mean_shift import ImprovedMeanShiftTracker
from improved_template import ImprovedTemplateTracker
from correlation_guide import CorrelationGuide
from evaluate_trackers import TemplateTracker, calculate_iou, calculate_center_error
from unittest.mock import patch
import json
import csv


class ExperimentTests(unittest.TestCase):
    def test_v2_template_tracks_known_translation(self):
        texture = np.random.default_rng(19).integers(20,240,(50,40,3),dtype=np.uint8)
        first = np.zeros((180,180,3),np.uint8)
        first[50:100,50:90] = texture
        tracker = ImprovedTemplateTracker(first,(50,50,40,50))
        for offset in range(1,8):
            moved = np.zeros_like(first)
            moved[50+offset:100+offset,50+2*offset:90+2*offset] = texture
            predicted = tracker.update(moved)
        self.assertGreater(calculate_iou(predicted,(64,57,40,50)),.8)

    def test_v2_stationary_target_does_not_collapse(self):
        frame = np.zeros((160,160,3),np.uint8)
        frame[45:105,55:100] = np.random.default_rng(23).integers(20,240,(60,45,3),dtype=np.uint8)
        tracker = ImprovedTemplateTracker(frame,(55,45,45,60))
        for _ in range(25):
            predicted = tracker.update(frame)
        self.assertGreater(calculate_iou(predicted,(55,45,45,60)),.85)

    def test_v2_parameters_and_filters_are_finite(self):
        frame = np.full((80,100,3),128,np.uint8)
        tracker = CorrelationGuide(frame,(20,20,30,40))
        predicted = tracker.update(frame)
        self.assertTrue(np.isfinite(tracker.numerator).all())
        self.assertTrue(np.isfinite(tracker.denominator).all())
        self.assertTrue(all(np.isfinite(predicted)))

    def test_gray_target_fallback_tracks_without_color(self):
        first = np.full((100, 120, 3), 230, np.uint8)
        first[30:60, 30:50] = 40
        moved = np.full_like(first, 230)
        moved[33:63, 35:55] = 40
        tracker = ImprovedMeanShiftTracker(first, (30, 30, 20, 30))
        self.assertEqual(tracker.mode, "GRAY")
        predicted = tracker.update(moved)
        self.assertIsNotNone(predicted)
        self.assertGreater(calculate_iou(predicted, (35,33,20,30)),
                           calculate_iou((30,30,20,30), (35,33,20,30)))
        self.assertLessEqual(calculate_center_error(predicted, (35,33,20,30)), 3)

    def test_hs_distinguishes_same_hue_different_saturation(self):
        hsv = np.full((100, 120, 3), (60, 70, 200), np.uint8)
        hsv[30:60, 30:50] = (60, 230, 200)
        tracker = ImprovedMeanShiftTracker(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (30,30,20,30))
        moved = np.full_like(hsv, (60,70,200))
        moved[32:62, 35:55] = (60,230,200)
        predicted = tracker.update(cv2.cvtColor(moved, cv2.COLOR_HSV2BGR))
        self.assertEqual(tracker.mode, "HS")
        self.assertGreater(calculate_iou(predicted, (35,32,20,30)),
                           calculate_iou((30,30,20,30), (35,32,20,30)))
        self.assertLessEqual(calculate_center_error(predicted, (35,32,20,30)), 3)

    def test_metric_geometry(self):
        self.assertEqual(calculate_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1)
        self.assertEqual(calculate_iou((0, 0, 10, 10), (20, 0, 10, 10)), 0)
        self.assertAlmostEqual(calculate_iou((0, 0, 10, 10), (5, 0, 10, 10)), 1 / 3)
        self.assertEqual(calculate_center_error((0, 0, 10, 10), (3, 4, 10, 10)), 5)

    def test_mismatched_initialization_rejected_before_tracking(self):
        initial = dict(video="test.mp4", frame=0, x=0, y=0, width=10, height=10)
        with TemporaryDirectory() as temp:
            with patch("experiments.load_initial", return_value=initial), patch(
                    "experiments.load_ground_truth", return_value={0: (1, 1, 10, 10), 1: (1, 1, 10, 10)}):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    evaluate("test.mp4", "test", Path(temp), 0.5)

    def test_sparse_gt_runs_intermediate_frames_and_excludes_initialization(self):
        rng = np.random.default_rng(7)
        frames = []
        texture = rng.integers(0, 256, (30, 30, 3), dtype=np.uint8)
        for offset in range(5):
            frame = np.zeros((100, 120, 3), np.uint8)
            frame[20:50, 20+offset:50+offset] = texture
            frames.append(frame)

        class Capture:
            def __init__(self):
                self.index = 0
            def isOpened(self):
                return True
            def set(self, *args):
                self.index = 0
            def read(self):
                if self.index >= len(frames):
                    return False, None
                result = frames[self.index].copy()
                self.index += 1
                return True, result
            def release(self):
                pass

        initial = dict(video="test.mp4", frame=0, x=20, y=20, width=30, height=30)
        with TemporaryDirectory() as temp:
            with patch("experiments.load_initial", return_value=initial), patch(
                    "experiments.load_ground_truth", return_value={0: (19,19,32,32), 2: (22,20,30,30), 4: (24,20,30,30)}), patch(
                    "experiments.cv2.VideoCapture", return_value=Capture()):
                summary = evaluate("test.mp4", "synthetic", Path(temp), 0.5, allow_initial_roi_change=True)
            self.assertTrue(all(r["evaluated_frames"] == 2 for r in summary))
            self.assertTrue(all(r["timed_frames"] == 4 for r in summary))
            folder = Path(temp) / "test"
            with (folder / "predictions.csv").open() as stream:
                predictions = list(csv.DictReader(stream))
            self.assertEqual(len(predictions), 4 * len(METHODS))
            self.assertEqual({int(r["frame"]) for r in predictions}, {1,2,3,4})
            self.assertEqual(json.loads((folder / "metadata.json").read_text())["last_evaluated_frame"], 4)
            self.assertTrue((folder / "comparison.png").is_file())

    def test_roi_change_flag_still_rejects_disjoint_target(self):
        initial = dict(video="test.mp4", frame=0, x=0, y=0, width=10, height=10)
        with TemporaryDirectory() as temp:
            with patch("experiments.load_initial", return_value=initial), patch(
                    "experiments.load_ground_truth", return_value={0: (60,60,10,10), 1: (60,60,10,10)}):
                with self.assertRaisesRegex(ValueError,"does not match"):
                    evaluate("test.mp4","synthetic",Path(temp),.5,allow_initial_roi_change=True)


if __name__ == "__main__":
    unittest.main()
