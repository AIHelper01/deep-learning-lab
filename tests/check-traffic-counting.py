# 用已知轨迹核对过线次数、方向和重复计数。
"""Regression tests for traffic semantics. Run from the repository root."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "english" / "common"))
from traffic_counting import (
    LineCrossingCounter, crossing_comparison, image_count_errors, select_traffic_video,
    load_crossing_annotations, match_crossing_events,
)


def box(y, key=1, x=5):
    def scalar(value):
        return SimpleNamespace(item=lambda: value)
    return SimpleNamespace(
        id=scalar(key), cls=scalar(0), conf=scalar(0.9),
        xyxy=[SimpleNamespace(tolist=lambda: [x - 5, y - 10, x + 5, y])],
    )


class TrafficCountingTests(unittest.TestCase):
    def feed(self, positions):
        counter = LineCrossingCounter(((0, 320), (640, 320)))
        for index, y in enumerate(positions):
            counter.update(index, index / 10, [box(y)], {0: "car"})
        audit = counter.summary()
        return tuple(audit[d]["crossings"] for d in ("forward", "backward"))

    def test_touch_is_not_a_crossing(self):
        self.assertEqual(self.feed([324, 320, 324]), (0, 0))
        self.assertEqual(self.feed([316, 320, 316]), (0, 0))
        self.assertEqual(self.feed([320, 324]), (0, 0))

    def test_cross_and_return_counts_only_once(self):
        self.assertEqual(self.feed([316, 320, 324, 320, 316]), (1, 0))
        self.assertEqual(self.feed([324, 320, 316, 324]), (0, 1))

    def test_segment_ignores_extensions_and_counts_later_valid_crossing(self):
        counter = LineCrossingCounter(((100, 320), (400, 320)))
        for i, (x, y) in enumerate([(50, 315), (50, 325), (250, 325), (250, 315)]):
            counter.update(i, i / 10, [box(y, x=x)], {0: "car"})
        result = counter.summary()
        self.assertEqual(result["backward"]["crossings"], 1)
        self.assertEqual(result["forward"]["crossings"], 0)
        self.assertEqual(result["events"][0]["frame"], 3)
        self.assertEqual(result["events"][0]["direction"], "backward")

    def test_diagonal_segment_endpoint_and_extension(self):
        counter = LineCrossingCounter(((100, 100), (200, 200)), deadband_px=0)
        for i, delta in enumerate([-10, 10]):
            counter.update(i, i, [box(100 + delta, x=100), box(300 + delta, key=2, x=300)], {0: "car"})
        result = counter.summary()
        self.assertEqual(result["tracks_counted"], 1)
        self.assertEqual(result["tracks_observed"], 2)
        self.assertEqual([event["track_id"] for event in result["events"]], [1])

    def test_both_directions_and_class_counts_are_validated(self):
        result = crossing_comparison(
            {"forward": {"per_class": {"car": 1, "bus": 1}},
             "backward": {"per_class": {}}},
            [{"direction": "forward", "class": "car"},
             {"direction": "backward", "class": "bus"}],
        )
        self.assertEqual(result["total"]["error"], 0)
        self.assertEqual(result["forward"]["per_class"]["bus"]["error"], 1)
        self.assertEqual(result["backward"]["per_class"]["bus"]["error"], -1)

    def test_total_and_class_error_are_not_interchangeable(self):
        total, per_class = image_count_errors({"car": 1, "bicycle": 1}, {"car": 2})
        self.assertEqual(total, 0)
        self.assertEqual(sum(per_class.values()), 2)

    def test_custom_video_never_falls_back(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "mistyped.mp4"
            demo = Path(directory) / "demo.mp4"
            demo.touch()
            self.assertEqual(select_traffic_video(None, demo), (demo, True))
            self.assertEqual(select_traffic_video(str(demo), demo), (demo, False))
            with self.assertRaises(FileNotFoundError):
                select_traffic_video(str(missing), demo)
            with self.assertRaises(ValueError):
                select_traffic_video("", demo)
            self.assertFalse(missing.exists())

    def test_manual_annotations_and_event_matching(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "truth.csv"
            path.write_text("frame,direction,class\n3,forward,car\n7,backward,bus\n")
            truth = load_crossing_annotations(path, 10)
            predicted = [{"frame": 4, "direction": "forward", "class": "car"},
                         {"frame": 7, "direction": "forward", "class": "bus"}]
            audit = match_crossing_events(predicted, truth, tolerance_frames=1)
            self.assertEqual([row["frame_error"] for row in audit["matched"]], [1])
            self.assertEqual(audit["missed"], [truth[1]])
            self.assertEqual(audit["extra"], [predicted[1]])
            path.write_text("frame,direction,class\n10,forward,car\n")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_crossing_annotations(path, 10)

    def test_zero_length_line_is_invalid(self):
        with self.assertRaises(ValueError):
            LineCrossingCounter(((1, 2), (1, 2)))


if __name__ == "__main__":
    unittest.main()
