"""Regression tests for traffic semantics. Run from the repository root."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "english" / "common"))
from traffic_counting import (
    LineCrossingCounter, crossing_comparison, image_count_errors, select_traffic_video,
)


def box(y, key=1):
    def scalar(value):
        return SimpleNamespace(item=lambda: value)
    return SimpleNamespace(
        id=scalar(key), cls=scalar(0), conf=scalar(0.9),
        xyxy=[SimpleNamespace(tolist=lambda: [0, y - 10, 10, y])],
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

    def test_zero_length_line_is_invalid(self):
        with self.assertRaises(ValueError):
            LineCrossingCounter(((1, 2), (1, 2)))


if __name__ == "__main__":
    unittest.main()
