import copy
from pathlib import Path
import runpy
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "adaptive_lesson.py"
propose = runpy.run_path(str(SCRIPT))["propose"]


def row(month, **changes):
    return {
        "period": f"2025-{month:02d}", "receipt": f"{month:064x}",
        "baseline_hits": 50, "guarded_hits": 52, "slots": 100,
        "worst_group_loss": 0, **changes,
    }


class AdaptiveLessonTests(unittest.TestCase):
    def test_insufficient_data_defaults_to_baseline(self):
        for history in ([], [row(1)]):
            result = propose(history)
            self.assertEqual(result["selected"], "baseline")
            self.assertEqual(result["tags"], ["insufficient_data"])
            self.assertEqual(len(result["evidence"]), len(history))
            self.assertIs(result["production_authorized"], False)

    def test_inclusive_thresholds_with_fractional_hits(self):
        history = [
            row(i, baseline_hits=0.1, guarded_hits=0.11, slots=1, worst_group_loss=0.1)
            for i in (1, 2)
        ]
        self.assertEqual(propose(history)["selected"], "guarded")
        history[1]["guarded_hits"] = 0.10999
        self.assertEqual(propose(history)["selected"], "baseline")

    def test_pool_weights_by_slots_and_includes_third_latest(self):
        small = row(1, baseline_hits=0, guarded_hits=1, slots=2)
        large = row(2, slots=1000)
        self.assertEqual(propose([small, large])["selected"], "baseline")
        history = [row(1, guarded_hits=48), row(2), row(3)]
        self.assertEqual(propose(history)["selected"], "baseline")
        history[0]["guarded_hits"] = 49
        result = propose(history)
        self.assertEqual(result["selected"], "guarded")
        self.assertIn("direction_reversal", result["tags"])
        self.assertNotIn("recent_decline", result["tags"])

    def test_decline_rolls_back_immediately_and_requires_two_new_wins(self):
        history = [row(1, guarded_hits=70), row(2, guarded_hits=70)]
        self.assertEqual(propose(history)["selected"], "guarded")
        history.append(row(3, guarded_hits=49))
        result = propose(history)
        self.assertEqual(result["selected"], "baseline")
        self.assertCountEqual(result["tags"], ["direction_reversal", "recent_decline"])
        self.assertEqual(propose(history + [row(4)])["selected"], "baseline")
        self.assertEqual(propose(history + [row(4), row(5)])["selected"], "guarded")

    def test_tie_breaks_streak_without_reversing_direction(self):
        for tied in (2, 3):
            history = [row(1), row(2), row(3)]
            history[tied - 1]["guarded_hits"] = 50
            result = propose(history)
            self.assertEqual(result["selected"], "baseline")
            self.assertEqual(result["tags"], [])

    def test_group_loss_expires_with_its_pin_and_output_is_independent(self):
        history = [row(1, worst_group_loss=0.10001), row(2), row(3)]
        self.assertEqual(propose(history)["selected"], "baseline")
        history.append(row(4))
        original = copy.deepcopy(history)
        result = propose(history)
        self.assertEqual(result, {
            "selected": "guarded", "tags": [], "production_authorized": False,
            "evidence": [
                {"period": f"2025-{i:02d}", "receipt": f"{i:064x}"} for i in (2, 3, 4)
            ],
        })
        self.assertIs(result["production_authorized"], False)
        self.assertEqual(propose(history), result)
        result["evidence"][0]["period"] = "changed"
        self.assertEqual(history, original)

    def test_rejects_bad_shape_order_and_pins_even_outside_window(self):
        for history in (
            None, (), {}, [None], [row(1, extra=1)], [row(2), row(1)],
            [row(1), row(2, period="2025-01")],
            [row(1), row(2), row(3), row(4, receipt=row(1)["receipt"])],
            [row(1, slots=0), row(2), row(3), row(4)],
        ):
            with self.subTest(history=history), self.assertRaises(ValueError):
                propose(history)
        for key in row(1):
            incomplete = row(1)
            del incomplete[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                propose([incomplete])

    def test_rejects_invalid_fields(self):
        invalid = [True, None, "1", float("nan"), float("inf"), -float("inf"), -1]
        for key, values in {
            "period": [None, "2025-1", "2025-00", "2025-13", "0000-01", "2025-01-01"],
            "receipt": [None, "a" * 63, "A" * 64, "g" * 64, "a" * 64 + "\n"],
            "slots": invalid + [0, 100.0],
            "baseline_hits": invalid + [101],
            "guarded_hits": invalid + [101],
            "worst_group_loss": invalid + [1.01],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    propose([row(1, **{key: value})])


if __name__ == "__main__":
    unittest.main()
