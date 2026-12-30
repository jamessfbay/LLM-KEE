import copy
from pathlib import Path
import runpy
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "route_lesson.py"
propose = runpy.run_path(str(SCRIPT))["propose"]


def record(index=1, **changes):
    return {
        "case": f"case-{index}", "receipt": f"{index:064x}",
        "selected": "candidate", "validation_delta": 0.2,
        "test_delta": 0.1, "lower": 0.01, "brier_delta": 0, "ap_delta": 0,
        **changes,
    }


class RouteLessonTests(unittest.TestCase):
    def test_classifications_and_actionable_followups(self):
        scenarios = (
            ({}, ["replication_review"], "new cohort"),
            ({"selected": "baseline"}, ["missed_gain"], "paired holdout"),
            ({"validation_delta": -0.2, "test_delta": -0.1, "lower": -0.2},
             ["rollback_review", "uncertain_gain"], "rollback"),
            ({"validation_delta": -0.2}, ["drift"], "cohort and time slices"),
            ({"brier_delta": 0.01}, ["calibration"], "Brier"),
            ({"ap_delta": -0.01}, ["rank_loss"], "average precision"),
            ({"lower": 0}, ["uncertain_gain"], "lower confidence bound"),
            ({"selected": "baseline", "test_delta": -0.1, "lower": -0.2},
             ["drift", "uncertain_gain"], "sign reversal"),
        )
        for changes, tags, phrase in scenarios:
            with self.subTest(changes=changes):
                lesson = propose([record(**changes)])["lessons"][0]
                self.assertEqual(lesson["tags"], tags)
                self.assertIn(phrase, lesson["next_test"])
                self.assertTrue(lesson["next_test"].startswith("Review only:"))

    def test_conditions_accumulate_in_stable_order(self):
        lesson = propose([record(test_delta=-0.1, lower=-0.2,
                                 brier_delta=0.1, ap_delta=-0.1)])["lessons"][0]
        self.assertEqual(lesson["tags"], [
            "rollback_review", "drift", "calibration", "rank_loss", "uncertain_gain",
        ])
        for phrase in ("rollback", "sign reversal", "Brier", "average precision",
                       "lower confidence bound"):
            self.assertIn(phrase, lesson["next_test"])

    def test_zero_boundaries_and_both_sign_reversals(self):
        for validation, test, drift in (
            (-0.1, 0.1, True), (0.1, -0.1, True),
            (0, -0.1, False), (-0.1, 0, False), (0, 0, False),
            (0, 0.1, False), (0.1, 0, False), (-0.1, -0.1, False),
            (0.1, 0.1, False),
        ):
            with self.subTest(validation=validation, test=test):
                tags = propose([record(validation_delta=validation,
                                       test_delta=test, lower=0)])["lessons"][0]["tags"]
                self.assertEqual("drift" in tags, drift)
                self.assertEqual("rollback_review" in tags, test < 0)
                self.assertIn("uncertain_gain", tags)
                self.assertNotIn("calibration", tags)
                self.assertNotIn("rank_loss", tags)
        for lower in (-0.1, 0, 0.01):
            tags = propose([record(selected="baseline", lower=lower)])["lessons"][0]["tags"]
            self.assertEqual(tags, ["missed_gain" if lower > 0 else "uncertain_gain"])

    def test_exact_output_schema_order_purity_and_fresh_results(self):
        rows = [record(2), record(1, selected="baseline")]
        original = copy.deepcopy(rows)
        result = propose(rows)
        self.assertEqual(set(result), {"status", "production_authorized", "lessons"})
        self.assertEqual(result["status"], "review_only")
        self.assertIs(result["production_authorized"], False)
        self.assertIsInstance(result["lessons"], list)
        self.assertEqual(len(result["lessons"]), len(rows))
        for row, lesson in zip(rows, result["lessons"]):
            self.assertEqual(set(lesson), {"case", "receipt", "tags", "next_test"})
            self.assertEqual((lesson["case"], lesson["receipt"]),
                             (row["case"], row["receipt"]))
            self.assertIsInstance(lesson["tags"], list)
            self.assertTrue(all(isinstance(tag, str) for tag in lesson["tags"]))
        self.assertEqual(rows, original)
        self.assertEqual(result, propose(rows))
        result["lessons"][0]["tags"].append("changed")
        result["lessons"][0]["case"] = "changed"
        self.assertEqual(rows, original)
        self.assertEqual(propose(rows), propose(original))

    def test_rejects_invalid_shapes_and_selection(self):
        for rows in (None, {}, (), "rows", [], [None], [1], [list(record())]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                propose(rows)
        for field in record():
            row = record()
            del row[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                propose([row])
        with self.assertRaises(ValueError):
            propose([record(extra=True)])
        for selected in (None, [], {}, True, 0, "Candidate", "", "deploy"):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                propose([record(selected=selected)])

    def test_rejects_invalid_and_duplicate_references(self):
        for field, values in (
            ("case", (None, 1, [], "", " \t\n")),
            ("receipt", (None, 1, [], "", "a" * 63, "a" * 65, "A" * 64,
                         "g" * 64, "a" * 64 + "\n")),
        ):
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    propose([record(**{field: value})])
            with self.subTest(duplicate=field), self.assertRaises(ValueError):
                propose([record(), record(2, **{field: record()[field]})])

    def test_numeric_validation_and_inclusive_endpoints(self):
        for field in ("validation_delta", "test_delta", "lower", "brier_delta", "ap_delta"):
            for value in (None, True, False, "0.1", [], {}, complex(0),
                          float("nan"), float("inf"), -float("inf"),
                          -1.00001, 1.00001, 10 ** 400):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    propose([record(), record(2, **{field: value})])
            for value in (-1, 0, 1, -1.0, 0.0, 1.0):
                with self.subTest(field=field, value=value):
                    result = propose([record(**{field: value})])
                    self.assertIs(result["production_authorized"], False)


if __name__ == "__main__":
    unittest.main()
