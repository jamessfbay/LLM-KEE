import copy
from pathlib import Path
import runpy
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "accuracy_lesson.py"
propose = runpy.run_path(str(SCRIPT))["propose"]


def record(index=1, **changes):
    return {
        "dataset": f"{index:064x}", "receipt": f"{index + 100:064x}",
        "precision_delta": 0.1, "ap_delta": 0.0, "brier_delta": 0.0,
        "lower": 0.01, "decision": "replicate", "production_authorized": False,
        **changes,
    }


class AccuracyLessonTests(unittest.TestCase):
    def test_candidate_requires_multiple_replications_and_no_holds(self):
        for rows, expected in (
            ([], False), ([record()], False),
            ([record(), record(2)], True),
            ([record(), record(2), record(3)], True),
            ([record(), record(2), record(3, decision="hold")], False),
            ([record(decision="hold"), record(2, decision="hold")], False),
        ):
            with self.subTest(rows=rows):
                result = propose(rows)
                self.assertEqual(set(result), {
                    "status", "production_authorized", "checks", "cross_dataset_candidate",
                })
                self.assertEqual(result["status"], "review_only")
                self.assertIs(result["production_authorized"], False)
                self.assertIs(result["cross_dataset_candidate"], expected)
                self.assertIsInstance(result["checks"], list)
        self.assertEqual(propose([])["checks"], [])

    def test_checks_are_supported_by_specific_evidence(self):
        rows = [
            record(decision="hold", brier_delta=0.2),
            record(2, decision="hold", ap_delta=-0.2),
            record(3, decision="hold", lower=0),
            record(4),
        ]
        checks = propose(rows)["checks"]
        for kind, row in zip(
            ("separate_calibration", "rank_regression", "uncertain_gain",
             "replication_review"), rows,
        ):
            matching = [check for check in checks if check["kind"] == kind]
            self.assertEqual(len(matching), 1)
            self.assertEqual(matching[0]["evidence"], [
                {"dataset": row["dataset"], "receipt": row["receipt"]},
            ])
            self.assertTrue(matching[0]["suggestion"].strip())

    def test_rejects_malformed_shape_and_fields(self):
        for value in (None, {}, "records", (), [None], [1]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                propose(value)
        for field in record():
            row = record()
            del row[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                propose([row])
        for changes in (
            {"raw_data": []}, {"decision": "approve"}, {"decision": None},
            {"decision": []}, {"production_authorized": True},
            {"production_authorized": 0}, {"production_authorized": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                propose([record(**changes)])

    def test_hash_validation_and_duplicate_references(self):
        for field in ("dataset", "receipt"):
            for value in (None, 123, "a" * 63, "a" * 65, "A" * 64,
                          "g" * 64, "a" * 64 + "\n"):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    propose([record(**{field: value})])
            with self.subTest(duplicate=field), self.assertRaises(ValueError):
                propose([record(), record(2, **{field: record()[field]})])

    def test_numbers_are_finite_bounded_and_not_booleans(self):
        for field in ("precision_delta", "ap_delta", "brier_delta", "lower"):
            for value in (True, False, None, "0.1", [], float("nan"),
                          float("inf"), -float("inf"), -1.01, 1.01, 10 ** 400):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    propose([record(decision="hold", **{field: value})])
            for value in (-1, 0, 1):
                propose([record(decision="hold", **{field: value})])

    def test_contradictory_replication_is_rejected_even_after_valid_rows(self):
        for changes in (
            {"lower": 0}, {"lower": -0.1}, {"precision_delta": 0},
            {"precision_delta": -0.1}, {"ap_delta": -0.01}, {"brier_delta": 0.01},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                propose([record(), record(2, **changes)])
            self.assertFalse(propose([record(decision="hold", **changes)])[
                "cross_dataset_candidate"
            ])

    def test_pure_deterministic_and_output_does_not_alias_input(self):
        rows = [record(), record(2)]
        original = copy.deepcopy(rows)
        result = propose(rows)
        self.assertEqual(rows, original)
        self.assertEqual(propose(rows), result)
        result["checks"][0]["evidence"][0]["dataset"] = "changed"
        self.assertEqual(rows, original)
        self.assertEqual(propose(rows), propose(original))


if __name__ == "__main__":
    unittest.main()
