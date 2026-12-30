import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "repair_lesson.py"
propose = runpy.run_path(str(SCRIPT))["propose"]
ABSTAIN = {"proposal": None, "production_authorized": False}


def runs():
    rows = [
        dict(strategy=name, candidate_sha256=digit * 64, checks_sha256="f" * 64,
             upstream=[True] * 13, invariants=[True, True])
        for name, digit in zip(("unchanged", "scaled_even", "always_even"), "abc")
    ]
    rows[0]["upstream"][0] = False
    rows[2]["invariants"][1] = False
    return rows


def cli(data, **env):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT)], input=data, text=True, capture_output=True,
        env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
    )


class RepairLessonTests(unittest.TestCase):
    def test_unique_winner_and_diagnostic_contract(self):
        rows = runs()
        result = cli(json.dumps({"runs": rows}))
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(set(output), {"proposal", "production_authorized"})
        self.assertIs(output["production_authorized"], False)
        lesson = output["proposal"]
        self.assertEqual(set(lesson), {"strategy", "candidate_sha256", "lesson", "guardrails"})
        self.assertEqual(lesson["strategy"], "scaled_even")
        self.assertEqual(lesson["candidate_sha256"], rows[1]["candidate_sha256"])
        self.assertIn("scaling", lesson["lesson"])
        self.assertTrue(lesson["guardrails"])
        for statement in [lesson["lesson"], *lesson["guardrails"]]:
            self.assertIsInstance(statement, str)
            self.assertTrue(statement.strip())
            self.assertNotRegex(statement, r"\d")

    def test_invariant_only_failure_and_always_even_winner(self):
        rows = runs()
        rows[0]["upstream"][0] = True
        rows[0]["invariants"][0] = False
        rows[1]["upstream"][-1] = False
        rows[2]["invariants"][1] = True
        winner = propose(rows)["proposal"]
        self.assertEqual(winner["strategy"], "always_even")
        self.assertEqual(winner["candidate_sha256"], rows[2]["candidate_sha256"])
        self.assertIn("unscaled", winner["lesson"])

    def test_abstains_on_green_baseline_tie_partial_fix_or_regression(self):
        for index, group, position, value in [
            (0, "upstream", 0, True), (2, "invariants", 1, True),
            (1, "upstream", 0, False), (1, "upstream", 12, False),
            (1, "invariants", 0, False),
        ]:
            rows = runs()
            rows[index][group][position] = value
            with self.subTest(index=index, group=group, position=position):
                self.assertEqual(propose(rows), ABSTAIN)
        rows = runs()
        rows[0]["upstream"][1] = rows[1]["upstream"][1] = False
        self.assertEqual(propose(rows), ABSTAIN)

    def test_rejects_invalid_or_incomparable_rows_even_on_losing_run(self):
        for patch in [
            {"strategy": "scaled_even"}, {"strategy": "other"}, {"code": "ignored"},
            {"candidate_sha256": "a" * 64}, {"candidate_sha256": "g" * 64},
            {"checks_sha256": "e" * 64}, {"checks_sha256": None},
            {"upstream": [True] * 12}, {"upstream": [True] * 14},
            {"upstream": [True] * 12 + [1]}, {"invariants": [True, "false"]},
            {"invariants": [True]}, {"invariants": None},
        ]:
            rows = runs()
            rows[2].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                propose(rows)

    def test_rejects_wrong_order_missing_fields_and_empty_evidence(self):
        rows = runs()
        for bad in (None, {}, rows[:2], rows + rows[:1], rows[::-1], rows[:2] + [None]):
            with self.assertRaises(ValueError):
                propose(bad)
        del rows[1]["checks_sha256"]
        with self.assertRaises(ValueError):
            propose(rows)
        with self.assertRaises(ValueError):
            propose([{**row, "invariants": []} for row in runs()])

    def test_cli_rejects_invalid_json_shape_and_production(self):
        data = json.dumps({"runs": runs()})
        duplicate = data.replace('"strategy":', '"strategy": "other", "strategy":', 1)
        for result in (cli(duplicate), cli(data + data), cli("[]"),
                       cli(json.dumps({"runs": runs(), "extra": True})),
                       cli(data, NODE_ENV="production"), cli(data, NOX_DEPLOY_LEARNING="1")):
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("repair_lesson:", result.stderr)


if __name__ == "__main__":
    unittest.main()
