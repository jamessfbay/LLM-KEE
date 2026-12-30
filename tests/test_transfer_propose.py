import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "transfer_propose.py"
propose = runpy.run_path(str(SCRIPT))["propose"]
ARMS = ("baseline", "lexical", "structure", "hybrid", "coverage")


def rows(**hits):
    return [
        {"id": f"id/{i}", "group": f"group:{i % 4}",
         "hits": {arm: int(i in hits.get(arm, ())) for arm in ARMS}}
        for i in range(20)
    ]


def cli(data, **env):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT)], input=data, text=True, capture_output=True,
        env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
    )


class TransferTests(unittest.TestCase):
    def test_minimum_history_and_rebasing_against_active(self):
        history = rows(lexical=[0, 1, 4], hybrid=[3])
        short = propose(history[:-1], "hybrid", [])
        self.assertIsNone(short["candidate"])
        self.assertEqual(short["alternatives"][1]["reasons"], ["insufficient_history"])

        result = propose(history, "hybrid", [])
        self.assertEqual(result["candidate"], "lexical")
        self.assertEqual([a["arm"] for a in result["alternatives"]], list(ARMS))
        self.assertEqual(result["alternatives"][1], dict(
            arm="lexical", cases=20, fixes=3, losses=1, net_fixes=2,
            gain_groups=2, loss_groups=1, score=3, reasons=[],
        ))
        self.assertIn("active", result["alternatives"][3]["reasons"])

    def test_net_fixes_and_net_group_gains_are_independent_gates(self):
        history = rows(baseline=[5], lexical=[0, 2], structure=[0, 1, 4])
        result = propose(history, "baseline", [])
        self.assertIsNone(result["candidate"])
        self.assertEqual(result["alternatives"][1]["reasons"], ["insufficient_net_fixes"])
        # The fix at row 1 is canceled by the loss at row 5 in the same group.
        self.assertEqual(result["alternatives"][2]["reasons"], ["insufficient_gain_groups"])

    def test_stability_blocking_and_arm_order(self):
        history = rows(lexical=[0, 1, 4], structure=[0, 1, 2], hybrid=[0, 1, 2],
                       coverage=range(20))
        result = propose(history, "baseline", ["coverage"])
        self.assertEqual(result["candidate"], "structure")
        self.assertEqual(result, propose(history[::-1], "baseline", ["coverage"]))
        self.assertEqual([a["reasons"] for a in result["alternatives"][1:]],
                         [["lower_rank"], [], ["lower_rank"], ["blocked"]])
        self.assertIsNone(propose(history, "baseline", list(ARMS[1:]))["candidate"])

    def test_rejects_bad_rows_even_with_short_history(self):
        row = rows()[0]
        for hit in [True, False, 1.0, 0.0, 2, -1, "1", None]:
            with self.subTest(hit=hit), self.assertRaises(ValueError):
                propose([{**row, "hits": {**row["hits"], "baseline": hit}}], "baseline", [])
        for bad in [{"id": ""}, {"group": ""}, {"id": 1}, {"group": None},
                    {"hits": {}}, {"hits": {**row["hits"], "unknown": 1}}, {"extra": 1}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                propose([{**row, **bad}], "baseline", [])
        with self.assertRaises(ValueError):
            propose([row, {**row, "group": "other"}], "baseline", [])

    def test_cli_contract_and_development_guards(self):
        request = dict(history=rows(baseline=[0, 1]), active="coverage", blocked=[])
        data = json.dumps(request)
        run = cli(data)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), propose(**request))
        self.assertEqual(json.loads(run.stdout)["candidate"], "baseline")
        for bad in [{"active": "unknown"}, {"blocked": ["unknown"]}, {"blocked": "hybrid"},
                    {"blocked": ["hybrid", "hybrid"]}, {"history": {}}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                propose(**{**request, **bad})
        duplicate = data.replace('"baseline": 1', '"baseline": 0, "baseline": 1', 1)
        for run in (cli(duplicate), cli(data + data), cli(json.dumps({**request, "extra": 1})),
                    cli(data, NODE_ENV="production"), cli(data, NOX_DEPLOY_LEARNING="1")):
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")


if __name__ == "__main__":
    unittest.main()
