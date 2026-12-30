import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "select_path.py"
select_path = runpy.run_path(str(SCRIPT))["select_path"]
ARMS = ("lexical", "hybrid", "structure", "rrf", "anchor")


def batch(**hits):
    return [
        {
            "id": f"case/{i}",
            "group": f"repo-{i % 3}",
            "scorable": True,
            "hits": {arm: int(i in hits.get(arm, ())) for arm in ARMS},
        }
        for i in range(24)
    ]


def cli(data, *args, **env):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPT), *args],
        input=data, text=True, capture_output=True,
        env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
    )


class SelectPathTests(unittest.TestCase):
    def test_cli_scores_against_lexical_and_hashes_original_rows(self):
        rows = batch(lexical=[0, 1, 5], anchor=[0, 2, 4], rrf=[0, 1, 2],
                     hybrid=[1], structure=[0, 2, 3, 6])
        rows[4]["scorable"] = rows[5]["scorable"] = False
        rows[4]["group"] = "r\u00e9po"
        encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
        run = cli(json.dumps({"rows": rows}, ensure_ascii=False))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), {
            "candidate": "structure",
            "results": {
                "anchor": {"fixed": 1, "lost": 1, "net": 0},
                "rrf": {"fixed": 1, "lost": 0, "net": 1},
                "hybrid": {"fixed": 0, "lost": 1, "net": -1},
                "structure": {"fixed": 3, "lost": 1, "net": 2},
            },
            "calibration_sha256": hashlib.sha256(encoded).hexdigest(),
        })
        self.assertEqual(run.stdout, cli(json.dumps({"rows": rows}, sort_keys=True)).stdout)

    def test_fewer_losses_breaks_equal_net_before_priority(self):
        rows = batch(lexical=[0], anchor=[1, 2], hybrid=[0, 1])
        self.assertEqual(select_path(rows)["candidate"], "hybrid")

    def test_priority_on_exact_ties(self):
        order = ("anchor", "rrf", "hybrid", "structure")
        for i, winner in enumerate(order):
            rows = batch(**{arm: [0] for arm in order[i:]})
            self.assertEqual(select_path(rows)["candidate"], winner)

    def test_negative_best_net_still_selects_candidate(self):
        result = select_path(batch(lexical=[0, 1], rrf=[1]))
        self.assertEqual(result["candidate"], "rrf")
        self.assertEqual(result["results"]["rrf"]["net"], -1)

    def test_rejects_wrong_count_and_invalid_rows(self):
        rows = batch()
        for bad in (None, {}, rows[:-1], rows + [{**rows[0], "id": "extra"}]):
            with self.assertRaises(ValueError):
                select_path(bad)
        for change in ({"id": rows[1]["id"]}, {"id": 1}, {"group": ""},
                       {"group": None}, {"scorable": 1}, {"extra": 1}, {"hits": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                select_path([{**rows[0], **change}, *rows[1:]])

    def test_validates_hits_even_when_not_scorable(self):
        rows = batch()
        rows[0]["scorable"] = False
        for value in (True, False, 1.0, -1, 2, "0", None):
            rows[0]["hits"]["anchor"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_path(rows)

    def test_cli_fails_closed(self):
        data = json.dumps({"rows": batch()})
        duplicate = data.replace('"rrf": 0', '"rrf": 1, "rrf": 0', 1)
        for run in (cli(duplicate), cli(data + data), cli(data, "--override"),
                    cli(json.dumps({"rows": batch(), "active": "anchor"})),
                    cli('{"rows":[]}'), cli(data, NODE_ENV="production"),
                    cli(data, NOX_DEPLOY_LEARNING="1")):
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")


if __name__ == "__main__":
    unittest.main()
