import copy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "dev_probe_proposal.py"
propose = runpy.run_path(str(SCRIPT))["propose"]
DEFAULT = dict.fromkeys(("available_total", "none", "single", "pair", "dense_context", "dense"), "adaptive")


def rows(scope="pair", count=20, **gains):
    return [
        {"scope": scope, "arms": [1, 1, 1],
         "hits": {a: int(i < gains.get(a, 0))
                  for a in ("adaptive", "keep", "lead", "total", "lexical", "adjacent")}}
        for i in range(count)
    ]


def cli(data, **env):
    return subprocess.run([sys.executable, "-I", str(SCRIPT)], input=data, text=True,
                          capture_output=True, env={**os.environ, "NODE_ENV": "development",
                                                    "NOX_DEPLOY_LEARNING": "0", **env})


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.state = {"active": DEFAULT.copy(), "denied": [], "trial": None, "ancestors": []}

    def test_thresholds_and_losses(self):
        self.assertEqual(propose([], self.state), {"trial": None, "alternatives": []})
        history = rows(count=19, lead=5) + rows("none", lead=1)
        history += rows("single", lead=10)
        history[-1]["hits"]["adaptive"] = 1
        result = propose(history, self.state)
        self.assertIsNone(result["trial"])
        lead = {a["scope"]: a for a in result["alternatives"] if a["action"] == "lead"}
        self.assertEqual(lead["pair"]["reasons"], ["insufficient_cases"])
        self.assertEqual(lead["none"]["reasons"], ["insufficient_fixes"])
        self.assertEqual(lead["single"], dict(scope="single", action="lead", cases=20,
                                              fixed=10, lost=1, reasons=["regression"]))

    def test_policy_hash_and_blocked_action_veto_without_mutation(self):
        # NOX policy.key for the default policy with pair -> total.
        self.state["denied"] = ["f7a6e3cd960ae83f71fcbe4cb1576d6f53d596cf2c8630103a07fc4c641db64b"]
        self.state["blocked_actions"] = [["pair", "lexical"]]
        history = rows(total=5, lexical=4, lead=2)
        before = copy.deepcopy((history, self.state))
        result = propose(history, self.state)
        self.assertEqual((history, self.state), before)
        self.assertEqual(result["trial"], {"policy": {**DEFAULT, "pair": "lead"}, "phase": "shadow",
                                           "scope": "pair", "training_fixes": 2, "training_cases": 20})
        reasons = {a["action"]: a["reasons"] for a in result["alternatives"]}
        self.assertEqual(reasons["total"], ["denied_policy"])
        self.assertEqual(reasons["lexical"], ["blocked_action"])
        self.assertNotIn("lead", reasons)

    def test_cli_uses_active_hits_then_max_fixes_cases_scope_action(self):
        self.state["active"]["pair"] = "lead"
        history = rows("pair", 21, lead=1, lexical=4, total=4)
        history += rows("single", 20, total=3) + rows("none", 21, total=3) + rows("dense", 30, total=2)
        run = cli(json.dumps({"state": self.state, "history": history}))
        self.assertEqual(run.returncode, 0, run.stderr)
        output = json.loads(run.stdout)
        self.assertEqual(output["trial"], {"policy": {**DEFAULT, "pair": "total"}, "phase": "shadow",
                                           "scope": "pair", "training_fixes": 3, "training_cases": 21})
        self.assertEqual(sum(a["reasons"] == ["lower_rank"] for a in output["alternatives"]), 4)

    def test_cli_rejects_invalid_requests_and_production(self):
        row = rows(count=1)[0]
        for bad in [{"scope": "other"}, {"arms": [0]}, {"hits": {"adaptive": 0}},
                    {"hits": {**row["hits"], "keep": True}}, {"hits": {**row["hits"], "total": 2}}]:
            with self.assertRaises(ValueError):
                propose([{**row, **bad}], self.state)
        for bad in [{"active": {**DEFAULT, "dense": "other"}}, {"denied": ["bad"]},
                    {"blocked_actions": [["other", "keep"]]}]:
            with self.assertRaises(ValueError):
                propose([], {**self.state, **bad})
        valid = json.dumps({"state": self.state, "history": []})
        for run in (cli(valid + valid), cli(valid, NODE_ENV="production"), cli(valid, NOX_DEPLOY_LEARNING="1")):
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, "")
