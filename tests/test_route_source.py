"""Synthetic tests for offline routing, validation, and the isolated CLI."""

import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "route_source.py"
route_source = runpy.run_path(str(SCRIPT))["route_source"]


def sample(bucket="symbol", support=5, repos=3, hits=(1, 3, 2), losses=(0, 0)):
    return {
        "targets": [{"id": "case-1", "bucket": bucket}],
        "recalls": [{"id": "case-1", "support": support, "repos": repos,
                     "hits": dict(zip(("hybrid", "semantic", "graph"), hits)),
                     "losses": dict(zip(("semantic", "graph"), losses))}],
    }


def cli(data, *args):
    return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *args],
                          input=data, text=True, capture_output=True, timeout=10)


class RouteSourceTests(unittest.TestCase):
    def test_defaults_and_thresholds(self):
        for bucket, expected in (("symbol", "semantic"), ("location", "hybrid"),
                                 ("general", "graph")):
            for support, repos in ((4, 3), (5, 2), (0, 0)):
                with self.subTest(bucket=bucket, support=support, repos=repos):
                    route = route_source(sample(bucket, support, repos, (0, 0, 0)))["routes"][0]
                    self.assertEqual(route["arm"], expected)
                    self.assertTrue(route["reason"].startswith("default:"))

    def test_learning_and_ties(self):
        for hits, losses, expected in (
            ((5, 4, 3), (0, 0), "hybrid"),
            ((1, 5, 2), (3, 0), "semantic"),
            ((1, 2, 5), (0, 3), "graph"),
            ((1, 4, 4), (2, 1), "graph"),
            ((1, 4, 4), (1, 2), "semantic"),
            ((4, 4, 4), (0, 0), "hybrid"),
            ((1, 4, 4), (0, 0), "semantic"),
            ((0, 0, 0), (0, 0), "hybrid"),
        ):
            with self.subTest(hits=hits, losses=losses):
                result = route_source(sample(hits=hits, losses=losses))["routes"][0]
                self.assertEqual(result["arm"], expected)
                self.assertTrue(result["reason"].startswith("recall:"))

    def test_order_empty_and_no_mutation(self):
        self.assertEqual(route_source({"targets": [], "recalls": []}), {"routes": []})
        request = sample()
        second = sample("general", 0, 0, (0, 0, 0))
        for key in request:
            second[key][0]["id"] = "case-2"
            request[key].extend(second[key])
        before = copy.deepcopy(request)
        result = route_source(request)
        self.assertEqual([r["id"] for r in result["routes"]], ["case-1", "case-2"])
        self.assertEqual(request, before)

    def test_invalid_structure(self):
        bad_inputs = [None, [], {}, {"targets": [], "recalls": {}},
                      {"targets": [{}], "recalls": []}]
        for section, changes in (
            ("targets", ({"id": ""}, {"id": 1}, {"bucket": "unknown"},
                         {"bucket": []}, {"extra": 1})),
            ("recalls", ({"id": "other"}, {"hits": {}}, {"losses": {}},
                         {"repos": 6}, {"extra": 1})),
        ):
            for change in changes:
                request = sample()
                request[section][0].update(change)
                bad_inputs.append(request)
        duplicate = sample()
        for section in duplicate:
            duplicate[section] *= 2
        bad_inputs.append(duplicate)
        for request in bad_inputs:
            with self.subTest(request=request), self.assertRaises(ValueError):
                route_source(request)

    def test_invalid_counts_even_below_threshold(self):
        for field in ("support", "repos", "hits", "losses"):
            for value in (True, False, -1, 1.0, "1", None, 6):
                if field == "support" and value == 6:
                    continue
                request = sample(support=3, repos=2)
                row = request["recalls"][0]
                if field in ("hits", "losses"):
                    row[field]["semantic"] = value
                else:
                    row[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    route_source(request)

    def test_cli_deterministic(self):
        request = sample()
        first = cli(json.dumps(request))
        second = cli(json.dumps(request, sort_keys=True))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, second.stdout)
        self.assertEqual(json.loads(first.stdout), route_source(request))

    def test_cli_rejects_invalid_json_and_arguments(self):
        valid = json.dumps(sample())
        for data, args in (("{", ()), (valid + valid, ()),
                           ('{"targets":[],"targets":[],"recalls":[]}', ()),
                           (valid.replace('"support": 5', '"support": NaN'), ()),
                           (valid, ("--activate",)),
                           (valid.replace('"semantic": 3', '"semantic": 3,"semantic": 2'), ())):
            with self.subTest(data=data, args=args):
                result = cli(data, *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("route_source:", result.stderr)


if __name__ == "__main__":
    unittest.main()
