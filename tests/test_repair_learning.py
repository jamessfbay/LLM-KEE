"""Offline tests for regression-check hypotheses."""

import copy
import itertools
import unittest

from tools.repair_learning import propose


def row(case, repo="owner/one", outcome="first", tags=None,
        language="go", evidence="a" * 64):
    return {
        "case": case,
        "repo": repo,
        "language": language,
        "outcome": outcome,
        "evidence": evidence,
        "scope": "package",
        "failure_tags": ["scope_binding"] if tags is None else tags,
    }


class ProposeTests(unittest.TestCase):
    def test_exact_output_and_input_preservation(self):
        rows = [row("z"), row("a", "owner/two", "model_retry",
                              language="rust", evidence="b" * 64)]
        original = copy.deepcopy(rows)
        self.assertEqual(propose(iter(rows)), [{
            "tag": "scope_binding",
            "cases": ["a", "z"],
            "languages": ["go", "rust"],
            "evidence": ["a" * 64, "b" * 64],
            "status": "proposed",
            "production_authorized": False,
            "check": "Check that names resolve to the intended scope, including "
                     "nested scopes and shadowed bindings.",
        }])
        self.assertEqual(rows, original)

    def test_requires_two_distinct_successful_repositories(self):
        rows = [row("a"), row("b"),
                row("c", "owner/two", "assisted_retry"),
                row("d", "owner/three", "unverified")]
        self.assertEqual(propose(rows), [])
        rows.append(row("e", "owner/two"))
        result = propose(rows)[0]
        self.assertEqual(result["cases"], ["a", "b", "e"])
        self.assertEqual(result["evidence"], ["a" * 64])
        self.assertEqual(result["languages"], ["go"])

    def test_failed_outcome_veto_is_tag_specific_and_order_independent(self):
        tags = ["scope_binding", "value_shape"]
        rows = [row("a", tags=tags), row("b", "owner/two", tags=tags),
                row("c", outcome="failed")]
        for permutation in itertools.permutations(rows):
            result = propose(permutation)
            self.assertEqual([item["tag"] for item in result], ["value_shape"])
            self.assertEqual(result[0]["cases"], ["a", "b"])

    def test_all_templates_unknown_tags_and_determinism(self):
        tags = ["value_shape", "unknown_tag", "scope_binding",
                "regression_feedback", "comment_rendering"]
        rows = [row("z", tags=tags), row("a", "owner/two", tags=tags)]
        result = propose(rows)
        self.assertEqual([item["tag"] for item in result],
                         sorted(set(tags) - {"unknown_tag"}))
        self.assertEqual(len({item["check"] for item in result}), 4)
        for item in result:
            self.assertTrue(item["check"].startswith("Check that "))
        self.assertEqual(result, propose(reversed(rows)))

    def test_duplicate_cases_rejected_even_when_ignored(self):
        with self.assertRaises(ValueError):
            propose([row("a", tags=[]),
                     row("a", "owner/two", "unverified", tags=["unknown"])])

    def test_invalid_outcome_rejected_even_without_known_tags(self):
        for outcome in ("success", "FIRST", "", None):
            with self.subTest(outcome=outcome), self.assertRaises(ValueError):
                propose([row("a", outcome=outcome, tags=[])])

    def test_empty_and_unknown_only(self):
        self.assertEqual(propose([]), [])
        self.assertEqual(propose([row("a", tags=["unknown"]),
                                  row("b", "owner/two", tags=["unknown"])]), [])


if __name__ == "__main__":
    unittest.main()
