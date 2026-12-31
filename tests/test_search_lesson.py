import unittest

from tools import search_lesson as study


class SearchLessonTest(unittest.TestCase):
    def test_adverse_rule_veto_even_when_key_order_changes(self):
        history = [dict(context=dict(a=str(i % 2), b=str(i % 3)), rewards=[1, 0]) for i in range(180)]
        first = study.propose(history)
        fields, horizon, weight = first["candidate"][2]
        prior = dict(rule=(fields[::-1], horizon, weight), receipt="a"*64, losses=1)
        next_round = study.propose(history, first["parent"], [prior])
        self.assertNotIn(first["candidate"][2], next_round["candidate"])
        self.assertEqual(len(next_round["candidate"]), 6)
        self.assertEqual(next_round["prior_reviews"], [prior["receipt"]])
        self.assertEqual(next_round["parent"], first["parent"])
        self.assertFalse(next_round["production_authorized"])
        with self.assertRaises(ValueError):
            study.search(history, history, first["candidate"])

    def test_unseen_context_backs_off_without_eval_labels(self):
        rows = [dict(context=dict(a="seen"), rewards=[0, 1])] * 30
        self.assertEqual(study.predict(rows, [dict(context=dict(a="new"))], (("a",), 28, 0)), [1])
        with self.assertRaises(ValueError):
            study.propose(rows)
