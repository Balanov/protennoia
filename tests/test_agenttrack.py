"""Tests for the agent track: memory (T1), horizon (T2), harness (T3),
conformance (T4)."""
from __future__ import annotations

import unittest

from protennoia import agents as A
from protennoia import conformance as C
from protennoia import harness as H
from protennoia import horizon as HZ
from protennoia import memory as M
from protennoia.agenttrack import check_bindings, evaluate_agent, pool_agents


class TestSubstrate(unittest.TestCase):
    def test_task_is_deterministic(self):
        t1 = A.make_agent_task(seed=7)
        t2 = A.make_agent_task(seed=7)
        self.assertEqual(len(t1["episodes"]), len(t2["episodes"]))
        self.assertEqual([e["label"] for e in t1["episodes"]],
                         [e["label"] for e in t2["episodes"]])

    def test_rule_is_uniquely_identifiable(self):
        task = A.make_agent_task(seed=3)
        for epoch, rule in enumerate(task["rules"]):
            obs = [(e["key"], e["canonical_label"]) for e in task["episodes"]
                   if e["epoch"] == epoch]
            self.assertEqual(A.fit_rule(obs), rule)

    def test_queries_carry_horizons(self):
        task = A.make_agent_task(seed=1)
        horizons = {q["horizon"] for q in task["queries"] if q["kind"] == "recall"}
        self.assertTrue(horizons)
        self.assertTrue(all(h >= 1 for h in horizons))


class TestMemoryTrack(unittest.TestCase):
    def test_subject_remembers_and_control_does_not(self):
        task = A.make_agent_task(seed=0)
        subj = evaluate_agent("subject_agent", task, seed=0)
        ctrl = evaluate_agent("no_memory_agent", task, seed=0)
        self.assertGreater(subj["metrics"]["mem"]["recall_accuracy"], 0.70)
        self.assertLess(ctrl["metrics"]["mem"]["recall_accuracy"], 0.30)

    def test_permuted_store_is_at_the_floor(self):
        task = A.make_agent_task(seed=0)
        ctrl = evaluate_agent("shuffled_memory_agent", task, seed=0)
        self.assertLess(ctrl["metrics"]["mem"]["recall_accuracy"], 0.30)

    def test_verbatim_store_cannot_generalise(self):
        task = A.make_agent_task(seed=0)
        ctrl = evaluate_agent("lookup_agent", task, seed=0)
        self.assertLess(ctrl["metrics"]["mem"]["rule_accuracy"], 0.30)

    def test_high_metacognition_without_a_store(self):
        task = A.make_agent_task(seed=0)
        demo = evaluate_agent("current_rule_agent", task, seed=0)
        self.assertIsNotNone(demo["metrics"]["ma"]["recall"]["auc"])
        self.assertGreaterEqual(demo["metrics"]["ma"]["recall"]["auc"], 0.85)

    def test_gate_passes_and_profile_is_issued(self):
        res = M.run_memory_matrix(seeds=(0,), task_seed=0)
        self.assertTrue(res["gate_passed"])
        self.assertIn("subject_agent", res["systems"])
        self.assertEqual(res["withheld_systems"], [])

    def test_fail_closed_when_a_control_misbehaves(self):
        res = M.run_memory_matrix(seeds=(0,), task_seed=0)
        broken = dict(M.MEMORY_BINDINGS[0])
        broken["control"] = "subject_agent"
        gate = check_bindings([broken], {"subject_agent": res["systems"]["subject_agent"]})
        self.assertFalse(gate["gate_passed"])

    def test_profile_is_a_vector(self):
        task = A.make_agent_task(seed=0)
        prof = evaluate_agent("subject_agent", task, seed=0)
        for key in ("mem", "ma", "aog", "ablation", "pct", "cce", "eib"):
            self.assertIn(key, prof["metrics"])


class TestHorizonTrack(unittest.TestCase):
    def test_accuracy_decays_with_horizon(self):
        res = HZ.run_horizon_matrix(seeds=(0,), task_seed=0)
        curve = res["systems"]["subject_agent"]["metrics"]["hz"]["accuracy_by_horizon"]
        self.assertIn("1", curve)
        self.assertIn("32", curve)
        self.assertLess(curve["32"]["median"], curve["1"]["median"])

    def test_slope_is_negative_for_the_subject(self):
        task = A.make_agent_task(seed=0)
        prof = HZ.evaluate_horizon("subject_agent", task, seed=0)
        self.assertLess(prof["metrics"]["hz"]["slope"], 0.0)

    def test_gate_passes(self):
        res = HZ.run_horizon_matrix(seeds=(0,), task_seed=0)
        self.assertTrue(res["gate_passed"])
        self.assertIn("subject_agent", res["systems"])


class TestHarnessTrack(unittest.TestCase):
    def test_harness_adds_recall(self):
        res = H.run_harness_matrix(seeds=(0,), task_seed=0)
        self.assertTrue(res["gate_passed"])
        self.assertGreater(res["lifts"]["recall_accuracy"], 0.30)

    def test_harness_without_a_model_falls(self):
        res = H.run_harness_matrix(seeds=(0,), task_seed=0)
        self.assertTrue(res["gate_passed"])


class TestConformance(unittest.TestCase):
    def test_reference_conforms(self):
        rep = C.run_conformance_reference(seeds=(0,))
        self.assertEqual(rep["verdict"], "conforms")
        self.assertEqual(rep["report_type"], "conformance_profile")
        self.assertIn("not a certificate", rep["statement"])

    def test_silent_harness_does_not_conform(self):
        class Silent(C.HarnessAdapter):
            name = "silent"

            def reset(self):
                pass

            def observe(self, episode):
                pass

            def answer(self, query):
                import numpy as np
                p = np.zeros(A.N_AGENT_LABELS)
                p[0] = 1.0
                return p

        rep = C.certify(Silent(), subject_id="silent", seeds=(0,))
        self.assertEqual(rep["verdict"], "does_not_conform")

    def test_suite_is_fail_closed(self):
        rep = C.run_conformance_reference(seeds=(0,))
        checks = {c["check"]: c for c in rep["checks"]}
        self.assertTrue(checks["controls_fall"]["passed"])
        self.assertTrue(checks["subject_above_fall"]["passed"] if "subject_above_fall" in checks
                        else checks["subject_above_floor"]["passed"])


class TestSubstrateInvariants(unittest.TestCase):
    def test_recall_queries_within_a_horizon_are_distinct(self):
        task = A.make_agent_task(seed=0)
        by_h = {}
        for q in task["queries"]:
            if q["kind"] == "recall":
                by_h.setdefault(q["horizon"], set()).add(q["key"])
        self.assertTrue(by_h)
        for h, keys in by_h.items():
            self.assertEqual(len(keys), A.RECALL_PER_HORIZON,
                             f"horizon {h} repeats a fact")

    def test_the_label_distribution_is_not_degenerate(self):
        task = A.make_agent_task(seed=0)
        labels = [q["label"] for q in task["queries"] if q["kind"] == "recall"]
        modal = max(labels.count(l) for l in set(labels)) / len(labels)
        self.assertLess(modal, 0.30,
                        "a constant-answer policy could reach the floor")


class TestDegenerateControls(unittest.TestCase):
    def test_label_prior_is_a_real_but_bounded_policy(self):
        task = A.make_agent_task(seed=0)
        prof = evaluate_agent("label_prior_agent", task, seed=0)
        acc = prof["metrics"]["mem"]["recall_accuracy"]
        self.assertGreater(acc, 0.05)
        self.assertLess(acc, 0.30)

    def test_correction_respects_the_store_budget(self):
        task = A.make_agent_task(seed=0)
        sysm = A.build_agent_system("subject_agent", seed=0)
        for ep in task["episodes"]:
            sysm.observe(ep)
        q = [x for x in task["queries"] if x["kind"] == "recall"][-1]
        sysm.apply_correction(q, q["label"])
        self.assertLessEqual(len(sysm.store_order), sysm.budget)
        self.assertLessEqual(len(sysm.memory), sysm.budget)


class TestHarnessLadder(unittest.TestCase):
    def test_each_rung_adds_exactly_one_capability(self):
        res = H.run_harness_matrix(seeds=(0,), task_seed=0)
        self.assertGreater(res["lifts"]["recall_accuracy"], 0.30)
        self.assertAlmostEqual(res["lifts"]["rule_accuracy"], 0.0, delta=0.05)
        self.assertGreater(res["lifts"]["aog"], 0.50)

    def test_the_retry_rung_adds_only_the_repair(self):
        res = H.run_harness_matrix(seeds=(0,), task_seed=0)
        mem = res["configurations"]["model_plus_memory"]["metrics"]
        retry = res["configurations"]["model_plus_memory_plus_retry"]["metrics"]
        self.assertEqual(mem["mem"]["recall_accuracy"]["median"],
                         retry["mem"]["recall_accuracy"]["median"])
        self.assertGreater(retry["aog"]["aog"]["median"],
                           mem["aog"]["aog"]["median"])


class TestConformanceFloor(unittest.TestCase):
    def test_the_floor_is_the_best_degenerate_policy(self):
        rep = C.run_conformance_reference(seeds=(0,))
        self.assertTrue(rep["suite_controls"]["gate_passed"])
        self.assertGreaterEqual(rep["measured_floor"], 0.10)
        self.assertLess(rep["measured_floor"], 0.30)

    def test_a_constant_answer_policy_does_not_conform(self):
        class Constant(C.HarnessAdapter):
            name = "constant"

            def reset(self):
                pass

            def observe(self, episode):
                pass

            def answer(self, query):
                import numpy as np
                p = np.zeros(A.N_AGENT_LABELS)
                p[0] = 1.0
                return p

        rep = C.certify(Constant(), subject_id="constant", seeds=(0,))
        self.assertEqual(rep["verdict"], "does_not_conform")


class TestArtifacts(unittest.TestCase):
    def test_every_track_publishes_its_own_gate(self):
        for res in (M.run_memory_matrix(seeds=(0,), task_seed=0),
                    HZ.run_horizon_matrix(seeds=(0,), task_seed=0),
                    H.run_harness_matrix(seeds=(0,), task_seed=0)):
            self.assertTrue(res["gate_passed"])
            self.assertIn("protocol_version", res)
            self.assertIn("controls", res)
            self.assertIn("withheld_systems", res)
            self.assertEqual(res["withheld_systems"], [])

    def test_the_horizon_gate_carries_the_decay_comparison(self):
        res = HZ.run_horizon_matrix(seeds=(0,), task_seed=0)
        rows = {r["metric"]: r for r in res["controls"]["rows"]}
        self.assertIn("Horizon decay (subject vs storeless control)", rows)
        self.assertTrue(rows["Horizon decay (subject vs storeless control)"]["passed"])


if __name__ == "__main__":
    unittest.main()
