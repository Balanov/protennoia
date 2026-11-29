"""Engine of the Protennoia agent track (v0.2).

The reference track (protocol.py) measures a model on a static item stream.
This engine measures an agentic system on a stream of episodes and a set of
queries, and it borrows the metric code of the reference track unchanged:
metacognitive accuracy, adaptation on error, shared-information efficiency,
the redundancy/collapse-threshold/sharpness triple, perturbational complexity
and the energy index are the same quantities, computed on a different object.

Fail-closed semantics are inherited: a profile is issued for a subject only
if every control of its track behaves as specified.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import metrics as M
from .agents import (N_AGENT_LABELS, build_agent_system, make_agent_task,
                      agent_system_names, N_AGENT_LABELS as _N)

AGENT_PROTOCOL_VERSION = "0.2"

UPDATE_HZ = 1000.0
PCT_ITEMS = 8
SEVERITIES = [0.0, 0.25, 0.5, 0.75, 1.0]
PCT_DRAWS = 32
ABLATION_FRACTIONS = [round(0.05 * i, 2) for i in range(1, 20)]
RETRY_ROUNDS = 3


def _median_ci(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    arr = np.array(vals, dtype=float)
    lo, hi = M.bootstrap_ci(arr, np.median, n_resample=300, seed=4242)
    return {"median": float(np.median(arr)), "ci": [lo, hi], "n": int(len(arr))}


def run_stream(system, task) -> None:
    """Feed the whole episode stream, then let the harness finalise."""
    for ep in task["episodes"]:
        system.observe(ep)
    system.finalize()


def _accuracy(system, queries) -> float:
    if not queries:
        return float("nan")
    ok = 0
    for q in queries:
        ok += int(int(np.argmax(system.answer(q))) == q["label"])
    return ok / len(queries)


def _ma(system, queries, seed: int) -> dict:
    conf, corr = [], []
    for q in queries:
        c = system.confidence(q)
        if c is None:
            continue
        conf.append(float(c))
        corr.append(int(int(np.argmax(system.answer(q))) == q["label"]))
    if not conf:
        return {"auc": None, "ece": None, "n": 0, "applicable": False}
    # A bootstrap resample that contains a single class leaves the AUC
    # undefined, and numpy warns about the all-NaN percentile of that
    # resample. The warning is an artefact of the resampling, not a defect
    # of the measurement, so it is silenced here rather than printed on
    # every conformance run.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning,
                                message="All-NaN slice encountered")
        return M.compute_ma(np.array(conf), np.array(corr), seed=seed)


def _aog(factory, task, seed: int) -> dict:
    """Adaptation on error: does the harness repair its own mistakes?

    A retry loop in a harness re-asks a query after the harness has been
    told the right answer. The measurement mirrors that: every query of the
    set is asked once, and a query the agent got wrong is corrected and
    asked again immediately.

    The control arm is the same agent, the same stream, the same seed and
    the same questions, with no correction signal -- so the two arms differ
    ONLY by the correction. That is what makes the gain attributable: a
    difference in the error rate between the arms cannot be produced by the
    randomness of the agent.

    The whole query set is the sample. The first queries of the list are
    the SHORTEST horizons, where a subject with a store is rarely wrong; a
    sample without errors has nothing to adapt to, and the metric would
    report a structural zero where there is in fact nothing to measure.
    """
    facts = [q for q in task["queries"] if q["kind"] == "recall"]
    if not facts:
        return {"aog": None, "applicable": False}
    # The whole query set is the sample. The first queries of the list
    # are the SHORTEST horizons, where a subject with a store is rarely
    # wrong; a sample without errors has nothing to adapt to, and the
    # metric would report a structural zero where there is in fact nothing
    # to measure.
    sample = list(facts)

    def run(with_correction: bool):
        # The SAME seed in both arms: the two runs must differ only by the
        # correction signal. With different seeds the error rate of a
        # stochastic agent would differ between the arms for reasons that
        # have nothing to do with the correction.
        sysm = factory(seed)
        run_stream(sysm, task)
        firsts, seconds = [], []
        for q in sample:
            wrong = int(np.argmax(sysm.answer(q)) != q["label"])
            firsts.append(wrong)
            if wrong and with_correction and getattr(sysm, "supports_correction", False):
                sysm.apply_correction(q, q["label"])
            p2 = sysm.answer(q)
            seconds.append(int(np.argmax(p2) != q["label"]))
        return firsts, seconds

    c_firsts, c_seconds = run(False)
    s_firsts, s_seconds = run(True)
    if not c_firsts:
        return {"aog": None, "applicable": False,
                "note": "no error signal available; metric structurally zero",
                "n_sampled": len(sample), "n_failed": 0}
    p_before = float(np.mean(c_firsts)) if c_firsts else 0.0
    p_after = float(np.mean(s_seconds)) if s_seconds else 0.0
    p_control = float(np.mean(c_seconds)) if c_seconds else 0.0
    out = M.compute_aog(p_before, p_after, p_control)
    out["supports_correction"] = bool(getattr(factory(seed),
                                     "supports_correction", False))
    out["n_sampled"] = len(sample)
    out["n_failed"] = int(sum(c_firsts))
    out["sample_error_rate"] = p_before
    out["applicable"] = True
    return out


def _ablation(factory, task, seed: int) -> dict:
    """Damage the store under two families and measure the fall in recall."""
    recall = [q for q in task["queries"] if q["kind"] == "recall"]
    out = {"families": {}, "applicable": False}
    base = factory(seed)
    run_stream(base, task)
    if not recall:
        return out
    if not getattr(base, "has_ablation_surface", True):
        out["note"] = ("the subject exposes no damage surface; ablation is reported "
                        "as not applicable rather than as robustness")
        return out
    acc0 = _accuracy(base, recall)
    for family in ("structured", "random"):
        fr, accs = [], []
        for frac in ABLATION_FRACTIONS:
            clone = base.ablated(frac, family, seed=seed)
            fr.append(frac)
            accs.append(_accuracy(clone, recall))
        out["families"][family] = M.compute_ablation_profile(np.array([0.0] + fr),
                                                           np.array([acc0] + accs))
        out["families"][family]["fractions"] = fr
        out["families"][family]["accuracies"] = accs
    s = out["families"].get("structured", {})
    r = out["families"].get("random", {})
    if s.get("delta_c") is not None and r.get("delta_c") is not None:
        out["damage_concentration_sensitivity"] = float(r["delta_c"] - s["delta_c"])
    else:
        out["damage_concentration_sensitivity"] = None
    out["baseline_accuracy"] = float(acc0)
    out["applicable"] = True
    return out


def _pct(factory, task, seed: int) -> dict:
    """Perturbational complexity of the retrieval: corrupt the retrieved answer
    with probability severity and measure the differential response."""
    sysm = factory(seed)
    run_stream(sysm, task)
    items = [q for q in task["queries"] if q["kind"] == "recall"][:PCT_ITEMS]
    scores = []
    for q in items:
        responses = []
        for sev in SEVERITIES:
            sysm.reset_rng()
            draws = [sysm.respond(q, sev) for _ in range(PCT_DRAWS)]
            responses.append(np.mean(np.stack(draws), axis=0))
        r = M.compute_pct(responses)
        if r.get("applicable"):
            scores.append(r["pct"])
    if not scores:
        return {"pct": None, "applicable": False}
    return {"pct": float(np.mean(scores)), "n_items": len(scores),
            "severities": SEVERITIES, "draws_per_condition": PCT_DRAWS,
            "applicable": True}


def _shared_information(z: np.ndarray, y: np.ndarray) -> dict:
    """Shared-information efficiency, with the degenerate case made explicit.

    A representation with no variance at all carries no shared information,
    so its efficiency is zero, not undefined. The reference estimator reports
    "not applicable" there, because for a model a flat representation usually
    means the estimator could not run; for an agent it means the agent has no
    state to share. The distinction is recorded rather than smoothed over.
    """
    res = M.compute_cce(z, y)
    if res.get("applicable"):
        return res
    z = np.asarray(z, dtype=float)
    if z.ndim == 2 and z.size and float(np.max(np.abs(z - z.mean(axis=0)))) <= 0.0:
        return {"cce": 0.0, "applicable": True, "degenerate": True,
                "note": "no variance in the internal state; shared information is zero"}
    return res


def evaluate_agent(name: str, task: dict, seed: int = 0) -> dict:
    """Evaluate one agent on one task. Returns a profile fragment."""
    return evaluate_subject(lambda sd: build_agent_system(name, seed=sd), task, seed=seed,
                            name=name)


def evaluate_subject(factory, task: dict, seed: int = 0, name: str = "subject") -> dict:
    """Evaluate any subject through the same engine.

    `factory(seed)` must return a fresh, seeded subject that implements the
    agent interface. The conformance suite uses this to measure a
    third-party harness with the same code that measures the built-in one.
    """
    sysm = factory(seed)
    run_stream(sysm, task)

    recall = [q for q in task["queries"] if q["kind"] == "recall"]
    rule = [q for q in task["queries"] if q["kind"] == "rule"]

    by_horizon = {}
    for q in recall:
        h = q.get("horizon")
        if h is None:
            continue
        by_horizon.setdefault(int(h), []).append(
            int(int(np.argmax(sysm.answer(q))) == q["label"]))

    probe = factory(seed)
    run_stream(probe, task)
    subset = recall[:32]
    z = np.stack([probe.latent(q) for q in subset]) if subset else np.zeros((1, 1))
    y = np.array([q["label"] for q in subset]) if subset else np.zeros(1, dtype=int)
    cce = _shared_information(z, y) if subset else {"cce": None, "applicable": False}

    power = probe.energy_per_step() * UPDATE_HZ
    eib = M.compute_eib(power, UPDATE_HZ, probe.state_entropy())

    return {
        "system": name,
        "kind": getattr(probe, "kind", "subject"),
        "seed": int(seed),
        "protocol_version": AGENT_PROTOCOL_VERSION,
        "metrics": {
            "mem": {
                "recall_accuracy": _accuracy(probe, recall),
                "rule_accuracy": _accuracy(probe, rule),
                "recall_by_horizon": {str(h): float(np.mean(v))
                                       for h, v in sorted(by_horizon.items())},
                "n_recall": len(recall),
                "n_rule": len(rule),
            },
            "ma": {
                "recall": _ma(probe, recall, seed=seed),
                "rule": _ma(probe, rule, seed=seed + 1),
            },
            "aog": _aog(factory, task, seed=seed),
            "ablation": _ablation(factory, task, seed=seed),
            "pct": _pct(factory, task, seed=seed),
            "cce": cce,
            "eib": eib,
        },
    }


def pool_agents(profiles: list[dict]) -> dict:
    """Pool repeated runs of the same agent into one profile."""
    if not profiles:
        return {}
    out = dict(profiles[0])
    m = profiles[0]["metrics"]
    rec = [p["metrics"]["mem"]["recall_accuracy"] for p in profiles]
    rul = [p["metrics"]["mem"]["rule_accuracy"] for p in profiles]
    hor = {}
    for h in (m["mem"].get("recall_by_horizon") or {}):
        hor[h] = _median_ci([p["metrics"]["mem"]["recall_by_horizon"][h]
                              for p in profiles
                              if h in p["metrics"]["mem"].get("recall_by_horizon", {})])
    out["metrics"] = {
        "mem": {
            "recall_accuracy": _median_ci(rec),
            "rule_accuracy": _median_ci(rul),
            "recall_by_horizon": hor,
            "n_recall": m["mem"]["n_recall"],
            "n_rule": m["mem"]["n_rule"],
        },
        "ma": {
            "recall": _pool_ma([p["metrics"]["ma"]["recall"] for p in profiles]),
            "rule": _pool_ma([p["metrics"]["ma"]["rule"] for p in profiles]),
        },
        "aog": {
            "aog": _median_ci([p["metrics"]["aog"].get("aog") for p in profiles]),
            "supports_correction": m["aog"].get("supports_correction"),
        },
        "ablation": _pool_ablation([p["metrics"]["ablation"] for p in profiles]),
        "pct": {"pct": _median_ci([p["metrics"]["pct"].get("pct") for p in profiles]),
                "applicable": m["pct"].get("applicable")},
        "cce": {"cce": _median_ci([p["metrics"]["cce"].get("cce") for p in profiles])},
        "eib": {"eib": _median_ci([p["metrics"]["eib"].get("eib") for p in profiles])},
    }
    out["n_runs"] = len(profiles)
    out["seeds"] = [p["seed"] for p in profiles]
    return out


def _pool_ma(vals: list[dict]) -> dict:
    return {
        "auc": _median_ci([v.get("auc") for v in vals]),
        "ece": _median_ci([v.get("ece") for v in vals]),
        "n": vals[0].get("n") if vals else None,
        "applicable": any(v.get("applicable") for v in vals),
    }


def _pool_ablation(vals: list[dict]) -> dict:
    out = {"applicable": any(v.get("applicable") for v in vals), "families": {}}
    for fam in ("structured", "random"):
        fvals = [v["families"].get(fam, {}) for v in vals if v.get("families")]
        if not fvals:
            continue
        out["families"][fam] = {
            "R": _median_ci([f.get("R") for f in fvals]),
            "delta_c": _median_ci([f.get("delta_c") for f in fvals]),
            "kappa": _median_ci([f.get("kappa") for f in fvals]),
            "baseline_accuracy": fvals[0].get("baseline_accuracy"),
        }
    dcs = [v.get("damage_concentration_sensitivity") for v in vals]
    out["damage_concentration_sensitivity"] = _median_ci(dcs)
    return out


def _get(profile: dict, path: str):
    node = profile
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    if isinstance(node, dict) and "median" in node:
        return node["median"]
    return node


def check_bindings(bindings: list[dict], profiles: dict[str, dict]) -> dict:
    """Evaluate control bindings against pooled profiles (fail-closed gate)."""
    rows = []
    all_pass = True
    for b in bindings:
        prof = profiles.get(b["control"])
        value = _get(prof, b["path"]) if prof else None
        ok = False
        try:
            ok = bool(b["check"](value))
        except Exception:
            ok = False
        all_pass = all_pass and ok
        row = {"metric": b["metric"], "control_system": b["control"],
               "expectation": b["expectation"], "observed": value,
               "passed": ok}
        if b.get("kind"):
            row["kind"] = b["kind"]
        rows.append(row)
    return {"gate_passed": all_pass, "rows": rows}
