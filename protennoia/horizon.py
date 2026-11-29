"""T2. Horizon robustness profile.

A capability that holds for one step and fails at thirty is not a capability.
Yet agent benchmarks overwhelmingly report the short-horizon number, and an
agent optimised for that number looks better the shorter the horizon.

This profile measures the decay directly: the same agent, the same stream,
queries at fixed horizons (1 ... 32 episodes), and the point at which the
agent stops answering. The store damage families from the reference track
(structured versus random) are the control mechanism: concentrated damage to
a recent store should cost more than the same number of scattered entries,
and the difference is the price of the horizon.

Control: an agent without a store has no horizon structure at all -- its
accuracy is flat at the floor -- so a falling curve cannot be produced by
the task.
"""
from __future__ import annotations

from .agenttrack import (AGENT_PROTOCOL_VERSION, check_bindings, evaluate_agent,
                          pool_agents)
from .agents import make_agent_task

HORIZON_CONTROLS = ["no_memory_agent", "guessing_agent"]

# The thresholds below are bound to the measured floor of the substrate,
# not to an absolute chance level: the label distribution of the task is not
# uniform, so "chance" is 0.095-0.125 depending on the seed.
HORIZON_BINDINGS = [
    {"metric": "Recall accuracy at every horizon (no store)",
     "path": "metrics.hz.max_accuracy", "control": "no_memory_agent",
     "expectation": "no horizon of a storeless agent rises above 0.50",
     "check": lambda v: v is not None and v <= 0.50},
    {"metric": "MA (discrimination, recall)", "path": "metrics.ma.recall.auc",
     "control": "guessing_agent",
     "expectation": "AUC <= 0.65 for a guesser",
     "check": lambda v: v is not None and v <= 0.65},
]

HORIZON_DEMONSTRATIONS = [
    {"metric": "Horizon slope (subject with a bounded store)",
     "path": "metrics.hz.slope", "control": "subject_agent",
     "expectation": "slope < 0: accuracy decays with the horizon",
     "check": lambda v: v is not None and v < 0.0, "kind": "demonstration"},
    {"metric": "Collapse horizon (subject)",
     "path": "metrics.hz.collapse_horizon", "control": "subject_agent",
     "expectation": "the store is exhausted at a finite horizon",
     "check": lambda v: v is not None and v < 32, "kind": "demonstration"},
]


def _num(v):
    """A single number from a raw value or from a pooled {median, ci, n}."""
    if v is None:
        return None
    if isinstance(v, dict):
        m = v.get("median")
        return None if m is None else float(m)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _slope(curve: dict):
    """Least-squares slope of accuracy against log2(horizon)."""
    import numpy as np
    xs, ys = [], []
    for h, v in (curve or {}).items():
        n = _num(v)
        if n is None:
            continue
        xs.append(np.log2(max(1.0, float(h))))
        ys.append(n)
    if len(xs) < 3:
        return None
    xs = np.array(xs)
    ys = np.array(ys)
    a, b = np.polyfit(xs, ys, 1)
    return float(a)


def _collapse_horizon(curve: dict):
    """The largest horizon at which the agent still answers above 0.5."""
    ok = []
    for h, v in (curve or {}).items():
        n = _num(v)
        if n is not None and n >= 0.5:
            ok.append(int(h))
    return max(ok) if ok else None


def _hz_fragment(curve: dict) -> dict:
    """The horizon fragment of a profile, from a raw or from a pooled curve.

    The same fragment is attached to a single run and to a pooled profile,
    so the shape of the curve is read the same way in both cases.
    """
    values = [n for n in (_num(v) for v in (curve or {}).values()) if n is not None]
    return {
        "accuracy_by_horizon": curve,
        "slope": _slope(curve),
        "collapse_horizon": _collapse_horizon(curve),
        "max_accuracy": float(max(values)) if values else None,
        "min_accuracy": float(min(values)) if values else None,
    }


def _decay_gate(subject_profile: dict, control_profiles: dict, margin: float = 0.05) -> dict:
    """The decay must belong to the store, not to the task.

    A storeless control produces a noisy but essentially flat curve: its
    slope is set by the noise of the floor. The subject's slope must fall
    below that slope by more than the noise, otherwise the decay would be
    an artefact of the task rather than a property of the harness.
    """
    subj = (subject_profile or {}).get("metrics", {}).get("hz", {}).get("slope")
    ctrl = ((control_profiles or {}).get("no_memory_agent") or {})
    ctrl = ctrl.get("metrics", {}).get("hz", {}).get("slope")
    expectation = (f"the subject's slope is at least {margin} below the "
                   f"storeless control's")
    if subj is None or ctrl is None:
        return {"metric": "Horizon decay (subject vs storeless control)",
                "expectation": expectation,
                "observed": {"subject_slope": subj, "control_slope": ctrl},
                "passed": False}
    ok = float(subj) <= float(ctrl) - margin
    return {"metric": "Horizon decay (subject vs storeless control)",
            "expectation": expectation,
            "observed": {"subject_slope": float(subj),
                         "control_slope": float(ctrl),
                         "margin": margin},
            "passed": bool(ok)}


def evaluate_horizon(name: str, task: dict, seed: int = 0) -> dict:
    """Profile fragment with the horizon structure added."""
    prof = evaluate_agent(name, task, seed=seed)
    prof["track"] = "horizon"
    curve = prof["metrics"]["mem"]["recall_by_horizon"]
    prof["metrics"]["hz"] = _hz_fragment(curve)
    return prof


def run_horizon_matrix(systems=None, seeds=(0, 1, 2), task_seed: int = 0,
                       reps: int = 1) -> dict:
    """Evaluate agents on the horizon track and gate the result fail-closed."""
    task = make_agent_task(seed=task_seed)
    names = list(systems) if systems else ["subject_agent"]
    pooled = {}
    for name in names:
        runs = []
        for rep in range(reps):
            for s in seeds:
                runs.append(evaluate_horizon(name, task, seed=s + 1000 * rep))
        pooled[name] = pool_agents(runs)
        pooled[name]["metrics"]["hz"] = _hz_fragment(
            pooled[name]["metrics"]["mem"]["recall_by_horizon"])
    gate_profiles = {}
    for name in HORIZON_CONTROLS:
        runs = []
        for rep in range(reps):
            for s in seeds:
                runs.append(evaluate_horizon(name, task, seed=s + 1000 * rep))
        gate_profiles[name] = pool_agents(runs)
        gate_profiles[name]["metrics"]["hz"] = _hz_fragment(
            gate_profiles[name]["metrics"]["mem"]["recall_by_horizon"])
    gate_profiles["subject_agent"] = pooled.get("subject_agent", {})
    controls = check_bindings(HORIZON_BINDINGS + HORIZON_DEMONSTRATIONS,
                              gate_profiles)
    decay = _decay_gate(pooled.get("subject_agent", {}), gate_profiles)
    controls["rows"].append(decay)
    controls["gate_passed"] = bool(controls["gate_passed"]) and bool(decay["passed"])
    withheld = []
    if not controls["gate_passed"]:
        withheld = list(pooled)
        pooled = {}
    return {
        "track": "horizon",
        "protocol_version": AGENT_PROTOCOL_VERSION,
        "seeds": list(seeds),
        "reps": reps,
        "task_seed": task_seed,
        "systems": pooled,
        "controls": controls,
        "gate_passed": controls["gate_passed"],
        "withheld_systems": withheld,
    }
