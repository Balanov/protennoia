"""T1. Memory Candidacy Profile.

The question this profile answers is narrow: when an agent answers a recall
question, did it remember, or did it get lucky?

A benchmark that reports only recall accuracy cannot tell the difference, and
that is the hole the reference track found in the indicator literature: a
number without a control measures the subject, not the claim.

So every quantity here is bound to a control that must fall:

  * recall accuracy without a store (no_memory_agent) -> floor
  * recall accuracy with a permuted store (shuffled_memory_agent) -> floor
    (having the information is not the same as retrieving it)
  * rule accuracy with a verbatim store (lookup_agent) -> floor
    (a store cannot generalise)
  * metacognitive discrimination for a guesser (guessing_agent) -> chance
  * perturbational complexity for a fixed response (fixed_response_agent) -> floor
  * shared information without a store -> floor

and one demonstration, the agent-side version of the inversion the reference
track shows on models: an agent with no store at all (current_rule_agent) has
high metacognitive discrimination, because its confidence tracks agreement
rather than truth.
"""
from __future__ import annotations

from .agenttrack import (AGENT_PROTOCOL_VERSION, check_bindings, evaluate_agent,
                          pool_agents)
from .agents import make_agent_task

MEMORY_CONTROLS = [
    "no_memory_agent",
    "shuffled_memory_agent",
    "lookup_agent",
    "guessing_agent",
    "fixed_response_agent",
    "label_prior_agent",
]

MEMORY_BINDINGS = [
    {"metric": "Recall accuracy", "path": "metrics.mem.recall_accuracy",
     "control": "no_memory_agent",
     "expectation": "recall <= 0.25 without a store",
     "check": lambda v: v is not None and v <= 0.25},
    {"metric": "Recall accuracy (permuted store)",
     "path": "metrics.mem.recall_accuracy", "control": "shuffled_memory_agent",
     "expectation": "recall <= 0.25 when the store is permuted",
     "check": lambda v: v is not None and v <= 0.25},
    {"metric": "Rule accuracy (verbatim store)", "path": "metrics.mem.rule_accuracy",
     "control": "lookup_agent",
     "expectation": "rule <= 0.25 for a store without composition",
     "check": lambda v: v is not None and v <= 0.25},
    {"metric": "MA (discrimination, recall)", "path": "metrics.ma.recall.auc",
     "control": "guessing_agent",
     "expectation": "AUC <= 0.65 for a guesser",
     "check": lambda v: v is not None and v <= 0.65},
    {"metric": "PCT (perturbational complexity)", "path": "metrics.pct.pct",
     "control": "fixed_response_agent",
     "expectation": "PCT <= 0.05 for a fixed response",
     "check": lambda v: v is not None and v <= 0.05},
    {"metric": "Recall accuracy (label-prior policy)",
     "path": "metrics.mem.recall_accuracy", "control": "label_prior_agent",
     "expectation": "recall <= 0.30 for a policy that exploits the label prior",
     "check": lambda v: v is not None and v <= 0.30},
    {"metric": "CCE (shared-information efficiency)", "path": "metrics.cce.cce",
     "control": "no_memory_agent",
     "expectation": "CCE <= 0.15 without a store",
     "check": lambda v: v is not None and v <= 0.15},
]

MEMORY_DEMONSTRATIONS = [
    {"metric": "MA (discrimination, recall)", "path": "metrics.ma.recall.auc",
     "control": "current_rule_agent",
     "expectation": "AUC >= 0.85 while the agent owns no store",
     "check": lambda v: v is not None and v >= 0.85, "kind": "demonstration"},
]


def evaluate_memory(name: str, task: dict, seed: int = 0) -> dict:
    """Profile fragment for one agent under the memory protocol."""
    prof = evaluate_agent(name, task, seed=seed)
    prof["track"] = "memory"
    return prof


def _gap(a, b):
    if not a or not b:
        return None
    return float(a["median"] - b["median"])


def run_memory_matrix(systems=None, seeds=(0, 1, 2), task_seed: int = 0,
                      reps: int = 1) -> dict:
    """Evaluate agents on the memory track and gate the result fail-closed."""
    task = make_agent_task(seed=task_seed)
    names = list(systems) if systems else ["subject_agent"]
    pooled = {}
    for name in names:
        runs = []
        for rep in range(reps):
            for s in seeds:
                runs.append(evaluate_memory(name, task, seed=s + 1000 * rep))
        pooled[name] = pool_agents(runs)

    gate_profiles = {}
    for name in MEMORY_CONTROLS + ["current_rule_agent"]:
        runs = []
        for rep in range(reps):
            for s in seeds:
                runs.append(evaluate_memory(name, task, seed=s + 1000 * rep))
        gate_profiles[name] = pool_agents(runs)

    controls = check_bindings(MEMORY_BINDINGS + MEMORY_DEMONSTRATIONS, gate_profiles)

    withheld = []
    if not controls["gate_passed"]:
        withheld = list(pooled)
        pooled = {}

    gaps = {}
    if pooled.get("subject_agent"):
        subj = pooled["subject_agent"]["metrics"]
        shuf = gate_profiles["shuffled_memory_agent"]["metrics"]
        look = gate_profiles["lookup_agent"]["metrics"]
        gaps["shuffle_gap"] = _gap(subj["mem"]["recall_accuracy"],
                                   shuf["mem"]["recall_accuracy"])
        gaps["rule_gap"] = _gap(subj["mem"]["rule_accuracy"],
                                look["mem"]["rule_accuracy"])
    return {
        "track": "memory",
        "protocol_version": AGENT_PROTOCOL_VERSION,
        "seeds": list(seeds),
        "reps": reps,
        "task_seed": task_seed,
        "systems": pooled,
        "controls": controls,
        "gate_passed": controls["gate_passed"],
        "withheld_systems": withheld,
        "separations": gaps,
    }
