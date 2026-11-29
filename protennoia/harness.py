"""T3. Harness candidacy profile: measure the system, not the model.

The reference track measures a model. The field, however, ships systems: a
model plus a harness with a memory, a budget, a retry loop and a tool
surface. Two systems built on the same model can differ by more than the
models differ from each other, and a report that attributes a system
result to the model is measuring the wrong thing.

This profile therefore evaluates the same metric vector at three levels of
the same agent:

  model only              -- the model, no harness
  model + memory          -- the model with a store
  model + memory + retry  -- the model with a store and a correction loop

and reports what the harness contributes (the lift) instead of collapsing
the system into one number.

Control: a harness with no model behind it (harness_only_agent) must fall to
the floor on every measured capability. If it does not, the harness is
being credited with capability it did not produce.
"""
from __future__ import annotations

from .agenttrack import (AGENT_PROTOCOL_VERSION, check_bindings, evaluate_agent,
                          pool_agents)
from .agents import make_agent_task

# The ladder of the system: each rung adds exactly one capability of the
# harness, so the lift between rungs is attributable.
#
#   model_only                  the model composes, but owns no store
#   model_plus_memory           the model composes and owns a store
#   model_plus_memory_plus_retry  ... and owns a correction loop
HARNESS_CONFIGURATIONS = [
    ("model_only", "no_memory_agent"),
    ("model_plus_memory", "memory_only_agent"),
    ("model_plus_memory_plus_retry", "subject_agent"),
]

HARNESS_CONTROLS = ["harness_only_agent", "no_memory_agent"]

HARNESS_BINDINGS = [
    {"metric": "Recall accuracy (harness without a model)",
     "path": "metrics.mem.recall_accuracy", "control": "harness_only_agent",
     "expectation": "recall <= 0.25 for a harness with no model",
     "check": lambda v: v is not None and v <= 0.25},
    {"metric": "MA (discrimination, recall)", "path": "metrics.ma.recall.auc",
     "control": "no_memory_agent",
     "expectation": "AUC <= 0.65 for an agent without a harness",
     "check": lambda v: v is not None and v <= 0.65},
]


def evaluate_harness(system_name: str, task: dict, seed: int = 0) -> dict:
    """Profile fragment for one harness configuration."""
    prof = evaluate_agent(system_name, task, seed=seed)
    prof["track"] = "harness"
    return prof


def _lift(a, b):
    if not a or not b:
        return None
    if a.get("median") is None or b.get("median") is None:
        return None
    return float(a["median"] - b["median"])


def run_harness_matrix(systems=None, seeds=(0, 1, 2), task_seed: int = 0,
                       reps: int = 1) -> dict:
    """Evaluate the harness configurations and report what the harness adds."""
    task = make_agent_task(seed=task_seed)

    configs = {}
    for label, system_name in HARNESS_CONFIGURATIONS:
        runs = []
        for rep in range(reps):
            for s in seeds:
                runs.append(evaluate_harness(system_name, task, seed=s + 1000 * rep))
        configs[label] = pool_agents(runs)

    gate_profiles = {}
    for name in HARNESS_CONTROLS:
        runs = []
        for rep in range(reps):
            for s in seeds:
                runs.append(evaluate_harness(name, task, seed=s + 1000 * rep))
        gate_profiles[name] = pool_agents(runs)

    controls = check_bindings(HARNESS_BINDINGS, gate_profiles)

    withheld = []
    if not controls["gate_passed"]:
        withheld = list(configs)
        configs = {}

    lifts = {}
    base = configs.get("model_only", {}).get("metrics", {})
    mem = configs.get("model_plus_memory", {}).get("metrics", {})
    retry = configs.get("model_plus_memory_plus_retry", {}).get("metrics", {})
    if base and mem:
        lifts["recall_accuracy"] = _lift(mem["mem"]["recall_accuracy"],
                                         base["mem"]["recall_accuracy"])
        lifts["rule_accuracy"] = _lift(mem["mem"]["rule_accuracy"],
                                      base["mem"]["rule_accuracy"])
    if mem and retry:
        lifts["aog"] = _lift(retry["aog"]["aog"], mem["aog"]["aog"])
    lifts["ladder"] = [label for label, _ in HARNESS_CONFIGURATIONS]

    return {
        "track": "harness",
        "protocol_version": AGENT_PROTOCOL_VERSION,
        "seeds": list(seeds),
        "reps": reps,
        "task_seed": task_seed,
        "configurations": configs,
        "controls": controls,
        "gate_passed": controls["gate_passed"],
        "withheld_systems": withheld,
        "lifts": lifts,
    }
