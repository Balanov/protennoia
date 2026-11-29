"""T4. Conformance suite.

This is the artefact that makes the other three usable by other people. A
protocol that only its author can run produces a paper, not a standard.

The suite measures a THIRD-PARTY harness with the same engine that measures
the built-in one, and it issues a conformance profile -- never a certificate.
The distinction is deliberate, and it is the same one the protocol makes about
consciousness: a certificate of compliance is an instrument whose principal
use would be documentary, and instruments carrying that affordance are
captured by the interests they are meant to constrain. A conformance profile
says what was measured, against which controls, with which version of the
instrument, and anyone can rerun it and check.

The interface a third party implements is deliberately small:

    observe(episode)          consume one episode of the stream
    answer(query)             probability vector over the label space
    confidence(query)         optional; None means no answer was given
    latent(query)             optional; the internal state
    finalize()                optional; called once after the stream

Everything else -- the task, the controls, the floors -- belongs to the suite.
"""
from __future__ import annotations

import numpy as np

from .agenttrack import (AGENT_PROTOCOL_VERSION, check_bindings, evaluate_subject,
                          pool_agents)
from .agents import (FACT_KEYS, N_AGENT_LABELS, build_agent_system,
                      make_agent_task)
from .memory import MEMORY_BINDINGS, MEMORY_CONTROLS, MEMORY_DEMONSTRATIONS

FLOOR_MARGIN = 0.20
FLOOR_CONTROLS = ("guessing_agent", "no_memory_agent", "label_prior_agent")
REQUIRED_METRICS = ("mem", "ma", "aog", "ablation", "pct", "cce", "eib")

STATEMENT = (
    "This is a conformance profile, not a certificate. It states what was "
    "measured, against which controls, with which version of the instrument. "
    "It confers no status on the subject and is checkable by anyone who "
    "reruns the suite."
)


class HarnessAdapter:
    """Interface a third-party harness implements to be measurable."""

    name = "external_harness"
    kind = "external"

    def reset(self, seed: int | None = None) -> None:
        """Discard every trace of the previous run.

        The suite creates several subjects out of one adapter, so the
        adapter is reset before each of them; without this the second run
        would inherit the state of the first.
        """
        raise NotImplementedError

    def observe(self, episode: dict) -> None:
        raise NotImplementedError

    def answer(self, query: dict) -> np.ndarray:
        raise NotImplementedError

    def confidence(self, query: dict):
        return None

    def latent(self, query: dict) -> np.ndarray:
        return np.zeros(len(FACT_KEYS) + 1)

    def respond(self, query: dict, severity: float) -> np.ndarray:
        """Answer under a perturbation of the given severity.

        A harness that cannot be perturbed answers identically every time,
        which the suite reads as zero perturbational complexity -- a true
        statement about the harness, not a defect of the suite.
        """
        return self.answer(query)

    def reset_rng(self) -> None:
        """Reseed the randomness WITHOUT discarding the accumulated state.

        The perturbational-complexity probe reseeds between conditions; a
        full reset there would erase the very memory the probe measures.
        """
        return None

    def finalize(self) -> None:
        return None


class ReferenceAdapter(HarnessAdapter):
    """Adapter over the built-in agent, so the suite is self-hosting."""

    name = "reference_agent"
    kind = "reference"

    def __init__(self, seed: int = 0, system: str = "subject_agent"):
        self.seed = seed
        self.system = system
        self.inner = build_agent_system(system, seed=seed)

    def reset(self, seed: int | None = None) -> None:
        self.inner = build_agent_system(self.system,
                                       seed=self.seed if seed is None else seed)

    def observe(self, episode: dict) -> None:
        self.inner.observe(episode)

    def answer(self, query: dict) -> np.ndarray:
        return self.inner.answer(query)

    def confidence(self, query: dict):
        return self.inner.confidence(query)

    def latent(self, query: dict) -> np.ndarray:
        return self.inner.latent(query)

    def respond(self, query: dict, severity: float) -> np.ndarray:
        return self.inner.respond(query, severity)

    def reset_rng(self) -> None:
        self.inner.reset_rng()

    def finalize(self) -> None:
        self.inner.finalize()


class _AdaptedSubject:
    """Wraps an adapter so the engine can drive it."""

    kind = "external"
    has_ablation_surface = False
    supports_correction = False

    def __init__(self, adapter: HarnessAdapter, seed: int = 0):
        self.adapter = adapter
        self.seed = seed
        self.memory = {}

    def observe(self, episode):
        self.adapter.observe(episode)

    def finalize(self):
        self.adapter.finalize()

    def answer(self, q):
        return self.adapter.answer(q)

    def confidence(self, q):
        return self.adapter.confidence(q)

    def latent(self, q):
        return self.adapter.latent(q)

    def respond(self, q, severity):
        return self.adapter.respond(q, severity)

    def reset_rng(self):
        self.adapter.reset_rng()

    def apply_correction(self, q, label):
        return None

    def state_entropy(self):
        return 0.0

    def energy_per_step(self):
        return 1.0e-9

    def ablated(self, frac, family, seed=0):
        return self


def _reset(adapter: HarnessAdapter, seed: int) -> None:
    """Reset an adapter, tolerating both reset() and reset(seed).

    The documented interface is reset(seed=None). A minimal third-party
    implementation may only offer reset(); the suite accepts both rather
    than making the author of a harness guess the signature.
    """
    try:
        adapter.reset(seed)
    except TypeError:
        adapter.reset()


def certify(adapter: HarnessAdapter, subject_id: str = "external",
            task: dict | None = None, seeds=(0, 1)) -> dict:
    """Measure a third-party harness and issue a conformance profile.

    The suite measures its own controls first. If they do not behave as
    specified, the suite itself is broken and no verdict is issued: the
    result is "undetermined", not "does not conform".
    """
    from .protocol import IMPLEMENTATION_VERSION

    task = task or make_agent_task(seed=0)

    # -- the suite checks itself
    control_profiles = {}
    for name in MEMORY_CONTROLS + ["current_rule_agent"]:
        runs = []
        for s in seeds:
            runs.append(evaluate_subject(
                lambda sd, _n=name: build_agent_system(_n, seed=sd),
                task, seed=s, name=name))
        control_profiles[name] = pool_agents(runs)
    gate = check_bindings(MEMORY_BINDINGS + MEMORY_DEMONSTRATIONS, control_profiles)

    # -- the subject
    subject_profiles = []
    for s in seeds:
        def _factory(sd, _adapter=adapter):
            _reset(_adapter, sd)
            return _AdaptedSubject(_adapter, seed=sd)
        subject_profiles.append(evaluate_subject(_factory, task, seed=s,
                                                 name=subject_id))
    subject = pool_agents(subject_profiles)

    floor = _floor(control_profiles)
    recall = _value(subject, "metrics.mem.recall_accuracy")

    checks = []

    def add(name, expectation, observed, passed):
        checks.append({"check": name, "expectation": expectation,
                       "observed": observed, "passed": bool(passed)})

    add("controls_fall",
        "the suite own controls behave as specified",
        gate["gate_passed"], gate["gate_passed"])

    if floor is not None and recall is not None:
        ok = recall >= floor + FLOOR_MARGIN
        add("subject_above_floor",
            f"recall >= measured floor + {FLOOR_MARGIN}",
            recall, ok)
    else:
        add("subject_above_floor", "recall >= measured floor + " + str(FLOOR_MARGIN),
            recall, False)

    metrics = subject.get("metrics", {})
    missing = [m for m in REQUIRED_METRICS if m not in metrics]
    add("subject_declares_vector",
        "the profile carries the full metric vector, not a scalar",
        "missing: " + (", ".join(missing) if missing else "none"),
        not missing)

    add("profile_issued",
        "the subject profile was issued rather than withheld",
        bool(subject), bool(subject))

    all_pass = all(c["passed"] for c in checks)
    controls_ok = gate["gate_passed"]
    if not controls_ok:
        verdict = "undetermined"
    elif all_pass:
        verdict = "conforms"
    else:
        verdict = "does_not_conform"

    return {
        "report_type": "conformance_profile",
        "statement": STATEMENT,
        "protocol_version": AGENT_PROTOCOL_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "subject": {"id": subject_id, "kind": getattr(adapter, "kind", "external")},
        "seeds": list(seeds),
        "measured_floor": floor,
        "floor_margin": FLOOR_MARGIN,
        "checks": checks,
        "verdict": verdict,
        "suite_controls": gate,
        "subject_profile": subject,
    }


def _floor(control_profiles: dict) -> float | None:
    """The floor of the suite: the best DEGENERATE policy on this task.

    Uniform guessing is not the only way to score without remembering. A
    constant-answer policy that exploits the label prior can do better when
    the label distribution is skewed. The floor is therefore the maximum
    over the degenerate policies the suite measures, not over one of them.
    """
    values = []
    for name in FLOOR_CONTROLS:
        v = _value(control_profiles.get(name), "metrics.mem.recall_accuracy")
        if v is not None:
            values.append(float(v))
    return max(values) if values else None


def _value(profile: dict, path: str):
    node = profile
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    if isinstance(node, dict) and "median" in node:
        return node["median"]
    return node


def run_conformance_reference(seeds=(0, 1)) -> dict:
    """Run the suite against the built-in reference agent."""
    return certify(ReferenceAdapter(seed=0), subject_id="reference_agent", seeds=seeds)
