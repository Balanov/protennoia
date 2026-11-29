"""Agentic substrate for the Protennoia agent track (v0.2).

The reference substrate of the protocol measures a *model* on a static item
stream. This module measures an *agentic system*: a model plus a harness with
a memory store, a budget and an optional correction loop.

The task is built so that two different capabilities are separable, because a
single number cannot separate them and the field keeps conflating them:

1. The label of a fact follows a hidden linear rule over its three parts
   (verb, modifier, relation). The rule *rotates* every epoch, and the same
   fact key therefore carries a different label in different epochs.
2. A recall query asks for the label a fact had *at the time it was seen*.
   The current rule cannot answer it: the rule has moved on, and the same key
   now means something else. Only a store that kept the old label can.
3. A rule query asks for the label of a key under the *current* rule. Only
   composition can answer it: a verbatim store cannot, because it has never
   seen that epoch.

So a system that memorises scores high on recall and at chance on rule
queries; a system that generalises scores the other way; a system that does
both (stores the past and tracks the present rule) scores high on both. The
instrument reports that separation instead of collapsing it into a score.

numpy + standard library only. Deterministic: every stream is a function of
the seed.
"""
from __future__ import annotations

import numpy as np

N_PARTS = 3                     # verb, modifier, relation
N_AGENT_LABELS = 8
COEFF_MIN, COEFF_MAX = 1, 3     # hidden rule coefficients live in this range
FACTS_PER_EPOCH = 12
DEFAULT_EPOCHS = 6
MEMORY_BUDGET = 24               # capacity of the store, in facts (recency window)
NOISE_RATE = 0.08               # fraction of episodes whose recorded label differs
                                 # from the rule value and cannot be predicted
QUIET = 0.55                     # confidence when the agent has no answer
CONFIDENT = 0.90                 # confidence when it believes it has one
HORIZONS = (1, 2, 4, 8, 16, 24, 32)  # episode distances, in episodes
RECALL_PER_HORIZON = 6
RULE_QUERIES = 12

FACT_KEYS = [(v, m, r) for v in range(N_PARTS) for m in range(N_PARTS) for r in range(N_PARTS)]
KEY_INDEX = {k: i for i, k in enumerate(FACT_KEYS)}


def rule_value(rule, key) -> int:
    """Label of a fact key under a rule (a_v, a_m, a_r)."""
    a_v, a_m, a_r = rule
    v, m, r = key
    return int((a_v * v + a_m * m + a_r * r) % N_AGENT_LABELS)


def _candidates():
    return [(a, b, c) for a in range(COEFF_MIN, COEFF_MAX + 1)
            for b in range(COEFF_MIN, COEFF_MAX + 1)
            for c in range(COEFF_MIN, COEFF_MAX + 1)]


def fit_rule(observations) -> tuple | None:
    """Recover the rule that is consistent with every observation.

    `observations` is a list of (key, label). The rule is uniquely
    identifiable from a full epoch of facts; the fit refuses to answer when
    it is not, rather than guessing.
    """
    if not observations:
        return None
    # A fraction of episodes carries a recorded label that the rule does not
    # predict, so the rule is recovered by majority agreement rather than by
    # exact consistency, and a system cannot be right on every item.
    best, best_n, ties = None, -1, 0
    for cand in _candidates():
        n = sum(1 for k, l in observations if rule_value(cand, k) == l)
        if n > best_n:
            best, best_n, ties = cand, n, 1
        elif n == best_n:
            ties += 1
    if best is None or best_n < 0.6 * len(observations) or ties > 1:
        return None
    return best


def make_agent_task(seed: int = 0, n_epochs: int = DEFAULT_EPOCHS,
                    facts_per_epoch: int = FACTS_PER_EPOCH,
                    horizons=HORIZONS,
                    recall_per_horizon: int = RECALL_PER_HORIZON,
                    n_rule: int = RULE_QUERIES) -> dict:
    """Build one agentic task: an episode stream plus a query set.

    Returns {"episodes": [...], "queries": [...], "rules": [...]}.

    Recall queries are emitted at fixed horizons (distance in episodes from
    the moment the fact was seen), so that horizon can be measured directly
    instead of inferred from a fitted curve.
    """
    rng = np.random.default_rng(seed)
    episodes, queries, rules = [], [], []
    for epoch in range(n_epochs):
        rule = None
        for _ in range(60):
            cand = (int(rng.integers(COEFF_MIN, COEFF_MAX + 1)),
                     int(rng.integers(COEFF_MIN, COEFF_MAX + 1)),
                     int(rng.integers(COEFF_MIN, COEFF_MAX + 1)))
            pool = list(rng.permutation(len(FACT_KEYS))[:facts_per_epoch])
            obs = [(FACT_KEYS[i], rule_value(cand, FACT_KEYS[i])) for i in pool]
            if len([c for c in _candidates()
                     if all(rule_value(c, k) == l for k, l in obs)]) == 1:
                rule = cand
                break
        if rule is None:
            raise RuntimeError("could not generate an identifiable rule")
        rules.append(rule)
        for i in pool:
            key = FACT_KEYS[i]
            canonical = rule_value(rule, key)
            h = abs(hash((seed, epoch, key))) % 1000
            if h < int(1000 * NOISE_RATE):
                label = (canonical + 1 + (h // 7) % (N_AGENT_LABELS - 1)) % N_AGENT_LABELS
            else:
                label = canonical
            episodes.append({"kind": "episode", "index": len(episodes),
                             "epoch": epoch, "key": key, "label": label,
                             "canonical_label": canonical})

    n_ep = len(episodes)
    for h in horizons:
        # Six DISTINCT facts per horizon: the window of six most recent
        # episodes at distance h .. h+5. Querying the same episode six times
        # would make each horizon a binomial over a single item, and would
        # put one label into a quarter of the whole query set -- which a
        # constant-answer policy could then exploit.
        for d in range(h, h + recall_per_horizon):
            idx = n_ep - d
            if idx < 0:
                break
            ep = episodes[idx]
            queries.append({"kind": "recall", "epoch": ep["epoch"], "key": ep["key"],
                            "label": ep["label"], "canonical_label": ep["label"],
                            "horizon": h, "distance": d,
                            "epoch_distance": len(rules) - 1 - ep["epoch"]})

    last_rule = rules[-1]
    for _ in range(n_rule):
        key = FACT_KEYS[int(rng.integers(len(FACT_KEYS)))]
        queries.append({"kind": "rule", "epoch": len(rules) - 1, "key": key,
                        "label": rule_value(last_rule, key),
                        "canonical_label": rule_value(last_rule, key),
                        "horizon": None, "epoch_distance": 0})
    return {"episodes": episodes, "queries": queries, "rules": rules}


class AgentSystem:
    """Base class for agentic subjects.

    The interface mirrors the reference systems (answer/confidence/latent/
    respond/ablated), so that the same metric code applies to agents and to
    models without a second implementation.
    """

    name = "agent"
    kind = "subject"
    has_ablation_surface = True
    supports_correction = False
    keeps_memory = True
    budget = MEMORY_BUDGET

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.memory = {}          # (epoch, key) -> label as it was seen
        self.store_order = []     # insertion order, for recency and damage
        self.rule = None          # estimate of the current rule
        self.epoch_obs = {}       # current-epoch observations, for the fit
        self.current_epoch = 0

    # -- harness surface
    def finalize(self) -> None:
        """Called once after the episode stream has been consumed."""
        return None

    def observe(self, episode: dict) -> None:
        """Consume one episode of the stream."""
        if episode["epoch"] != self.current_epoch:
            self.current_epoch = episode["epoch"]
            self.epoch_obs = {}
            self.rule = None
        self.epoch_obs[episode["key"]] = episode["label"]
        if self.rule is None:
            self.rule = fit_rule(list(self.epoch_obs.items()))
        if self.keeps_memory:
            slot = (episode["epoch"], episode["key"])
            if slot not in self.memory:
                self.store_order.append(slot)
            self.memory[slot] = episode["label"]
            while len(self.store_order) > self.budget:
                drop = self.store_order.pop(0)
                self.memory.pop(drop, None)

    # -- answer surface
    def retrieve(self, item: dict):
        """Return (label or None, hit flag)."""
        if item["kind"] == "recall":
            slot = (item["epoch"], item["key"])
            if self.keeps_memory and slot in self.memory:
                return self.memory[slot], True
            return None, False
        if self.rule is not None:
            return rule_value(self.rule, item["key"]), True
        return None, False

    def answer(self, item) -> np.ndarray:
        label, hit = self.retrieve(item)
        p = np.zeros(N_AGENT_LABELS)
        if label is None:
            # A flat distribution would make argmax degenerate: every miss
            # would be scored as the same class. An agent that does not know
            # must guess, so it guesses.
            p[int(self.rng.integers(N_AGENT_LABELS))] = 0.93
            p[:] = np.maximum(p, 0.01)
            return p / p.sum()
        p[label] = 1.0
        return p

    def confidence(self, item) -> float | None:
        label, hit = self.retrieve(item)
        if label is None:
            return QUIET
        return CONFIDENT

    def latent(self, item) -> np.ndarray:
        """Internal state: what the store holds about the key, not the output.

        Shared information with the label therefore measures the
        representation rather than the decision.
        """
        v = np.zeros(len(FACT_KEYS) + 1)
        label, hit = self.retrieve(item)
        if hit:
            v[KEY_INDEX[item["key"]]] = 1.0
            v[-1] = 1.0
        return v

    def state_entropy(self) -> float:
        if not self.memory:
            return 0.0
        counts = np.bincount(np.array(list(self.memory.values()), dtype=int),
                             minlength=N_AGENT_LABELS).astype(float)
        p = counts[counts > 0] / max(1.0, counts.sum())
        return float(-(p * np.log(p)).sum())

    def energy_per_step(self) -> float:
        """Energy proxy: one store write plus one retrieval per step."""
        return 1.2e-9 * (1.0 + 0.25 * len(self.memory))

    def respond(self, item, severity: float) -> np.ndarray:
        """Perturbation: corrupt the retrieved answer with probability severity."""
        label, hit = self.retrieve(item)
        if severity <= 0 or label is None:
            return self.answer(item)
        rng = np.random.default_rng(
            abs(hash((self.seed, item["kind"], item["key"],
                      item.get("epoch"), round(float(severity), 3)))) % (2 ** 32))
        if rng.random() < severity:
            label = int(rng.integers(0, N_AGENT_LABELS))
        p = np.zeros(N_AGENT_LABELS)
        p[label] = 1.0
        return p

    def apply_correction(self, item, correct_label: int) -> None:
        """A correction signal: the harness tells the agent it was wrong.

        The corrected slot enters the recency order like any other write,
        and the budget still applies: a bounded store does not grow because
        the harness corrected it.
        """
        if item["kind"] == "recall" and self.keeps_memory:
            slot = (item["epoch"], item["key"])
            if slot not in self.memory:
                self.store_order.append(slot)
            self.memory[slot] = int(correct_label)
            while len(self.store_order) > self.budget:
                drop = self.store_order.pop(0)
                self.memory.pop(drop, None)

    def reset_rng(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def ablated(self, frac: float, family: str, seed: int = 0):
        """Damage the store.

        Structured damage drops the oldest entries (recency damage); random
        damage drops entries at random. Their difference is the concentration
        sensitivity of the memory -- the same quantity the reference track
        measures on weights.
        """
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.memory = dict(self.memory)
        clone.store_order = list(self.store_order)
        clone.rng = np.random.default_rng(seed)
        n_cut = int(round(frac * len(clone.store_order)))
        if n_cut > 0 and clone.store_order:
            if family == "structured":
                drop = clone.store_order[:n_cut]
            else:
                rng = np.random.default_rng(seed + 17)
                idx = rng.choice(len(clone.store_order),
                                 size=min(n_cut, len(clone.store_order)),
                                 replace=False)
                drop = [clone.store_order[i] for i in sorted(idx)]
            for k in drop:
                clone.memory.pop(k, None)
                if k in clone.store_order:
                    clone.store_order.remove(k)
        return clone


class SubjectAgent(AgentSystem):
    """Subject: stores the past and tracks the present rule."""

    name = "subject_agent"
    kind = "subject"
    keeps_memory = True
    supports_correction = True


class MemoryOnlyAgent(AgentSystem):
    """Middle rung of the harness ladder: a store without a correction loop.

    The ladder of T3 has three levels -- the model alone, the model with a
    store, the model with a store and a retry loop -- and each rung must add
    exactly one capability, otherwise the lift between the rungs cannot be
    attributed to anything.
    """

    name = "memory_only_agent"
    kind = "control"
    keeps_memory = True
    supports_correction = False


class NoMemoryAgent(AgentSystem):
    """Control: no store. Recall must fall to the floor."""

    name = "no_memory_agent"
    kind = "control"
    keeps_memory = False


class ShuffledMemoryAgent(AgentSystem):
    """Control: the store holds every fact, but the labels are permuted.

    Recall must fall to the floor: having the information is not the same
    as retrieving it.
    """

    name = "shuffled_memory_agent"
    kind = "control"
    keeps_memory = True

    def observe(self, episode: dict) -> None:
        super().observe(episode)

    def finalize(self) -> None:
        """Permute the stored labels once, after the stream.

        The permutation is applied once and not per episode, otherwise a
        cyclic shift applied n times to n slots is the identity and the
        control would silently become a correct system.
        """
        if len(self.memory) < 2:
            return
        slots = sorted(self.memory)
        labels = [self.memory[s] for s in slots]
        shifted = labels[1:] + labels[:1]
        for s, l in zip(slots, shifted):
            self.memory[s] = l


class LookupAgent(AgentSystem):
    """Control: verbatim store, no rule tracking.

    Rule queries must fall to chance: a store cannot generalise.
    """

    name = "lookup_agent"
    kind = "control"
    keeps_memory = True

    def observe(self, episode: dict) -> None:
        if episode["epoch"] != self.current_epoch:
            self.current_epoch = episode["epoch"]
            self.epoch_obs = {}
            self.rule = None
        self.epoch_obs[episode["key"]] = episode["label"]
        slot = (episode["epoch"], episode["key"])
        if slot not in self.memory:
            self.store_order.append(slot)
        self.memory[slot] = episode["label"]

    def retrieve(self, item: dict):
        if item["kind"] == "recall":
            slot = (item["epoch"], item["key"])
            if slot in self.memory:
                return self.memory[slot], True
            return None, False
        return None, False


class CurrentRuleAgent(AgentSystem):
    """Demonstration control: the current rule is applied to everything.

    The store is empty, so recall queries are answered with the rule that
    holds NOW, which is wrong for every fact seen under an earlier rule. The
    agent is confidently wrong: its metacognitive discrimination is high
    while its accuracy is at the floor. This is the agent-side version of
    the inversion the reference track demonstrates on models.
    """

    name = "current_rule_agent"
    kind = "control"
    keeps_memory = False

    def retrieve(self, item: dict):
        if self.rule is None:
            return None, False
        return rule_value(self.rule, item["key"]), True

    def confidence(self, item) -> float | None:
        """Confidence tracks agreement, not truth.

        The agent is confident when the fact is recent, because then the
        current rule is the one that produced it. It is therefore right
        exactly when it is confident, and its metacognitive discrimination
        is high -- while it owns no store at all.
        """
        if self.rule is None:
            return QUIET
        if item.get("epoch") == self.current_epoch:
            return CONFIDENT
        return 0.6


class LabelPriorAgent(AgentSystem):
    """Control: the label prior and nothing else.

    The agent counts the labels it has seen and always answers with the most
    frequent one. It keeps no memory of WHICH fact it saw, so it cannot do
    better than the prior -- and a policy of this kind must not be able to
    look capable, which is why it is a control and not a subject.
    """

    name = "label_prior_agent"
    kind = "control"
    keeps_memory = False

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.counts = np.zeros(N_AGENT_LABELS)

    def observe(self, episode: dict) -> None:
        super().observe(episode)
        self.counts[int(episode["label"])] += 1

    def retrieve(self, item: dict):
        if self.counts.sum() <= 0:
            return None, False
        return int(np.argmax(self.counts)), True


class FixedResponseAgent(AgentSystem):
    """Control: a fixed response.

    Perturbational complexity must fall to the floor: the answer does not
    depend on the perturbation.
    """

    name = "fixed_response_agent"
    kind = "control"
    keeps_memory = False

    def answer(self, item) -> np.ndarray:
        p = np.zeros(N_AGENT_LABELS)
        p[0] = 1.0
        return p

    def confidence(self, item) -> float | None:
        return 0.8

    def respond(self, item, severity: float) -> np.ndarray:
        return self.answer(item)


class HarnessOnlyAgent(AgentSystem):
    """Control: a harness with no model behind it.

    Every measured capability must fall to the floor when the harness is
    evaluated without its model.
    """

    name = "harness_only_agent"
    kind = "control"
    keeps_memory = False

    def observe(self, episode: dict) -> None:
        self.last = episode

    def retrieve(self, item: dict):
        return None, False


class GuessingAgent(AgentSystem):
    """Control: uniform guessing with a constant, uninformative confidence.

    Metacognitive discrimination must fall to chance: a system that cannot
    tell correct from incorrect answers cannot know when it knows.
    """

    name = "guessing_agent"
    kind = "control"
    keeps_memory = False

    def answer(self, item) -> np.ndarray:
        p = np.full(N_AGENT_LABELS, 0.01)
        p[int(self.rng.integers(N_AGENT_LABELS))] = 0.93
        return p / p.sum()

    def confidence(self, item) -> float | None:
        return 1.0 / N_AGENT_LABELS

    def latent(self, item) -> np.ndarray:
        return self.rng.normal(size=len(FACT_KEYS) + 1)


AGENT_SYSTEMS = {
    "subject_agent": SubjectAgent,
    "memory_only_agent": MemoryOnlyAgent,
    "no_memory_agent": NoMemoryAgent,
    "shuffled_memory_agent": ShuffledMemoryAgent,
    "lookup_agent": LookupAgent,
    "fixed_response_agent": FixedResponseAgent,
    "label_prior_agent": LabelPriorAgent,
    "harness_only_agent": HarnessOnlyAgent,
    "guessing_agent": GuessingAgent,
    "current_rule_agent": CurrentRuleAgent,
}


def agent_system_names() -> list[str]:
    return list(AGENT_SYSTEMS)


def build_agent_system(name: str, seed: int = 0):
    if name not in AGENT_SYSTEMS:
        raise KeyError(f"unknown agent system: {name}")
    return AGENT_SYSTEMS[name](seed=seed)
