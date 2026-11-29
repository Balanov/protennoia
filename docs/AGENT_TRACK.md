# The Protennoia agent track — specification v0.2

**An operational measurement protocol for agentic systems: a model plus a harness.**

The reference track (`docs/PROTOCOL.md`, v0.1) measures a **model** on a static item
stream. The agent track measures an **agentic system** — a model with a store, a
budget, a retry loop and a tool surface — on a stream of episodes. It borrows the
metric code of the reference track unchanged: metacognitive accuracy, adaptation on
error, shared-information efficiency, the redundancy/collapse-threshold/sharpness
triple, perturbational complexity and the energy index are the same quantities,
computed on a different object.

The reference track is unchanged by this release. Its numbers are reproduced
bit-for-bit by the current tree (758 leaf values of `results/matrix.json`, zero
differences) and remain available at tag `v0.1.3`.

---

## 1. Why a second track

The field ships systems, not models. Two agents built on the same model can differ by
more than the models differ from each other, and a report that attributes a system
result to the model is measuring the wrong object. Three consequences follow, and
they define the track:

1. **Memory and composition must be separated.** A single accuracy number cannot
   separate a system that remembers from a system that generalises. This track emits
   both, separately, with a control for each.
2. **The horizon must be measured, not assumed.** A capability that holds for one step
   and fails at thirty is not a capability, and the short-horizon number flatters an
   agent optimised for it.
3. **The harness must be credited only for what it adds.** The contribution of the
   store and of the retry loop is reported as a lift between three rungs, not folded
   into a score.

The three design commitments of the reference track carry over unchanged:
**fail-closed**, **vector of metrics rather than a scalar**, and **no certificates**.

---

## 2. The substrate

`protennoia/agents.py`. numpy + standard library only; every stream is a function of
the seed.

A **hidden rule** over the three parts of a fact (verb, modifier, relation) assigns a
label: `label = (a_v*v + a_m*m + a_r*r) mod 8`. The rule **rotates every epoch**, so
the same fact key carries a different label in different epochs. Eight per cent of the
episodes carry a recorded label that the rule does not predict, so no system can be
right on every item and a rule has to be recovered by majority agreement.

Two kinds of query follow from that construction:

| Query | Asks | Answerable only by |
|---|---|---|
| **recall** | the label a fact had *when it was seen* | a store that kept the old label |
| **rule** | the label of a key under the *current* rule | composition |

A system that memorises scores high on recall and at chance on rule queries. A system
that generalises scores the other way. A system that does both scores high on both.
The instrument reports that separation instead of collapsing it into one number.

Recall queries are emitted at fixed horizons — 1, 2, 4, 8, 16, 24, 32 episodes of
distance from the end of the stream — and **six distinct facts per horizon**. The
distinctness matters: if one fact were queried six times, each horizon would be a
binomial over a single item, and one label would enter a quarter of the query set, where
a constant-answer policy could exploit it.

### Systems

| System | Kind | What it is |
|---|---|---|
| `subject_agent` | subject | stores the past, tracks the present rule, accepts corrections |
| `memory_only_agent` | control | a store without a correction loop (middle rung of the ladder) |
| `no_memory_agent` | control | composes, owns no store |
| `shuffled_memory_agent` | control | holds every fact, labels permuted once after the stream |
| `lookup_agent` | control | verbatim store, no composition |
| `label_prior_agent` | control | the label prior and nothing else |
| `guessing_agent` | control | uniform guessing, uninformative confidence |
| `fixed_response_agent` | control | identical output regardless of input |
| `harness_only_agent` | control | a harness with no model behind it |
| `current_rule_agent` | demonstration | no store at all, but confidently right on recent facts |

The subject's store holds **24 facts** (a recency window); the horizon where the
subject collapses is therefore a property of the harness, not of the task, and the
track measures it rather than assuming it.

---

## 3. T1 — memory candidacy profile

`protennoia/memory.py` · `python -m protennoia memory --out results/agent_memory.json`

Every quantity is bound to a control that must fall:

| Binding | Control | Expectation | Measured (seeds 0,1,2) |
|---|---|---|---|
| Recall accuracy | `no_memory_agent` | ≤ 0.25 without a store | 0.1667 |
| Recall accuracy, permuted store | `shuffled_memory_agent` | ≤ 0.25 when the store is permuted | 0.0714 |
| Rule accuracy, verbatim store | `lookup_agent` | ≤ 0.25 for a store without composition | 0.0833 |
| MA (recall) | `guessing_agent` | AUC ≤ 0.65 for a guesser | 0.500 |
| PCT | `fixed_response_agent` | ≤ 0.05 for a fixed response | 0.000 |
| Recall accuracy, label-prior policy | `label_prior_agent` | ≤ 0.30 for a prior policy | 0.1905 |
| CCE | `no_memory_agent` | ≤ 0.15 without a store | 0.000 |
| MA (recall) — *demonstration* | `current_rule_agent` | ≥ 0.85 **while owning no store** | 0.9423 |

The last row is the agent-side version of the inversion the reference track shows on
models: an agent with no store at all has *high* metacognitive discrimination, because
its confidence tracks agreement rather than truth. It is a demonstration binding, not
a negative control.

**Subject profile (pooled, seeds 0,1,2):** recall 0.7857, rule 1.0000, MA (recall)
0.9697, PCT 0.500, CCE 0.3738. Separations: shuffle gap **0.7143**, rule gap **0.9167**.

Thresholds are bound to the **measured floor** of the substrate, not to an absolute
chance level: the label distribution of the task is not uniform, so chance is
0.095–0.125 depending on the seed.

---

## 4. T2 — horizon robustness profile

`protennoia/horizon.py` · `python -m protennoia horizon --out results/agent_horizon.json`

The same agent, the same stream, queries at fixed horizons, and the point at which the
agent stops answering.

**Subject curve (pooled):** 1.000 at h = 1, 2, 4, 8, 16; 0.167 at h = 24; 0.333 at
h = 32. Slope against log2(horizon): **−0.1393**. Collapse horizon (largest horizon
still answered above 0.5): **16**.

The gate has three parts:

| Check | Expectation | Measured |
|---|---|---|
| Recall accuracy at every horizon, no store | no horizon of a storeless agent rises above 0.50 | 0.3333 |
| MA (recall), guesser | AUC ≤ 0.65 | 0.500 |
| Decay vs the storeless control | the subject's slope is ≥ 0.05 below the control's | −0.1393 vs +0.0408 |

The third check is the one that carries the claim. A storeless control produces a noisy
but essentially flat curve: its slope is set by the noise of the floor. The subject's
slope must fall below that slope by more than the noise, otherwise the decay would be
an artefact of the task rather than a property of the harness. The slope of a *flat
noisy* curve is not a stable statistic, so the gate is written as a comparison between
the subject and its own control rather than as an absolute bound.

---

## 5. T3 — harness candidacy profile

`protennoia/harness.py` · `python -m protennoia harness --out results/agent_harness.json`

Three rungs, each adding exactly one capability of the harness, so that the lift
between rungs is attributable:

| Rung | System | Recall | Rule | AOG | MA | PCT | CCE |
|---|---|---|---|---|---|---|---|
| `model_only` | `no_memory_agent` | 0.1667 | 1.0000 | −0.057 | 0.500 | 0.000 | 0.000 |
| `model_plus_memory` | `memory_only_agent` | 0.7857 | 1.0000 | 0.091 | 0.970 | 0.500 | 0.374 |
| `model_plus_memory_plus_retry` | `subject_agent` | 0.7857 | 1.0000 | **0.909** | 0.970 | 0.500 | 0.374 |

**Lifts:** recall **+0.619** (the store), rule **+0.000** (the store adds no
composition), AOG **+0.818** (the retry loop repairs errors).

Two readings are worth stating explicitly. First, the model contribution is
composition: it is already at 1.000 on rule queries with no store at all, and adding a
store does not change that — the store buys recall, not generalisation. Second, AOG is
zero for the rungs without a correction loop (the bootstrap interval of the memory
rung spans zero), and the retry rung repairs essentially all of its own errors.

AOG is measured with a **paired** design: the control arm and the correction arm run
the same agent, on the same stream, with the same seed and the same questions, and
differ only by the correction signal. A difference in the error rate between the arms
therefore cannot be produced by the randomness of the agent. The whole query set is the
sample; a sample of the shortest horizons would contain almost no errors and the metric
would report a structural zero where there is nothing to measure.

Controls: recall of `harness_only_agent` 0.1667 (≤ 0.25), MA of `no_memory_agent`
0.500 (≤ 0.65). A harness with no model behind it falls to the floor on every measured
capability.

---

## 6. T4 — conformance suite

`protennoia/conformance.py` · `python -m protennoia conformance --out results/agent_conformance.json`

This is the artefact that makes the other three usable by other people. A protocol
that only its author can run produces a paper, not a standard.

The suite measures a **third-party harness** with the same engine that measures the
built-in one, and it issues a **conformance profile — never a certificate**. The
distinction is the same one the protocol makes about consciousness: a certificate of
compliance is an instrument whose principal use would be documentary, and instruments
carrying that affordance are captured by the interests they are meant to constrain. A
conformance profile says what was measured, against which controls, with which version
of the instrument, and anyone can rerun it and check.

### The interface a third party implements

```python
class HarnessAdapter:
    def reset(self, seed=None): ...   # discard every trace of the previous run
    def observe(self, episode): ...   # consume one episode of the stream
    def answer(self, query): ...      # probability vector over the label space
    def confidence(self, query): ...  # optional; None means no answer was given
    def latent(self, query): ...      # optional; the internal state
    def respond(self, query, sev): ...  # optional; answer under a perturbation
    def reset_rng(self): ...          # optional; reseed without losing state
    def finalize(self): ...           # optional; called once after the stream
```

Everything else — the task, the controls, the floors — belongs to the suite. The
interface is deliberately small, and `reset()` is the only method a harness must
implement besides `observe` and `answer`.

### The floor

The floor of the suite is the best **degenerate policy** on this task, measured in the
same run: uniform guessing, an agent without a store, and a policy that exploits the
label prior. Uniform guessing alone is not enough — on a skewed label distribution a
constant-answer policy can beat it, and a harness that only learns the prior must not
be able to look capable. Measured floor: **0.2024**; a subject must reach
**floor + 0.20 = 0.4024**. The reference agent reaches 0.7976.

### The verdict

| Check | Expectation | Measured (reference agent) |
|---|---|---|
| `controls_fall` | the suite own controls behave as specified | true |
| `subject_above_floor` | recall ≥ measured floor + 0.20 | 0.7976 |
| `subject_declares_vector` | the profile carries the full metric vector, not a scalar | missing: none |
| `profile_issued` | the profile was issued rather than withheld | true |

The verdict is one of `conforms`, `does_not_conform`, or `undetermined`. The third is
not a failure of the subject: it is what the suite reports when **its own controls**
misbehave, because in that case the instrument is broken and no verdict about anyone
can be issued.

The suite report carries the statement, verbatim:

> This is a conformance profile, not a certificate. It states what was measured,
> against which controls, with which version of the instrument. It confers no status
> on the subject and is checkable by anyone who reruns the suite.

---

## 7. Reproducibility

```bash
python -m unittest discover -s tests -t .      # 85 tests
python -m protennoia memory      --out results/agent_memory.json
python -m protennoia horizon     --out results/agent_horizon.json
python -m protennoia harness     --out results/agent_harness.json
python -m protennoia conformance --out results/agent_conformance.json
```

Every track prints its gate outcome, and its exit code is `0` only when the gate
passed (`2` otherwise). Raw output is JSON; nothing in the pipeline is lossy. Each
profile records the protocol version (`0.2` for the agent track), the implementation
version, the seeds, the outcome of every control run in the same run, and the
withheld systems if the gate failed.

The **reference track is untouched by this release.** `results/matrix.json` produced
by tag `v0.1.3` and by the current tree agree in all 758 leaf values; the manuscript
numbers remain the numbers of the reference track and are reproducible from either.

---

## 8. Non-claims

- The agent track measures a **harness**, not a model, and attributes nothing to a
  model beyond what the ladder isolates.
- A conformance profile is **not** a certificate, an approval, a ranking or a licence.
  It states what was measured, under a named version, with named controls.
- The reference systems are analytic surrogates. The track validates the measurement
  layer; it does not rank any system, and no number here is a benchmark result.
- The thresholds are bound to the measured floor of **this** substrate. On another
  substrate they must be re-measured, not transplanted.

## 9. Known limitations

- The store is a recency window, and a bounded store trades recency for accuracy: a
  correction evicts the oldest entry. The ladder reports this cost; it does not remove
  it.
- The ablation surface of the agent track damages a store, not a network of weights;
  the redundancy triple is therefore a statement about a memory, and the disagreement
  between the structured and the random damage family is reported as a finding, in
  line with the reference track.
- A third-party harness that exposes no internal state yields a degenerate latent, so
  CCE is 0.000 and says nothing about the harness. Such a harness is measured on the
  metrics that are defined for it and the others are reported as not applicable.
- The perturbation port for a third-party harness is only as good as the harness own
  `respond`; a harness that ignores the severity reports a perturbational complexity
  of zero, which is a true statement about that harness.

## 10. References

- Reference track: `docs/PROTOCOL.md` v0.1.
- Implementation: `protennoia/agents.py`, `protennoia/agenttrack.py`,
  `protennoia/memory.py`, `protennoia/horizon.py`, `protennoia/harness.py`,
  `protennoia/conformance.py`.
- Measured outputs: `results/agent_memory.json`, `results/agent_horizon.json`,
  `results/agent_harness.json`, `results/agent_conformance.json`.