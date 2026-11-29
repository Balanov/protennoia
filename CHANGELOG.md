# Changelog

All notable changes to the protocol are recorded here. The protocol version is
part of every profile; measurements taken under different versions are not
interchangeable.

## [0.2.0] - 2026-11-29

Adds the agent track: a second measurement track for agentic systems, four profile
artefacts, and a conformance suite for third-party harnesses. The reference track is
unchanged — `results/matrix.json` produced at tag `v0.1.3` and by this tree agree in
all 758 leaf values, so the numbers of the manuscript remain the numbers of the
reference track.

### Added
- `protennoia.agents`: the agentic substrate. A hidden rule over the three parts of a
  fact rotates every epoch; the store has a recency window; queries come in two kinds
  (recall — what a fact meant when it was seen; rule — what it means now); ten systems
  are provided (one subject, eight controls, one demonstration).
- `protennoia.agenttrack`: the engine. The metric code of the reference track applied to
  an episode stream, with the metric vector reported per query kind and the controls
  re-measured inside every profile.
- T1 `protennoia.memory`: the memory candidacy profile — seven control bindings and one
  demonstration binding, fail-closed.
- T2 `protennoia.horizon`: the horizon robustness profile — accuracy against horizon,
  slope against log2(horizon), collapse horizon, and a decay gate that compares the
  subject with its own storeless control.
- T3 `protennoia.harness`: the harness candidacy profile — a three-rung ladder (model /
  model + store / model + store + retry loop) and the lift that each rung contributes.
- T4 `protennoia.conformance`: the conformance suite — a small adapter interface for
  third-party harnesses, a floor measured over the degenerate policies, and a
  conformance profile that is explicitly not a certificate.
- CLI: `python -m protennoia memory|horizon|harness|conformance`, each exiting non-zero
  when its gate fails.
- 28 tests for the agent track (85 in total).
- `docs/AGENT_TRACK.md`: the versioned specification of the track.

### Fixed
- **Six queries per horizon were six copies of one fact.** The recall query builder
  emitted the same episode six times per horizon, so every horizon was a binomial over
  a single item and one label entered a quarter of the query set — which a
  constant-answer policy could then exploit. Recall queries now carry six distinct facts
  per horizon.
- **AOG was structurally zero for every subject.** The metric sampled the first sixteen
  recall queries, which are the shortest horizons, where a subject with a store rarely
  errs; there was no error signal to adapt to. The whole query set is now the sample,
  the two arms run with the same seed so they differ only by the correction, and the
  measured AOG of the retry rung is 0.909 against 0.091 for the rung without a
  correction loop.
- **CCE was reported as undefined for an agent with no state.** A representation with no
  variance carries no shared information, so its efficiency is zero and not undefined;
  the degenerate case is now reported explicitly.
- **A third-party adapter was shared between the runs of the suite.** The suite creates
  several subjects out of one adapter object, so state leaked between them. The adapter
  is now reset before each measured run, and the perturbation probe reseeds the
  randomness without discarding the accumulated state.
- **The label prior could be mistaken for capability.** The floor of the conformance
  suite was taken from uniform guessing alone, so on a skewed label distribution a
  constant-answer policy could reach floor + margin. The floor is now the best
  degenerate policy measured in the same run (guessing, no store, label prior).
- **A correction could grow a bounded store.** The correction signal wrote the fact
  into the memory without entering the recency order, so the budget was not enforced on
  it. The corrected slot now enters the recency order like any other write.

### Known limitations
- The agent track measures a harness, not a model, and the reference systems remain
  analytic surrogates: the track validates the measurement layer, it does not rank
  anything.
- The thresholds are bound to the measured floor of this substrate. On another
  substrate they must be re-measured, not transplanted.
- A third-party harness that exposes no internal state yields a degenerate latent, so
  CCE says nothing about it and is reported as not applicable.

## [0.1.0] - 2026-11-18

Initial release.

### Added
- Seven metrics: MA (+ECE), AOG, CGS (+SG-gap), CCE, R/Delta_c/kappa, PCT, EIB.
- Control registry: seven negative controls plus one demonstration binding.
- Fail-closed evaluation gate; no profile is issued when a control misbehaves.
- Ten reference systems: eight controls, two subjects.
- Profile schema with protocol version, implementation version, seed, per-metric
  uncertainty, and the control outcomes of the same run. No aggregate field.
- Deterministic reference implementation (numpy + stdlib only).

### Design decisions taken in this version
- **ESL replaced by AOG.** Error-signal latency is undefined for systems with no
  in-episode correction loop, which is most static inference-time systems. AOG
  measures the effect of the error signal and is defined for every system.
- **ARI replaced by (R, Delta_c, kappa).** The conventional scalar index is not
  invariant to the width of the chosen ablation window and leaves the unit
  interval after a few points of degradation. Both ablation families are run and
  reported; their disagreement is a finding, not a defect.
- **CCE redefined** as the between-class / total variance ratio of the
  representation, estimated against the task label. The earlier reciprocal-of-a-
  product form was gameable: shrinking the latent improved the score.
- **PCT measured with total variation**, not cosine, and averaged over draws per
  condition, so that stochasticity is not mistaken for differential response.
- **No certification.** The protocol issues a profile and declines to be usable
  as a permit.

### Known limitations
- The reference systems are analytic surrogates, not competitive models. The
  protocol validates the measurement layer; it does not rank models.
- The perturbational-complexity port has no established precedent and is the
  least mature component.
- Human reference values are incomplete for R and Delta_c, and are reported as
  ranges with task qualifiers rather than as points.
- Energy comparison is relative to a reference system; absolute cross-substrate
  comparison is not meaningful.

## [0.1.3] - 2026-11-18

Adds the live-model track (measured language models under the same protocol as
the reference systems) and fixes two defects that the live track exposed.

### Added
- `protennoia.ollama`: an adapter that measures a served LLM under the same
  metric code as the reference systems. Confidence is the model's own token
  log-probability over the option letters; the answer is constrained to a
  single option letter and thinking mode is disabled.
- Profile of six locally served models (8B-27B, instruction-tuned and base),
  with per-metric uncertainty and throughput.
- 11 new tests (57 in total), including an offline stub of a served model so
  that the live track is covered without a running inference server.

### Fixed
- **AUC uncertainty for mostly correct subjects.** The pooled percentile
  bootstrap degenerates when a subject has few minority-class items: a
  resample can contain too few of them, the AUC of such a resample collapses
  towards 0 or 1, and those replicates enter the percentile interval. The
  interval can even fail to contain the point estimate it is meant to bracket.
  The estimator is now a label-stratified bootstrap that resamples within each
  class and resamples values and labels together. For a perfectly separable
  subject the old estimator reported [0.28, 0.70] around an AUC of 1.00; the
  new one reports [1.00, 1.00]. This changes published AUC intervals and
  invalidates the intervals in earlier versions of the results file.
- **CCE was not withheld for served models.** The serving API exposes no
  internal representation of the subject, so the probe that stood in for it
  measured a separate host embedding model: it saturated near 1.0 for every
  model, including ones that answered incorrectly, and would have ranked a
  trivial answerer above a structured one. CCE is now computed as a probe,
  reported as an artefact, and withheld from the profile -- the fail-closed
  rule applied to our own extension of the protocol. Two of the seven metrics
  (MA with ECE, and CGS) remain well defined for a served model.
- Version strings in the Ollama adapter were hard-coded and disagreed with the
  package version; they now come from the package constants.

### Known limitations
- The live track measures local models on one host with one embedding model;
  results are not a model ranking and do not transfer to other hardware.
- CGS is at ceiling for the models measured (accuracy 0.93-0.98 on the base
  split), so the task suite does not discriminate among them. A harder
  compositional split is required before the metric can separate strong
  systems.