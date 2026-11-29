"""Protennoia Protocol -- an operational, substrate-agnostic measurement
protocol for AI cognitive candidacy.

Two tracks share one metric code:

  * the reference track (v0.1) measures a MODEL on a static item stream;
  * the agent track (v0.2, `protennoia.agents`, `protennoia.agenttrack` and the
    four profile modules) measures an AGENTIC SYSTEM -- a model plus a harness
    with a store, a budget and a correction loop -- on an episode stream.

numpy + standard library only. Deterministic. No network, no accelerator.
"""
from .agenttrack import AGENT_PROTOCOL_VERSION
from .protocol import PROTOCOL_VERSION, IMPLEMENTATION_VERSION, evaluate_system, run_matrix
from .systems import system_names

__all__ = ["PROTOCOL_VERSION", "AGENT_PROTOCOL_VERSION", "IMPLEMENTATION_VERSION",
           "evaluate_system", "run_matrix", "system_names"]
__version__ = IMPLEMENTATION_VERSION