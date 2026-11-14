"""Evaluation harness for the Input Understanding Engine (IUE).

Implements the evaluation framework described in
"Evaluation Framework: Input Understanding Engine":

  * one headline metric per module, tied to a downstream consequence
  * a frozen golden set with a fixed slicing taxonomy on every item
  * isolated vs in-situ scoring, with the cascade loss reported between them
  * an oracle ablation that ranks modules by end-to-end headroom
  * CI release gates (blocking floor / regression / parity / latency / soft)

Everything here runs on the standard library with seeded mock models, so the
harness can be exercised end to end before any real model is wired in.
"""

__version__ = "0.1.0"
CONTRACT_VERSION = "1.0"
NORMALIZER_VERSION = "1.0"
