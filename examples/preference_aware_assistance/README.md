# Preference-aware intervention evaluation

An optional, synthetic, post-gate experiment, separate from MemProBench.
Run from this directory:

    python evaluate.py --self-test
    python evaluate.py

For independent cases, pass --cases cases.json (see synthetic_cases in the
source for the schema). gate_fire must be a recorded boolean from the existing
GPM gate, not a label or a prediction derived from the expected outcome.
Evidence IDs, clocks, budget in minor currency units, dismissals and preferences
must be independently supplied. The sample gate decisions and labels are
scripted, not actual model outputs. Do not compare these scores with paper
Hit/Perfect metrics. No personal memories or Ego4D recordings are included.

The policy only suppresses or permits a recommendation; it cannot perform an
external action. The example does not alter the core gate or benchmarks.
Actual GPM trace integration and independent evaluation remain necessary.
AI-assisted code; tests are provided but execution has not been verified.

A personal experience assistant such as [LifeCanvas OS](https://github.com/suhasagg/LifeCanvas-OS) could consume recommendation decisions through a future adapter. It is independently maintained by the contributor and is not required for this example. No live interoperability is claimed.
