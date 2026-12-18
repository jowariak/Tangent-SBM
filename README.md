# Tangent Schrödinger Bridge Matching: Learning Stochastic Transport with Mechanistic Sensitivities

**Accepted at ICLR 2027 (Main Track)**

[Project website](https://jowariak.github.io/Tangent-SBM/) · [Paper / OpenReview](https://openreview.net/forum?id=XSQLI6ufkJ)

Research code for **Tangent Schrödinger Bridge Matching (Tangent-SBM)**.
The method supervises how learned stochastic transports respond to physical
parameter changes, in addition to fitting endpoint observations.

The code distinguishes realization-level squared response matching from
independent-rollout matching of conditional-mean responses. Gaussian and
PDEBench use squared response matching; double well and stochastic
Navier–Stokes (SNS) include the mean-response objective and its single-rollout
control.

## Release contents

- Dataset generation, conditional/unconditional bridges, and tangent training.
- Conditional GSBM/TSBM adapters with third-party attribution and source manifests.
- Target, coverage, rollout, budget, and alternative-predictor controls.
- Frozen-checkpoint evaluation and resumable Monte Carlo convergence checks.


## Setup

Use Python 3.11 and a PyTorch installation appropriate for your hardware.
The results here were produced with PyTorch 2.8.0+cu128.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lowdim_mc_checks/self_test.py
```

GPU training is recommended for field experiments. The last command runs small
CPU tests of tangent propagation, endpoint prediction, and paired finite changes. SNS additionally requires the external SPDEBench
solver; see [dataset and experiment entry points](docs/EXPERIMENTS.md).

Run scripts from the repository root. Each primary script supports `--help`.

## Documentation

- [Experiment and dataset entry points](docs/EXPERIMENTS.md)
- [Third-party code](THIRD_PARTY.md)

