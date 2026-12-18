# Option Pricing under Pólya Urn Type Processes

Replication of: Jirô Akahori, Yu Chiba, Yûki Semba, Yang Li, "Option Pricing under Pólya Urn Type Processes", arXiv:2612.28464 (November 2026), Ritsumeikan University.

The paper studies a binomial stock-price tree whose risk-neutral transition probabilities follow a generalized Pólya urn. Recombination and exchangeability hold if and only if q_{r,w} and α_{r,w} are moment ratios of two probability measures μ_q, μ_α on [0,1] (Theorem 2.3). This gives closed-form option prices (Theorems 2.6, 2.9), a separation of path-dependent prices into a lattice-path count and moments (Proposition 2.12), a characterisation of implied binomial trees (Proposition 2.14), and a scaling limit to a generalized Black–Scholes / local-volatility model with Bayesian learning (Section 3). The paper is theoretical and has no empirical tables, so the experiments verify its identities and limit theorems numerically. No market data is used; all inputs are synthetic.

## Experiments

| Module | Content | Paper reference |
|---|---|---|
| `exp.exp1` | Moment-ratio tree; recombination, exchangeability, martingale, closed-form price, classical Pólya urn | Section 2.1–2.3, Theorems 2.3, 2.7 |
| `exp.exp2` | Closed-form European prices vs backward induction and Monte Carlo | Theorems 2.6, 2.9, (2.34)–(2.35) |
| `exp.exp3` | Separation of path-dependent prices, reflection barrier count, implied-tree moment problem | Propositions 2.12, 2.14, Example 2.13 |
| `exp.exp4` | Tree prices converge to the generalized Black–Scholes formula (Beta, finite mixture, Takaoka) | Section 3.1–3.4, Corollary 3.6 |
| `exp.exp5` | Limiting local-volatility model: posterior means, market price of risk, learning, local-volatility repricing | Section 3.3, Propositions 3.8–3.11, 3.14 |
| `exp.exp6` | Smile approximation and long-maturity ATM volatility decay | Propositions 3.16, 3.17 |
| `exp.exp7` | Asian and barrier prices on n-step trees vs the continuous model | Theorem 3.20, Corollaries 3.21–3.22 |

Results and the paper comparison are in `results/RESULTS.md`.

## Usage

```bash
pip install -r requirements.txt
python -m pytest                 # unit and workflow tests
python -m exp.exp1               # likewise exp2 ... exp6
python -m exp.exp7 --full        # paper-configuration Monte Carlo size
./reproduce.sh                   # tests and all experiments (about 16 minutes)
```

`--full` (exp2, exp5, exp7) selects the `*_PAPER` values of `src/config.py`. Parameters not given in the paper are marked "not specified in the paper" there. Each run overwrites the files in `results/`.
