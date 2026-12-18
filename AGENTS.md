# Guide for contributors

Implements the numerical checks of "Option Pricing under Pólya Urn Type Processes" (Akahori, Chiba, Semba, Li; arXiv:2612.28464). See `README.md`.

## Layout
- `src/`: flat library modules (`measures` mixing measures and moments, `tree` moment-ratio tree, `pricing` closed-form/backward-induction prices, `limit_model` limiting diffusion, `smile`, `implied`, `functional`, `simulation`, `reporting`); `src/config.py` holds all parameters as module-level variables.
- `exp/`: one script per experiment (`exp1` … `exp7`).
- `data/generate_synthetic.py`: synthetic inputs (no market data is used).
- `tests/`: pytest suite for `src/` and the experiment workflows.
- `results/`: aggregate tables, static figures, `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (also `python -m pytest -m "not market_data"`; no test needs market data)
- Experiments: `python -m exp.exp1` … `python -m exp.exp6`; `python -m exp.exp7 --full`; `--full` on exp2, exp5, exp7 selects the paper-scale values (`*_PAPER` in `src/config.py`). `./reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py`, each with a comment on meaning, unit and source.
- Experiments call `src/` functions with their signatures; no private data generators.
- API keys, if ever needed, go only in an uncommitted `.env`.
- Never commit raw or derived market time series or `.html` plots; `results/` holds aggregate tables and `.png` figures.
- After a rerun the experiment commands overwrite `results/` files; check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
