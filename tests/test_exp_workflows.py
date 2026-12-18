"""Integration tests of the experiment workflows (exp1-exp3) on small configurations.

The experiment functions read their parameters from ``src.config`` at call time, so the configuration is shrunk with
``monkeypatch``.  ``main()`` functions are only called with ``config.RESULTS_DIR`` redirected to ``tmp_path``; the
repository's ``results/`` directory is never written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from data.generate_synthetic import likelihood_ratio_ordered_pairs, three_point_pair
from exp import exp1, exp2, exp3
from src import config
from src.measures import DiscreteMeasure
from src.pricing import knockout_phi, path_count, reflection_count
from src.reporting import write_json, write_table

TOL = config.TOL_IDENTITY
REPO_RESULTS = Path(__file__).resolve().parents[1] / "results"


def snapshot(directory: Path) -> dict[str, tuple[int, int]]:
    """(size, mtime_ns) of every file below ``directory``."""
    if not directory.exists():
        return {}
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in directory.rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def isolated_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Redirect all result writers to tmp_path and check afterwards that the repo results are untouched."""
    before = snapshot(REPO_RESULTS)
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / "results"))
    yield
    assert snapshot(REPO_RESULTS) == before


@pytest.fixture
def small_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "EXP1_PATH_DEPTH", 8)
    monkeypatch.setattr(config, "EXP2_MATURITIES", (6, 10))
    monkeypatch.setattr(config, "EXP2_STRIKES", (90.0, 100.0, 110.0))
    monkeypatch.setattr(config, "EXP2_PATH_CHECK_DEPTH", 8)
    monkeypatch.setattr(config, "EXP3_ENUM_DEPTHS", (4, 6, 8))
    monkeypatch.setattr(config, "EXP3_REPRICE_DEPTH", 10)
    monkeypatch.setattr(config, "EXP3_REPRICE_PAIRS", 8)
    monkeypatch.setattr(config, "EXP3_REPRICE_BRUTE_PAIRS", 2)


# ----- reporting -----


def test_reporting_writes_into_redirected_directory(tmp_path: Path) -> None:
    csv_path = write_table("t.csv", [{"a": 1, "b": 2.5}, {"a": 3, "b": 4.5}])
    json_path = write_json("t.json", {"x": np.float64(1.5)})
    assert Path(csv_path).parent == tmp_path / "results"
    assert Path(csv_path).read_text().splitlines() == ["a,b", "1,2.5", "3,4.5"]
    assert json.loads(Path(json_path).read_text()) == {"x": 1.5}
    with pytest.raises(ValueError):
        write_table("empty.csv", [])


# ----- exp1 -----


def test_exp1_identities_for_all_pairs(small_config: None) -> None:
    pairs = dict(likelihood_ratio_ordered_pairs())
    pairs["ThreePoint(0.3,0.5,0.7)"] = three_point_pair()
    for name, (mu_q, mu_a) in pairs.items():
        row = exp1.analyse_pair(name, mu_q, mu_a, 15, config.S0)
        assert row["admissible"], name
        assert row["max_identity_residual"] < TOL, name
        assert row["path_up_vs_down_predecessor_log"] < TOL
        assert row["path_closed_form_vs_pathwise_log"] < TOL
        assert row["res_min_alpha_minus_q"] > 0
        assert row["res_max_d"] < 1 < 1 + row["res_max_u_minus_1_min"]
        assert row["res_min_q"] > 0 and row["res_max_q"] < 1
        assert row["enum_path_prob_vs_moment_max_abs"] < TOL
        assert row["enum_likelihood_ratio_vs_price_max_rel"] < TOL
        assert row["enum_total_prob_q"] == pytest.approx(1.0, abs=TOL)
        assert row["enum_total_prob_alpha"] == pytest.approx(1.0, abs=TOL)
        assert abs(row["enum_martingale_E_ST_minus_S0"]) < 1e-8


def test_exp1_classical_urn_and_quadrature() -> None:
    rows = exp1.classical_urn_check(12)
    assert len(rows) == len(config.EXP1_BETA_CASES)
    assert max(r["max_abs_error_vs_polya_urn"] for r in rows) < TOL
    quad = exp1.quadrature_check(depth=5)
    assert quad["max_abs_q_diff"] < 1e-8
    assert quad["max_abs_alpha_diff"] < 1e-8


def test_exp1_main_writes_only_to_tmp_results(monkeypatch: pytest.MonkeyPatch, small_config: None, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "EXP1_DEPTH", 10)
    monkeypatch.setattr(exp1, "quadrature_check", lambda depth=5: {"depth": depth, "max_abs_q_diff": 0.0, "max_abs_alpha_diff": 0.0})
    summary = exp1.main()
    assert summary["all_pairs_admissible"]
    assert summary["max_identity_residual_all_pairs"] < TOL
    assert summary["max_classical_urn_error"] < TOL
    out = {p.name for p in (tmp_path / "results").iterdir()}
    assert out == {"exp1_identities.csv", "exp1_classical_urn.csv", "exp1_summary.json"}


# ----- exp2 -----


def test_exp2_pair_library_is_likelihood_ratio_ordered() -> None:
    lib = exp2.pair_library()
    assert set(lib) == {"Beta(2,2)/Beta(4,2)", "Beta(1,1)/Beta(3,1)", "TwoPoint(0.4,0.6)"}
    mu_q, mu_a = lib["TwoPoint(0.4,0.6)"]
    assert isinstance(mu_q, DiscreteMeasure) and isinstance(mu_a, DiscreteMeasure)
    ratio = mu_a.weights / mu_q.weights
    assert np.all(np.diff(ratio) >= 0)


def test_exp2_run_prices_agree_and_mc_within_four_standard_errors(small_config: None) -> None:
    rows, extra = exp2.run(n_paths=20_000)
    assert len(rows) == 3 * len(config.EXP2_INITIAL_STATES) * 2 * 3
    for r in rows:
        tag = (r["pair"], r["R0"], r["W0"], r["T"], r["K"])
        assert r["abs_err_thm29_vs_backward"] < TOL, tag
        assert r["abs_err_thm26_vs_backward"] < TOL, tag
        assert abs(r["digital_cf"] - r["digital_backward"]) < TOL, tag
        assert abs(r["general_cf"] - r["general_backward"]) < TOL, tag
        assert r["law_closed_vs_quadrature"] < TOL, tag
        assert abs(r["martingale_E_ST_minus_S0"]) < 1e-8, tag
        assert r["itm_is_upper_interval"], tag
        assert 0 <= r["Q_ST_gt_K"] <= r["Q_alpha_ST_gt_K"] <= 1, tag
        assert r["call_thm29"] == pytest.approx(r["call_backward"], abs=TOL)
        # MC within 4 standard errors (a vanishing standard error means a degenerate indicator, so estimates must match)
        for est, se, ref in (
            (r["call_mc_thm29"], r["call_mc_se"], r["call_thm29"]),
            (r["call_mc_direct"], r["call_mc_direct_se"], r["call_backward"]),
            (r["digital_mc"], r["digital_mc_se"], r["digital_backward"]),
            (r["general_mc"], r["general_mc_se"], r["general_backward"]),
        ):
            assert abs(est - ref) <= 4 * se + 1e-12, tag
    for pr in extra["path_rows"]:
        assert pr["path_prob_vs_moment_max_abs"] < TOL
        assert pr["path_prob_alpha_vs_moment_max_abs"] < TOL
        assert pr["likelihood_ratio_vs_price_max_rel"] < TOL
        assert pr["likelihood_ratio_vs_mixture_ratio_max_rel"] < TOL
        assert pr["total_prob_q"] == pytest.approx(1.0, abs=TOL)
        assert pr["total_prob_alpha"] == pytest.approx(1.0, abs=TOL)


def test_exp2_call_prices_decrease_in_strike(small_config: None) -> None:
    rows, _ = exp2.run(n_paths=1000)
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault((r["pair"], r["R0"], r["W0"], r["T"]), []).append(r["call_thm29"])
    for key, prices in groups.items():
        assert np.all(np.diff(prices) < 0), key


# ----- exp3 -----


def test_exp3_separation_matches_enumeration(small_config: None) -> None:
    rows = exp3.separation_vs_enumeration()
    assert {r["T"] for r in rows} == {4, 6, 8}
    assert len(rows) == 3 * 5 * len(exp3._claims(4))
    assert max(r["abs_err_EQ"] for r in rows) < TOL
    assert max(r["abs_err_EQ_ST_Phi"] for r in rows) < TOL


def test_exp3_reflection_count_equals_bruteforce() -> None:
    rows = exp3.reflection_vs_bruteforce()
    assert len(rows) == 4 * len(config.EXP3_BARRIERS)
    assert max(r["max_abs_count_diff"] for r in rows) == 0.0
    # survivors of a barrier: all paths when b > T, strictly fewer otherwise
    for r in rows:
        assert r["total_surviving_paths"] <= 2 ** r["T"]
        if r["b"] > r["T"]:
            assert r["total_surviving_paths"] == 2 ** r["T"]
    assert reflection_count(10, 2).sum() == path_count(knockout_phi(2), 10).sum()


def test_exp3_calibration_speed_agrees_with_bruteforce(small_config: None) -> None:
    speed = exp3.calibration_speed()
    assert speed["n_pairs_separation"] == 8 and speed["n_pairs_bruteforce"] == 2
    assert speed["max_abs_diff_vs_bruteforce"] < TOL
    assert speed["seconds_per_pair_separation"] > 0


@pytest.mark.parametrize("name", ["TwoPoint(0.4,0.6)", "Beta(2,2)/Beta(4,2)"])
def test_exp3_implied_tree_recovery_positive_control(name: str) -> None:
    mu_q, mu_a = likelihood_ratio_ordered_pairs()[name]
    out = exp3.implied_tree_recovery(name, mu_q, mu_a, 8)
    assert out["feasible_mu_q"] and out["feasible_mu_alpha"]
    assert out["residual_max_mu_q"] <= config.EXP3_FEASIBILITY_TOL
    assert out["residual_max_mu_alpha"] <= config.EXP3_FEASIBILITY_TOL
    # recovered terminal prices reproduce the original ones; one-step probabilities are not unique for a non-unique
    # measure, so only the (identified) terminal quantities are asserted for the Beta case
    assert out["max_rel_terminal_price_diff"] < 1e-6
    if name.startswith("TwoPoint"):
        assert out["max_abs_q_diff"] < 1e-6
        assert out["max_abs_alpha_diff"] < 1e-6


def test_exp3_negative_controls_are_infeasible() -> None:
    from data.generate_synthetic import hypergeometric_exchangeable_law, non_extendable_exchangeable_law

    n = 8
    for name, p in (
        ("hypergeometric", hypergeometric_exchangeable_law(n, n, 2 * n)),
        ("exactly n/2 ones", non_extendable_exchangeable_law(n)),
    ):
        out = exp3.negative_control(name, p)
        assert out["N"] == n
        assert not out["feasible_mu_q"], name
        assert out["residual_max_mu_q"] > config.EXP3_FEASIBILITY_TOL


def test_experiment_modules_do_not_touch_repo_results(small_config: None) -> None:
    before = snapshot(REPO_RESULTS)
    exp2.run(n_paths=500)
    exp3.separation_vs_enumeration()
    assert snapshot(REPO_RESULTS) == before
    assert os.path.isabs(config.RESULTS_DIR) and "results" in config.RESULTS_DIR
