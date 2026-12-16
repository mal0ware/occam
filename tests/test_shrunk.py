"""The seventh optimizer, ``lw-min-c``, used only by the robustness script."""

from __future__ import annotations

import numpy as np
import pytest

from occam import backtest as bt
from occam import data, estimators, optimizers, pipeline, shrunk


def _window(seed: int, n: int = 6) -> bt.Array:
    rng = np.random.default_rng(seed)
    return rng.normal(0.004, 0.03, (120, 1)) + rng.normal(0.002, 0.02, (120, n))


def test_weights_are_long_only_and_sum_to_one() -> None:
    for seed in range(20):
        w = shrunk.lw_min_long_only(_window(seed), 0)
        assert w.min() >= 0.0
        assert w.sum() == pytest.approx(1.0)


def test_equals_long_only_minimum_variance_on_the_shrunk_covariance() -> None:
    window = _window(3)
    sigma = estimators.ledoit_wolf(window).covariance
    expected = optimizers.min_variance_long_only(sigma)
    assert np.allclose(shrunk.lw_min_long_only(window, 0), expected)


def test_equals_lw_min_when_lw_min_holds_no_short_position() -> None:
    # Two assets, variances 1 and 4, uncorrelated: unconstrained weights 0.8 and 0.2.
    rng = np.random.default_rng(0)
    z = rng.standard_normal((5000, 2))
    window = z * np.array([1.0, 2.0])
    unconstrained = bt.RULES["lw-min"](window, 0)
    assert unconstrained.min() > 0
    assert np.allclose(shrunk.lw_min_long_only(window, 0), unconstrained, atol=1e-10)


def test_rule_table_adds_one_rule_and_leaves_the_published_ones_alone() -> None:
    assert set(shrunk.RULE_TABLE) == {*bt.RULES, shrunk.NAME}
    assert all(shrunk.RULE_TABLE[k] is v for k, v in bt.RULES.items())
    assert shrunk.NAME not in bt.RULES


def test_evaluate_runs_the_extra_rule_and_keeps_the_others_unchanged() -> None:
    rng = np.random.default_rng(20261123)
    months = np.array([196301 + 100 * (i // 12) + i % 12 for i in range(120)], dtype=np.int64)
    r = rng.normal(0.004, 0.03, (120, 1)) + rng.normal(0.002, 0.02, (120, 5))
    d = data.Dataset("a", "A", months, tuple(f"x{i}" for i in range(5)), r, 4)
    sample = pipeline.Sample("s", "S", 196301, 999912, 36)
    plain = pipeline.evaluate(d, sample, ("ew", "lw-min"), 99)
    extra = pipeline.evaluate(d, sample, ("ew", "lw-min", shrunk.NAME), 99, shrunk.RULE_TABLE)
    assert [c.rule for c in extra] == ["mv-is", "ew", "lw-min", shrunk.NAME]
    # Cells hold NaN, which never equals itself, so compare the rows of the tested rules.
    assert extra[1:3] == plain[1:]
