"""A seventh optimizer for the robustness check of 2026-12-16: ``lw-min-c``.

Minimum variance without short sales on the Ledoit-Wolf (2004) shrunk covariance. It
combines the two changes that each helped minimum variance in the paper's sample: the
long-only constraint of ``min-c`` and the shrunk covariance of ``lw-min``. It is not in
``backtest.RULES``, so the published tables do not change; ``scripts/robustness.py``
runs it and counts it beside the six published optimizers.
"""

from __future__ import annotations

from occam import backtest as bt
from occam import estimators as est
from occam import optimizers as opt

Array = bt.Array

NAME = "lw-min-c"
DESCRIPTION = "minimum variance, no short sales, on the Ledoit-Wolf covariance"


def lw_min_long_only(window: Array, market: int) -> Array:
    """Long-only minimum-variance weights on the Ledoit-Wolf covariance of ``window``."""
    return opt.min_variance_long_only(est.ledoit_wolf(window).covariance)


RULE_TABLE: dict[str, bt.Rule] = {**bt.RULES, NAME: lw_min_long_only}
