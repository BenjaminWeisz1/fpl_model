"""Tests of the post-break penalty ratio's pooling toward the pre-break ratio (§313)."""
import math

import pytest

from fpl_model.league_rates import pooled_penalty_ratio


def test_weight_follows_attempts_and_prior_width():
    # 207 attempts, prior sd 0.15: weight 207 / (207 + 1 / 0.0225) = 0.8232.
    post, pre = 207 / 2500, 0.10124
    weight = 207 / (207 + 1 / 0.15 ** 2)
    expected = math.exp(weight * math.log(post) + (1 - weight) * math.log(pre))
    assert pooled_penalty_ratio(207, 2500, 0.10124 * 3000, 3000) == pytest.approx(expected)
    assert weight == pytest.approx(0.8232, abs=1e-4)


def test_limits():
    # A tight prior returns the pre-break ratio, a wide one the post-break ratio.
    assert pooled_penalty_ratio(200, 2000, 300, 3000, prior_sd=1e-6) == pytest.approx(0.1, rel=1e-6)
    assert pooled_penalty_ratio(200, 2500, 300, 3000, prior_sd=1e6) == pytest.approx(0.08, rel=1e-6)
