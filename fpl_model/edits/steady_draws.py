"""Random draws for the bonus simulation that move only when their own input does.

simulate_bonus.py draws from one stream, and a Poisson draw uses up a varying count of random numbers, so changing one
player shifts everyone's draws after him and his team-mates' bonus jitters. SteadyDraws gives each call its own fixed
uniforms and turns them into counts through the distribution's inverse, so two simulations of a match differ only by
what was edited. It has the few numpy Generator methods simulate_match calls.
"""
import numpy as np

MAX_COUNT = 100  # above any count here: goals, saves and defensive actions in one match


def _poisson_cdf(mean):
    steps = np.r_[1.0, mean / np.arange(1, MAX_COUNT)]
    return np.exp(-mean) * np.cumsum(np.cumprod(steps))


def _negative_binomial_cdf(r, p):
    k = np.arange(MAX_COUNT - 1)
    return p**r * np.cumsum(np.cumprod(np.r_[1.0, (k + r) / (k + 1) * (1 - p)]))


def _counts(uniforms, parameter, cdf):
    """The count of each uniform under cdf(parameter), row by row: a row holds only a few different values."""
    out = np.zeros(parameter.shape, dtype=np.int64)
    for row, values, u in zip(out, parameter, uniforms, strict=True):
        left = np.ones(len(values), dtype=bool)
        while left.any():
            value = values[left.argmax()]
            same = values == value
            row[same] = np.searchsorted(cdf(value), u[same])
            left &= ~same
    return out


class SteadyDraws:
    def __init__(self, seed):
        self.seed, self.calls = seed, 0

    def _next(self):
        self.calls += 1
        return np.random.default_rng([self.seed, self.calls])

    def random(self, size):
        return self._next().random(size)

    def normal(self, mean, sd, size):
        return mean + sd * self._next().standard_normal(size)

    def poisson(self, mean, size=None):
        mean = np.asarray(mean, dtype=float)
        if size is not None:
            return np.searchsorted(_poisson_cdf(float(mean)), self._next().random(size))
        return _counts(self._next().random(mean.shape), mean, _poisson_cdf)

    def negative_binomial(self, r, p):
        return _counts(self._next().random(r.shape), r, lambda value: _negative_binomial_cdf(value, p))

    def binomial(self, n, p):
        """Each of n events kept with probability p, one uniform per event."""
        most = int(n.max(initial=0))
        if not most:
            return np.zeros(n.shape, dtype=np.int64)
        kept = self._next().random((most, *n.shape)) < p  # the first events keep their uniforms however many there are
        return (kept & (np.arange(most)[:, None, None] < n)).sum(axis=0)
