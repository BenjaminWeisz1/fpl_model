"""Bench and captain cover for the solver: what a squad's bench and vice-captain are worth given who may play 0 minutes.

The solver's fixed bench weights (squad_rules.BENCH_WEIGHTS) credit the first outfield substitute with 21% of his
points every week, whoever starts. The real value depends on the starting XI: a bench player scores for you when a
starter plays 0 minutes (autosub after the deadline, or benching before it when the news is known) and he plays.
With each player's chance of 0 minutes (availability.py), this module simulates FPL's autosub rules for a plan's
XI and bench each week and returns the terms that make the solver's objective linear around that plan (§294):

    bench_weights_by_week[w][o]   chance bench slot o comes on, divided by its player's chance of playing, so
                                  weight x expected points = expected points he adds
    vcap_weight_by_week[w]        the captain's chance of 0 minutes (the vice then scores double)
    lineup_bonus[w][p]            p's chance of 0 minutes x the cover value of an extra blank at p's position: the
                                  extra bench points that come on when a starter there plays 0 minutes
    captain_bonus[w][p]           p's chance of 0 minutes x the vice-captain's expected points

The bench and vice terms score the plan's own bench; the two bonuses score a change of starter or captain. Together
they are the first-order expansion of (chance a starter blanks) x (what covers him), so nothing is counted twice at
the plan they were built from; run_optimizer.py re-solves with them until the XI settles.

Autosub rules (FPL): the bench keeper replaces only the keeper; each outfield starter with 0 minutes, in pitch order
(DEF, MID, FWD), is replaced by the first outfield bench player in bench order who played and keeps the formation
valid (at least 3 DEF, 2 MID, 1 FWD, counted over the eleven). Players are treated as independent.
"""
import numpy as np

SAMPLES = 20000
SEED = 20261215
FORMATION_MIN = {"D": 3, "M": 2, "F": 1}
POSITIONS = ("G", "D", "M", "F")
PITCH_ORDER = {"D": 0, "M": 1, "F": 2}
POS_CODE = {"GKP": "G", "DEF": "D", "MID": "M", "FWD": "F", "G": "G", "D": "D", "M": "M", "F": "F"}


def points_if_playing(points, p0):
    return points / (1 - p0) if p0 < 1 else 0.0


def simulate(keeper, outfield, bench, p0, plays):
    """Which bench slots come on in each sample.

    keeper: starting keeper id; outfield: [(id, pos)] of the ten outfield starters; bench: [keeper id, (id, pos) x 3];
    p0: {id: chance of 0 minutes} (unused here, kept for symmetry); plays: {id: bool array of samples}.
    Returns a (samples, 4) bool array: slot 0 = bench keeper on, 1-3 = outfield slots on.
    """
    n = len(next(iter(plays.values())))
    on = np.zeros((n, 4), dtype=bool)
    bench_keeper, subs = bench[0], bench[1:]
    on[:, 0] = ~plays[keeper] & plays[bench_keeper]
    counts = {pos: np.full(n, sum(1 for _, q in outfield if q == pos)) for pos in FORMATION_MIN}
    for pid, pos in sorted(outfield, key=lambda x: PITCH_ORDER[x[1]]):
        need = ~plays[pid]
        for j, (sid, spos) in enumerate(subs):
            after = {q: counts[q] - (q == pos) + (q == spos) for q in FORMATION_MIN}
            valid = np.logical_and.reduce([after[q] >= FORMATION_MIN[q] for q in FORMATION_MIN])
            take = need & ~on[:, j + 1] & plays[sid] & valid
            on[:, j + 1] |= take
            need &= ~take
            for q in FORMATION_MIN:
                counts[q] = np.where(take, after[q], counts[q])
    return on


def bench_points(on, bench, p0, points):
    """Expected points the bench adds: slot on x the player's points when he plays."""
    ids = [bench[0], *(sid for sid, _ in bench[1:])]
    return sum(on[:, k].mean() * points_if_playing(points[i], p0[i]) for k, i in enumerate(ids))


def week_terms(lineup, bench, captain, vice, p0, points, samples=SAMPLES, seed=SEED):
    """Cover terms for one week of a plan.

    lineup: [(id, pos)] of the eleven (pos in G/D/M/F); bench: [(id, pos)] of the four in bench order (keeper first),
    empty in a Bench Boost week; p0, points: {id: value}. Returns (bench weights {0..3}, vice weight, cover value by
    position, vice points).
    """
    if not bench:
        return {o: 0.0 for o in range(4)}, p0[captain], dict.fromkeys(POSITIONS, 0.0), points[vice]
    rng = np.random.default_rng(seed)
    everyone = [i for i, _ in lineup] + [i for i, _ in bench]
    draws = {i: rng.random(samples) for i in everyone}
    plays = {i: draws[i] >= p0[i] for i in everyone}
    keeper = next(i for i, pos in lineup if pos == "G")
    outfield = [(i, pos) for i, pos in lineup if pos != "G"]
    bench_spec = [bench[0][0], *bench[1:]]
    on = simulate(keeper, outfield, bench_spec, p0, plays)
    weights = {}
    for k, (i, _) in enumerate(bench):
        weights[k] = float(on[:, k].mean() / (1 - p0[i])) if p0[i] < 1 else float(on[:, k].mean())
    # Cover value of an extra blank at each position: bench points with that starter forced out minus forced in.
    per_position = {pos: [] for pos in POSITIONS}
    for i, pos in lineup:
        forced_out, forced_in = dict(plays), dict(plays)
        forced_out[i] = np.zeros(samples, dtype=bool)
        forced_in[i] = np.ones(samples, dtype=bool)
        gain = (bench_points(simulate(keeper, outfield, bench_spec, p0, forced_out), bench_spec, p0, points)
                - bench_points(simulate(keeper, outfield, bench_spec, p0, forced_in), bench_spec, p0, points))
        per_position[pos].append(gain)
    cover = {pos: float(np.mean(v)) if v else 0.0 for pos, v in per_position.items()}
    return weights, float(p0[captain]), cover, float(points[vice])


def plan_terms(picks, p0, points, positions, gws):
    """Cover terms for every week of a solved plan (the solver's picks frame) and every player in the pool.

    p0, points: {(id, gw): value}; positions: {id: G/D/M/F}. Returns the four solver options and a summary.
    """
    terms = {"bench_weights_by_week": {}, "vcap_weight_by_week": {}, "lineup_bonus": {}, "captain_bonus": {}}
    summary = {}
    for w in gws:
        week = picks[picks["week"] == w]
        lineup = [(int(r.id), POS_CODE[r.pos]) for r in week[week["lineup"] == 1].itertuples()]
        bench = [(int(r.id), POS_CODE[r.pos]) for r in week[week["bench"] >= 0].sort_values("bench").itertuples()]
        captain = int(week.loc[week["captain"] == 1, "id"].item())
        vice = int(week.loc[week["vicecaptain"] == 1, "id"].item())
        p0_w = {i: p0[i, w] for i, _ in lineup + bench}
        pts_w = {i: points[i, w] for i, _ in lineup + bench}
        weights, vcap, cover, vice_pts = week_terms(lineup, bench, captain, vice, p0_w, pts_w)
        terms["bench_weights_by_week"][w] = weights
        terms["vcap_weight_by_week"][w] = vcap
        terms["lineup_bonus"][w] = {p: p0[p, w] * cover[positions[p]] for p in positions if p0[p, w] * cover[positions[p]] > 0}
        terms["captain_bonus"][w] = {p: p0[p, w] * vice_pts for p in positions if p0[p, w] * vice_pts > 0}
        summary[w] = {"bench_weights": {o: round(v, 4) for o, v in weights.items()}, "vice_weight": round(vcap, 4),
                      "cover_by_position": {q: round(v, 3) for q, v in cover.items()},
                      "starters_expected_blank": round(sum(p0_w[i] for i, _ in lineup), 3),
                      "lineup": sorted(i for i, _ in lineup), "bench": [i for i, _ in bench], "captain": captain}
    return terms, summary


def to_json(terms):
    """String keys for JSON (cover.json); from_json undoes it."""
    return {name: {str(w): {str(k): v for k, v in inner.items()} if isinstance(inner, dict) else inner
                   for w, inner in by_week.items()} for name, by_week in terms.items()}


def from_json(record):
    return {name: {int(w): {int(k): v for k, v in inner.items()} if isinstance(inner, dict) else inner
                   for w, inner in by_week.items()} for name, by_week in record.items()}
