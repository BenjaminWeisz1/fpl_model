"""Steps 2-6 of the defcon improvement series, by the rules in data/validation/defcon_series_20261227/protocol.md.

Each step's control is the model after the steps already passed; decisions are kept in decisions.json beside the protocol.

Run in order (fits are cached, so a rerun takes seconds):
    python -u -X utf8 -m research.defcon.evaluate_series 2 | 3a | 3b | 4 | 5 | 6
"""
import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from research.defcon import series_frames as sf
from research.defcon import series_models as mo
from research.defcon.defcon_yardstick import compare, log_loss

DECISIONS = sf.OUT / "decisions.json"
RECENT = {"D": ["RecentEWPer90"], "M": ["Recent5AvgPer90", "Recent5AvgRaw"]}
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)
SCREEN_TREES, FULL_TREES = 100, 400
ROLES = {"D": ("CB", "FB"), "M": ("DM", "AM")}
DEFAULT_VMR = 4 / 3


def load(pos, frames=None):
    d = (frames or sf.load())[pos]
    d = d[d["IsForward"].eq(0)] if pos == "M" else d
    d = d.assign(_pos=pos, MP38=d["MatchesPlayed"].clip(upper=38), MP114=d["MatchesPlayed"].clip(upper=114))
    return d.reset_index(drop=True)


def training(pos, frames):
    """Rows the head trains on (the midfield head also learns from forwards)."""
    d = frames[pos]
    return d.assign(_pos=pos, MP38=d["MatchesPlayed"].clip(upper=38), MP114=d["MatchesPlayed"].clip(upper=114)).reset_index(drop=True)


def decisions():
    return json.loads(DECISIONS.read_text(encoding="utf-8")) if DECISIONS.is_file() else {}


def decide(**new):
    DECISIONS.write_text(json.dumps({**decisions(), **new}, indent=1), encoding="utf-8")


class Head:
    """One head's rows and its model with the decisions so far."""

    def __init__(self, pos, frames):
        self.pos, self.all, self.base_cols = pos, training(pos, frames), list(frames["cols"][pos])
        made = decisions().get(pos, {})
        self.cols = made.get("cols", self.base_cols)
        self.w, self.beta = made.get("w", 1.0), made.get("beta")

    def rows(self, seasons):
        d = self.all[self.all["Season"].isin(seasons)]
        keep = d["IsForward"].eq(0) if self.pos == "M" else pd.Series(True, index=d.index)
        return d, keep.to_numpy()

    def means(self, seasons, cols=None, trees=FULL_TREES, w=None, beta="keep", slot="last"):
        """(rows, 90-minute mean on the scale of the real count) for the head's own players."""
        cols, w = cols or self.cols, self.w if w is None else w
        beta = self.beta if beta == "keep" else beta
        parts, mus = [], []
        for season in seasons:
            d, keep = self.rows([season])
            f = mo.forecast(self.all, self.pos, cols, season, trees)
            effect = np.clip(np.divide(f[slot], f["neutral"], out=np.ones(len(d)), where=f["neutral"] > 0), 0.5, 2)
            model = f[slot] * mo.points_factor(d)
            mus.append((w * model + (1 - w) * d["plain"].to_numpy() * effect)[keep])
            parts.append(d[keep])
        rows = pd.concat(parts, ignore_index=True)
        mu = np.concatenate(mus)
        if beta:
            mu = mu * fixture_multiplier(rows, beta)
        return rows, mu


def fixture_multiplier(rows, beta):
    home, opp = rows["Last_Role"].map(beta["home"]).to_numpy(), rows["Last_Role"].map(beta["opponent"]).to_numpy()
    return np.exp(home * (rows["IsHome"].to_numpy() - 0.5) + opp * np.log(rows["OppFactor"].to_numpy()))


def chance(mu, rows, vmr=DEFAULT_VMR):
    """Hit chance at the minutes played for a count with the given variance / mean."""
    m = np.maximum(np.asarray(mu, dtype=float) * rows["Minutes"].to_numpy() / 90, 1e-9)
    k = np.where(rows["_pos"].eq("D"), 9, 11)
    vmr = np.asarray(vmr, dtype=float)
    return stats.nbinom.sf(k, m / (vmr - 1), 1 / vmr)


def losses(rows, mu):
    return log_loss(rows["Hit"], chance(mu, rows))


def matched(rows, mu):
    """Losses after each season's best constant: development compares ranking, not level (protocol, amendment 3)."""
    out = np.empty(len(rows))
    for season in rows["Season"].unique():
        i = rows["Season"].eq(season).to_numpy()
        c = optimize.minimize_scalar(lambda c, i=i: losses(rows[i], mu[i] * c).mean(), bounds=(0.6, 1.6), method="bounded").x
        out[i] = losses(rows[i], mu[i] * c)
    return out


def show(name, rows, new, old):
    """Print and return the log-loss change of new against old, all rows, by season, role and for arrivals."""
    out = {}
    groups = [("all", np.ones(len(rows), bool))]
    groups += [(str(s), rows["Season"].eq(s).to_numpy()) for s in sorted(rows["Season"].unique())]
    groups += [(r, rows["Last_Role"].eq(r).to_numpy()) for r in sorted(rows["Last_Role"].unique())]
    groups += [("arrivals", rows["Arrival"].to_numpy())]
    for g, m in groups:
        out[g] = compare(rows[m], new[m], old[m])
    print(f"  {name:<26} control {old.mean():.5f} | " + " | ".join(f"{g} {a:+.5f} [{b:+.5f}, {c:+.5f}]" for g, (a, b, c) in out.items()), flush=True)
    return out


def passes(dev, conf):
    return bool(dev["all"][2] < 0 and conf["all"][0] < 0 and not conf["arrivals"][1] > 0)


def record(step, pos, result):
    path = sf.OUT / f"step{step}_{pos}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")


def step2(head):
    own = head.all[head.all["Season"].ge(2022) & head.all["Slot"].notna()]
    played = own[own["Minutes"].ge(60)]
    for name in ("Last_Slot", "Usual_Slot"):
        known = played[played[name].notna() & played["Season"].ge(2025)]
        print(f"  {name}: names the slot played {known[name].eq(known['Slot']).mean():.3f}, "
              f"its role {pd.Series([sf.role_of(v, head.pos) for v in known[name]], index=known.index).eq(known['Role']).mean():.3f} ({len(known)} rows of 2025-27)")
    for label, seasons, trees in (("dev", mo.DEVELOPMENT, SCREEN_TREES), ("confirm", mo.CONFIRMATION, FULL_TREES)):
        rows, last = head.means(seasons, trees=trees, slot="last")
        for slot in ("usual", "played"):
            show(f"{label}: {slot} v last slot", rows, losses(rows, head.means(seasons, trees=trees, slot=slot)[1]), losses(rows, last))


def choose(head, step, options):
    """Compare column sets on development, then confirm the best one at full size."""
    trees = SCREEN_TREES if head.pos == "M" else FULL_TREES
    rows, control = head.means(mo.DEVELOPMENT, trees=trees)
    old = matched(rows, control)
    dev = {name: show(f"dev: {name}", rows, matched(rows, head.means(mo.DEVELOPMENT, cols=cols, trees=trees)[1]), old) for name, cols in options.items()}
    best = min(dev, key=lambda n: dev[n]["all"][0])
    rows, control = head.means(mo.CONFIRMATION)
    conf = show(f"confirm: {best}", rows, losses(rows, head.means(mo.CONFIRMATION, cols=options[best])[1]), losses(rows, control))
    ok = passes(dev[best], conf)
    print(f"  -> {best}: {'PASS' if ok else 'fail'}", flush=True)
    record(step, head.pos, {"dev": dev, "best": best, "confirm": conf, "pass": ok})
    if ok:
        head.cols = options[best]
    return ok


def step3a(head):
    without = [c for c in head.base_cols if c not in RECENT[head.pos]]
    options = {f"half-life {h}": [*without, f"EW{h}"] for h in ((8, 16) if head.pos == "D" else (4, 8, 16))}
    choose(head, "3a", {**options, "no recent feature": without})
    return {"cols": head.cols}


def step3b(head):
    trees = SCREEN_TREES if head.pos == "M" else FULL_TREES
    rows = head.means(mo.DEVELOPMENT, trees=trees)[0]
    by_w = {w: matched(rows, head.means(mo.DEVELOPMENT, trees=trees, w=w)[1]) for w in WEIGHTS}
    print("  blend, dev log loss by model weight:", {float(w): round(float(v.mean()), 5) for w, v in by_w.items()})
    w = float(min(by_w, key=lambda k: by_w[k].mean()))
    dev = show(f"dev: blend w={w}", rows, by_w[w], by_w[1.0])
    rows = head.means(mo.CONFIRMATION)[0]
    old = losses(rows, head.means(mo.CONFIRMATION, w=1.0)[1])
    conf = show(f"confirm: blend w={w}", rows, losses(rows, head.means(mo.CONFIRMATION, w=w)[1]), old)
    show("(not a rule) plain alone", rows, losses(rows, head.means(mo.CONFIRMATION, w=0.0)[1]), old)
    ok = w < 1 and passes(dev, conf)
    print(f"  -> blend: {'PASS' if ok else 'fail'}")
    record("3b", head.pos, {"w": w, "dev": dev, "confirm": conf, "pass": ok})
    return {"cols": head.cols, "w": w if ok else 1.0}


def step4(head):
    swap = {"cap 38": "MP38", "cap 114": "MP114"}
    options = {n: [c if c != "MatchesPlayed" else v for c in head.cols] for n, v in swap.items()}
    choose(head, "4a", {**options, "dropped": [c for c in head.cols if c != "MatchesPlayed"]})
    return {"cols": head.cols, "w": head.w}


def arrivals(frames):
    """Step 4b: how many matches an old-league rate is worth, and its level, from this season's arrivals."""
    parts = []
    for pos in "DM":
        d = frames[pos]
        d = d[d["Season"].eq(2026) & d["Minutes"].ge(60) & (d["IsForward"].eq(0) if pos == "M" else True)]
        prior = {p: v[-1][1]["per90"] for p, v in frames["priors"].items() if v[-1][0] == 2026}
        d = d[d["Player"].isin(prior)]
        # The model's scale: Per90Stat, as the prior is blended with it.
        g = d.groupby("Player")["Per90Stat"].agg(["mean", "var", "size"]).query("size >= 3")
        parts.append(g.assign(prior=g.index.map(prior), pos=pos))
    a = pd.concat(parts)
    rng = np.random.default_rng(1)

    def estimate(t):
        level = (t["mean"] * t["size"]).sum() / (t["prior"] * t["size"]).sum()
        within = (t["var"] * (t["size"] - 1)).sum() / (t["size"] - 1).sum()
        between = ((t["mean"] - t["prior"]) ** 2 - within / t["size"]).mean()
        return level, within / between if between > 0 else np.inf

    result = {}
    for name, t in (("both", a), ("D", a[a["pos"].eq("D")]), ("M", a[a["pos"].eq("M")])):
        draws = np.array([estimate(t.iloc[rng.integers(0, len(t), len(t))]) for _ in range(2000)])
        level, k = estimate(t)
        result[name] = {"players": len(t), "level": level, "level_ci": np.percentile(draws[:, 0], [2.5, 97.5]).tolist(),
                        "worth_matches": k, "worth_ci": np.percentile(draws[:, 1], [2.5, 97.5], method="nearest").tolist()}
        print(f"  arrivals {name}: {result[name]}")
    record("4b", "arrivals", result)


def deviance(count, mean):
    mean = np.maximum(mean, 1e-9)
    return 2 * (stats.poisson.logpmf(count, np.maximum(count, 1e-9)) - stats.poisson.logpmf(count, mean))


def step5(head):
    trees = SCREEN_TREES if head.pos == "M" else FULL_TREES
    rows, mu = head.means(mo.DEVELOPMENT, trees=trees, beta=None)
    use = (mu > 0) & rows["Minutes"].ge(15).to_numpy()
    x = {}
    for r in ROLES[head.pos]:
        i = rows["Last_Role"].eq(r).astype(float)
        x[f"level {r}"], x[f"home {r}"], x[f"opponent {r}"] = i, i * (rows["IsHome"] - 0.5), i * np.log(rows["OppFactor"])
    x = pd.DataFrame(x)
    fit = sm.GLM(rows["Count"][use], x[use], family=sm.families.Poisson(), offset=np.log(mu[use] * rows["Minutes"][use] / 90)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(rows["Player"][use])[0]})
    print(fit.summary2().tables[1].iloc[:, [0, 1, 4, 5]].round(3).to_string())
    beta = {k: {r: float(fit.params[f"{k} {r}"]) for r in ROLES[head.pos]} for k in ("home", "opponent")}
    out = {"beta": beta}
    for label, seasons, t in (("dev", mo.DEVELOPMENT, trees), ("confirm", mo.CONFIRMATION, FULL_TREES)):
        rows, old = head.means(seasons, trees=t, beta=None)
        new = old * fixture_multiplier(rows, beta)
        score = matched if label == "dev" else losses
        out[label] = show(f"{label}: fixtures", rows, score(rows, new), score(rows, old))
        n = rows["Minutes"] / 90
        out[f"{label}_deviance"] = compare(rows, deviance(rows["Count"], new * n), deviance(rows["Count"], old * n))
        print(f"  {label}: count deviance change %+.4f [%+.4f, %+.4f]" % out[f"{label}_deviance"])
    ok = passes(out["dev"], out["confirm"])
    print(f"  -> fixtures: {'PASS' if ok else 'fail'}")
    record("5", head.pos, {**out, "pass": ok})
    return {"cols": head.cols, "w": head.w, "beta": beta if ok else None}


def fit_shape(rows, mu, roles, levels=None):
    """Maximum-likelihood level per role and, when levels are given, variance / mean per role."""
    out = {}
    for r in roles:
        i = rows["Last_Role"].eq(r).to_numpy()
        d, m = rows[i], mu[i]
        if levels is None:
            out[r] = float(optimize.minimize_scalar(lambda c, d=d, m=m: log_loss(d["Hit"], chance(m * c, d)).mean(), bounds=(0.5, 1.7), method="bounded").x)
        else:
            both = optimize.minimize(lambda t, d=d, m=m: log_loss(d["Hit"], chance(m * t[0], d, 1 + np.exp(t[1]))).mean(),
                                     [levels[r], np.log(1 / 3)], method="Nelder-Mead")
            out[r] = [float(both.x[0]), float(1 + np.exp(both.x[1]))]
    return out


def step6(head):
    roles, out = ROLES[head.pos], {}
    data = {s: head.means([s]) for s in mo.CONFIRMATION}

    def level_loss(season, levels):
        rows, mu = data[season]
        return rows, log_loss(rows["Hit"], chance(mu * rows["Last_Role"].map(levels).to_numpy(), rows))

    levels = {s: fit_shape(*data[s], roles) for s in mo.CONFIRMATION}
    print("  level by role, fitted on each season:", levels, "(on top of 1.083 for the defender model)")
    for fit_on, score_on in ((2025, 2026), (2026, 2025)):
        rows, new = level_loss(score_on, levels[fit_on])
        out[f"level {fit_on}->{score_on}"] = show(f"level {fit_on}->{score_on}", rows, new, losses(*data[score_on]))
    first, back = out["level 2025->2026"]["all"], out["level 2026->2025"]["all"]
    ok = bool(first[0] < 0 and (first[2] < 0 or back[0] < 0))
    shape = fit_shape(*data[2025], roles, levels[2025])
    print("  level and variance / mean by role, 2025/26:", shape)
    rows, mu = data[2026]
    by = rows["Last_Role"]
    new = log_loss(rows["Hit"], chance(mu * by.map({r: v[0] for r, v in shape.items()}).to_numpy(), rows, by.map({r: v[1] for r, v in shape.items()}).to_numpy()))
    out["shape"] = show("shape on top of level", rows, new, level_loss(2026, levels[2025])[1] if ok else losses(rows, mu))
    ok_shape = bool(out["shape"]["all"][2] < 0)
    print(f"  -> level: {'PASS' if ok else 'fail'}; shape: {'PASS' if ok_shape else 'fail'}")
    record("6", head.pos, {**out, "levels": levels, "shape_fit": shape, "pass_level": ok, "pass_shape": ok_shape})
    return {"cols": head.cols, "w": head.w, "beta": head.beta, "level": levels[2025] if ok else None, "shape": shape if ok_shape else None}


def main():
    step = sys.argv[1]
    frames = sf.load()
    if step == "4":
        arrivals(frames)
    for pos in "DM":
        print(f"\nstep {step}, head {pos}", flush=True)
        head = Head(pos, frames)
        result = {"2": step2, "3a": step3a, "3b": step3b, "4": step4, "5": step5, "6": step6}[step](head)
        if result:
            decide(**{pos: result})


if __name__ == "__main__":
    main()
