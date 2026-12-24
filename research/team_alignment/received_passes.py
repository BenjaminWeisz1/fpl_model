"""Does the value of passes received predict npxG beyond npxG, shots and box touches? StatsBomb open data, 2015/16.

Protocol: data/validation/overnight_20261223/4_received_passes/protocol.md.

    python -u -X utf8 -m research.team_alignment.received_passes
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment.fetch_statsbomb_open import LEAGUES, ROOT

OUT = al.ROOT / "4_received_passes"
NX, NY = 16, 12


def cell(x, y):
    return np.clip((x / 120 * NX).astype(int), 0, NX - 1) * NY + np.clip((y / 80 * NY).astype(int), 0, NY - 1)


def line(p):
    """Position group from StatsBomb's position name."""
    if not isinstance(p, str):
        return None
    if p == "Goalkeeper":
        return "GK"
    if "Wing Back" in p or p in ("Right Back", "Left Back"):
        return "FB"
    if "Center Back" in p:
        return "CB"
    if "Forward" in p or "Striker" in p:
        return "FW"
    if "Attacking" in p or "Wing" in p or p in ("Right Midfield", "Left Midfield"):
        return "AW"
    return "CM"


def load(lg):
    """A league's events with match, date and fixture."""
    ms = pd.read_csv(ROOT / f"matches_{lg}.csv").sort_values(["date", "match"])
    parts = []
    for o, m in enumerate(ms.itertuples()):
        e = pd.read_parquet(ROOT / lg / f"{m.match}.parquet")
        e["match"], e["o"], e["home"] = m.match, o, m.home
        parts.append(e)
    return pd.concat(parts, ignore_index=True).assign(league=lg)


def threat_grid(ev):
    """Expected-threat value per cell: P(shoot) x mean xG + P(move) x value of the destination, iterated."""
    sh = ev[ev.type.eq("Shot") & ~ev["sub"].eq("Penalty")]
    mv = ev[ev.type.isin(["Pass", "Carry"]) & ev.ex.notna() & ~ev["sub"].isin(["Corner", "Throw-in", "Goal Kick", "Kick Off"])]
    n = NX * NY
    s, g = np.bincount(cell(sh.x.to_numpy(), sh.y.to_numpy()), minlength=n), np.bincount(cell(sh.x.to_numpy(), sh.y.to_numpy()), weights=sh.xg.to_numpy(), minlength=n)
    a, b, ok = cell(mv.x.to_numpy(), mv.y.to_numpy()), cell(mv.ex.to_numpy(), mv.ey.to_numpy()), mv.ok.to_numpy()
    tot = s + np.bincount(a, minlength=n)
    M = np.zeros((n, n))
    np.add.at(M, (a[ok], b[ok]), 1)
    M /= np.maximum(tot, 1)[:, None]
    v = np.zeros(n)
    for _ in range(12):
        v = g / np.maximum(tot, 1) + M @ v
    return v


def player_matches(ev, grid):
    """One row per player-match with minutes, outcomes and the candidate stats."""
    end = ev.groupby(["match", "team"]).minute.max().groupby("match").max()
    xi = ev[ev.type.eq("Starting XI")][["match", "o", "team", "player", "pos"]].assign(on=0)
    sb = ev[ev.type.eq("Substitution")]
    p = pd.concat([xi, sb[["match", "o", "team", "to", "minute"]].rename(columns={"to": "player", "minute": "on"})]).drop_duplicates(["match", "player"])
    p = p.merge(sb[["match", "player", "minute"]].rename(columns={"minute": "off"}).drop_duplicates(["match", "player"]), on=["match", "player"], how="left")
    p["w"] = (p.off.fillna(p.match.map(end)) - p.on).clip(lower=1) / 90
    sh = ev[ev.type.eq("Shot") & ~ev["sub"].eq("Penalty")]
    ps = ev[ev.type.eq("Pass")]
    xa = ps[ps.assist_shot.notna()].assign(v=lambda d: d.assist_shot.map(sh.set_index("id").xg)).dropna(subset=["v"])
    live = ps[~ps["sub"].isin(["Corner", "Throw-in", "Goal Kick", "Kick Off"]) & ps.ex.notna()]
    ex, ey = live.ex.to_numpy(), live.ey.to_numpy()
    box = (ex >= 102) & (ey >= 18) & (ey <= 62)
    v1, v0 = grid[cell(ex, ey)], grid[cell(live.x.to_numpy(), live.y.to_numpy())]
    live = live.assign(box=box, v=v1, gain=np.maximum(v1 - v0, 0))
    ca = ev[ev.type.eq("Carry") & ev.ex.notna()]
    ca = ca.assign(gain=np.maximum(grid[cell(ca.ex.to_numpy(), ca.ey.to_numpy())] - grid[cell(ca.x.to_numpy(), ca.y.to_numpy())], 0))
    tb = ev[ev.type.isin(["Pass", "Carry", "Shot", "Dribble", "Ball Receipt*"]) & ev.x.ge(102) & ev.y.between(18, 62)]
    s = lambda d, k, c=None: (d.groupby(["match", k]).size() if c is None else d.groupby(["match", k])[c].sum())      # noqa: E731
    ok = live[live.ok]
    cols = {"npxg": s(sh, "player", "xg"), "shots": s(sh, "player"), "xa": s(xa, "player", "v"), "touch": s(tb, "player"), "R1": s(ok, "to", "v"), "R2": s(ok[ok.box], "to"), "R3": s(live[live.box & live.to.notna()], "to"),
            "R4": s(ok, "player", "gain").add(s(ca, "player", "gain"), fill_value=0)}
    ix = pd.MultiIndex.from_arrays([p.match, p.player])
    for k, z in cols.items():
        p[k] = z.reindex(ix).fillna(0).to_numpy()
    p["g"] = p.pos.map(line)
    p["g"] = p.g.fillna(p.player.map(p.dropna(subset=["g"]).groupby("player").g.agg(lambda q: q.mode().iat[0]))).fillna("CM")
    return p[p.g.ne("GK")].sort_values(["o", "team"]).reset_index(drop=True)


def features(p, stats):
    """Shrunk past averages per 90 for every stat, relative to the league so far, and team and opponent levels."""
    out = pd.DataFrame(index=p.index)
    gt = p.groupby(["o", "team"])[["npxg", "xa"]].sum().reset_index()
    opp = p.groupby("o").team.unique().map(lambda a: dict(zip(a, a[::-1], strict=True)))
    gt["opp"] = [opp[o][t] for o, t in zip(gt.o, gt.team, strict=True)]
    n = gt.groupby("team").cumcount()
    for c in ("npxg", "xa"):
        m = gt[c].expanding().mean().shift(2).bfill()
        for side in ("team", "opp"):
            cs = gt.groupby(side)[c].transform(lambda s: s.shift(1).cumsum()).fillna(0)
            k = n if side == "team" else gt.groupby("opp").cumcount()
            gt[f"{side}_{c}"] = (cs / m + 6) / (k + 6)
    j = p[["o", "team"]].merge(gt, on=["o", "team"], how="left")
    w = p.groupby(["player"]).w
    past_w = w.cumsum() - p.w
    for s in stats:
        lg = (p.groupby(["g", "o"])[[s, "w"]].sum().groupby("g").cumsum().groupby("g").shift(1)).reset_index()
        lg["r"] = (lg[s] + 1e-3) / (lg.w + 1e-2)
        r = p[["g", "o"]].merge(lg[["g", "o", "r"]], on=["g", "o"], how="left").r.bfill().to_numpy()
        ps = p.groupby("player")[s].cumsum() - p[s]
        for k in (4, 15):
            out[f"{s}_{k}"] = ((ps + k * r) / (past_w + k)).to_numpy()
        out[f"{s}_g"] = r
    for c in ("npxg", "xa"):
        out["fix_" + c] = (j["team_" + c] * j["opp_" + c]).to_numpy()
    out["apps"] = p.groupby("player").cumcount().to_numpy()
    return out


def main():
    names = [n for n in LEAGUES if n != "bundesliga"]        # the open Bundesliga set holds 34 matches, one club's
    with ProcessPoolExecutor(3) as pool:
        ev = dict(zip(names, pool.map(load, names), strict=True))
    print({k: e.match.nunique() for k, e in ev.items()})
    folds = [[n] for n in names]
    stats = ["npxg", "shots", "xa", "touch", "R1", "R2", "R3", "R4"]
    errs = {}
    for te in folds:
        tr = [n for n in names if n not in te]
        grid = threat_grid(pd.concat([ev[n] for n in tr]))
        data = {}
        for n in names:
            p = player_matches(ev[n], grid)
            data[n] = (p, features(p, stats))
        for tgt in ("npxg", "xa"):
            base = ["npxg", "shots", "xa", "touch"]
            for arm in ("base", "R1", "R2", "R3", "R4"):
                cols = [f"{s}_{k}" for s in base + ([arm] if arm != "base" else []) for k in (4, 15, "g")]
                D = {n: (x[cols].to_numpy() * (x["fix_" + tgt].to_numpy() * p.w.to_numpy())[:, None], p[tgt].to_numpy(), (x.apps >= 5).to_numpy(), p.player.to_numpy()) for n, (p, x) in data.items()}
                X, y = np.vstack([D[n][0][D[n][2]] for n in tr]), np.concatenate([D[n][1][D[n][2]] for n in tr])
                G = X.T @ X
                b = np.linalg.solve(G + 1e-3 * np.diag(np.diag(G)), X.T @ y)
                for n in te:
                    z = D[n]
                    errs.setdefault((tgt, arm), []).append(pd.DataFrame({"e": (z[1] - z[0] @ b)[z[2]] ** 2, "p": z[3][z[2]], "l": n}))
    res = {}
    for tgt in ("npxg", "xa"):
        b = pd.concat(errs[(tgt, "base")])
        for arm in ("R1", "R2", "R3", "R4"):
            a = pd.concat(errs[(tgt, arm)])
            r = {"rows": len(a), "change": [float(v) for v in al.boot(b.e.to_numpy(), a.e.to_numpy(), a.p.to_numpy())],
                 "by_league": {n: round(100 * (a.e[a.l == n].sum() / b.e[b.l == n].sum() - 1), 2) for n in names}}
            res[f"{tgt} {arm}"] = r
            print(tgt, arm, r)
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
