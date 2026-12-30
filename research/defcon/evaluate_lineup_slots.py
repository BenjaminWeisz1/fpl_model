"""A player's slot forecast from the team's expected line-up, against the slot of his last match (production).

Protocol, written before scoring: data/validation/defcon_lineup_20261227/protocol.md. The first rule takes the likeliest
ten as the line-up; the second draws line-ups from the start chances and keeps the last slot unless most of them agree.

Run (after evaluate_series and evaluate_minutes_mix, about 2 minutes each):
    python -u -X utf8 -m research.defcon.evaluate_lineup_slots [first | second]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from fpl_model import paths
from fpl_model.defcon.features import get_pos_dummies
from fpl_model.match_order import chrono_order
from research.defcon import defcon_yardstick as ys
from research.defcon import evaluate_series as ev
from research.defcon import series_frames as sf

OUT = paths.VALIDATION / "defcon_lineup_20261227"
MATCH = ["Season", "Team", "Opponent", "Venue"]
OPTIONS = [(h, n) for h in (3, 6, 12) for n in (1, 5)]   # half-life in starts, formations to choose from
FLOOR = 1e-3
GROUP = {"CB": "D", "FB": "D", "WB": "D", "LB": "D", "RB": "D", "FW": "F"}


def starts_table():
    """Every outfield start since 2017 with its slot, in the order played."""
    p = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    ids = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False, usecols=[*sf.KEYS, "MatchID"])
    p = p.merge(ids.drop_duplicates(sf.KEYS), on=sf.KEYS, how="inner", validate="one_to_one")
    p["Order"] = chrono_order(p, paths.CURRENT)
    p = p[p["Is_Starter"].eq(True) & p["Position_Resolved"].ne("GK")]
    p["Match"] = p.groupby(MATCH)["Order"].transform("min")
    return p[[*sf.KEYS, "Match", "Position_Resolved"]].rename(columns={"Position_Resolved": "Slot"}).sort_values("Match")


class Lineups:
    """Slot forecasts that use only matches before the one asked about."""

    def __init__(self, starts):
        self.slots = sorted(starts["Slot"].unique())
        index = {s: i for i, s in enumerate(self.slots)}
        self.code = starts["Slot"].map(index).to_numpy()
        self.of_player = {p: (g["Match"].to_numpy(), self.code[starts.index.get_indexer(g.index)]) for p, g in starts.groupby("Player")}
        self.of_team = {t: [(m, self.code[starts.index.get_indexer(g.index)]) for m, g in x.groupby("Match")] for t, x in starts.groupby("Team")}
        group = starts["Slot"].map(GROUP).fillna("M")
        counts = pd.crosstab(group, starts["Slot"]).reindex(columns=self.slots, fill_value=0)
        self.prior = {g: (r / r.sum()).to_numpy() for g, r in counts.iterrows()}
        # A group's players also fill other groups' slots now and then.
        self.prior = {g: .9 * v + .1 * counts.sum().to_numpy() / counts.to_numpy().sum() for g, v in self.prior.items()}

    def chances(self, player, group, before, half_life):
        weight = self.prior[group].copy()
        when, code = self.of_player.get(player, (np.empty(0), np.empty(0, int)))
        code = code[when < before][-40:]
        if len(code):
            np.add.at(weight, code, 0.5 ** (np.arange(len(code))[::-1] / half_life))
        return np.log(weight / weight.sum() + FLOOR)

    def assign(self, team, logs, before, formations):
        """Slot code of each of the ten players in the formation that fits them best; None without a recent match."""
        best, chosen = -np.inf, None
        for _, codes in [f for f in self.of_team.get(team, []) if f[0] < before][-formations:]:
            if len(codes) != len(logs):
                continue
            rows, cols = linear_sum_assignment(logs[:, codes], maximize=True)
            total = logs[rows, codes[cols]].sum()
            if total >= best:
                best, chosen = total, codes[cols]
        return chosen


def forecast(lineups, squads, option):
    """Slot of each row of squads (MATCH, Match, Player, Group, Likely), given that he starts."""
    half_life, formations = option
    out = pd.Series(None, index=squads.index, dtype=object)
    for (*_, team, _, _, before), g in squads.groupby([*MATCH, "Match"], sort=False):
        g = g.sort_values("Likely", ascending=False, kind="stable")
        logs = np.array([lineups.chances(p, k, before, half_life) for p, k in zip(g["Player"], g["Group"], strict=True)])
        done = {}
        for i in range(len(g)):
            ten = tuple(range(10)) if i < 10 else (*range(9), i)
            if len(g) < 10:
                break
            if ten not in done:
                done[ten] = lineups.assign(team, logs[list(ten)], before, formations)
            if done[ten] is not None:
                out[g.index[i]] = lineups.slots[done[ten][ten.index(i)]]
    return out


def real_squads(starts, frames, seasons):
    group = pd.concat([frames[p][["Player", "Season"]].assign(Group=p) for p in "MFD"]).drop_duplicates(["Player", "Season"], keep="last")
    s = starts[starts["Season"].isin(seasons)].merge(group, on=["Player", "Season"], how="left")
    return s.assign(Group=s["Group"].fillna("M"), Likely=1.0).reset_index(drop=True)


def forecast_squads(starts):
    """Our pre-deadline forecasts of GW10-17 with each player's likelihood of starting."""
    f = pd.read_csv(ys.OUT / "minutes_frozen_rows.csv.gz", encoding="utf-8-sig").assign(Season=ys.SEASON)
    captured = f.groupby(["GW", "Team", "Opponent", "Venue"])["P_Full"].transform("sum").gt(0)
    f["Likely"] = np.where(captured, (f["P_Full"] + f["P_SubOff"]).fillna(0), f["xMins"])
    match = starts.drop_duplicates(MATCH)[[*MATCH, "Match"]]
    return f.rename(columns={"Pos": "Group"}).merge(match, on=MATCH, how="inner", validate="many_to_one").reset_index(drop=True)


def share(rows, new, old):
    """Difference in the share named right, with a player bootstrap."""
    return ys.compare(rows, new.astype(float).to_numpy(), old.astype(float).to_numpy())


def naming(name, rows):
    """How often each rule names a starter's slot and role, and who is right where they differ."""
    out = {}
    for pos in ("D", "M"):
        d = rows[rows["_pos"].eq(pos)].reset_index(drop=True)
        d["Line_Role"], d["Role_"] = ([sf.role_of(v, pos) for v in d[c]] for c in ("Line", "Slot"))
        r = {"starts": len(d)}
        for level, new, old, truth in (("slot", "Line", "Last_Slot", "Slot"), ("role", "Line_Role", "Last_Role", "Role_")):
            a, b, differ = d[new].eq(d[truth]), d[old].eq(d[truth]), d[new].ne(d[old])
            r[level] = {"lineup": a.mean(), "last": b.mean(), "change": share(d, a, b), "differ": int(differ.sum()),
                        "lineup_right": int((a & differ).sum()), "last_right": int((b & differ).sum())}
        out[pos] = r
        print(f"{name} {pos}: {r['starts']} starts | " + " | ".join(
            f"{k} last {v['last']:.3f} line-up {v['lineup']:.3f} change {v['change'][0]:+.3f} [{v['change'][1]:+.3f}, {v['change'][2]:+.3f}], "
            f"differ {v['differ']}: line-up right {v['lineup_right']}, last {v['last_right']}" for k, v in r.items() if k != "starts"), flush=True)
    return out


def rescore(name, frames, line, season):
    """Log loss of real hits with the line-up slot served in place of the last one, for the rows that have one."""
    out = {}
    for pos in "DM":
        d = frames[pos].merge(line[[*sf.KEYS, "Line"]], on=sf.KEYS, how="left", validate="one_to_one")
        has = d["Line"].notna()
        moved = d.assign(Last_Slot=d["Line"].where(has, d["Last_Slot"]))
        moved["Last_Role"] = [sf.role_of(v, pos) for v in moved["Last_Slot"]]
        dummies = pd.DataFrame([get_pos_dummies(v if isinstance(v, str) else np.nan, sf.DETAIL[pos]) for v in moved.loc[has, "Last_Slot"]],
                               index=moved.index[has])
        moved.loc[has, [f"Last_{c}" for c in dummies]] = dummies.to_numpy()
        moved["plain"] = sf.plain_average(moved, pos)
        old, new = ev.Head(pos, frames), ev.Head(pos, {**frames, pos: moved})
        for label, w in (("model alone", 1.0), ("blend", None)):
            rows, a = old.means([season], w=w)
            _, b = new.means([season], w=w)
            keep = rows.merge(line[[*sf.KEYS, "Line"]], on=sf.KEYS, how="left")["Line"].notna().to_numpy()
            la, lb = ev.losses(rows, a)[keep], ev.losses(rows, b)[keep]
            changed = ys.compare(rows[keep], lb, la)
            out[f"{pos} {label}"] = {"rows": int(keep.sum()), "control": la.mean(), "change": changed}
            print(f"{name} {pos} {label}: {keep.sum()} rows, log loss {la.mean():.4f}, change %+.5f [%+.5f, %+.5f]" % changed, flush=True)
    return out


HALF_LIFE, FORMATIONS, DRAWS, FEWEST = 3, 5, 40, 5
SHARES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def vote(job):
    """(row, most common slot, its share, line-ups he is in) for squads' rows, over line-ups drawn from Likely."""
    starts, squads = job
    lineups, out = Lineups(starts), []
    for (*_, team, _, _, before), g in squads.groupby([*MATCH, "Match"], sort=False):
        if len(g) < 10:
            continue
        logs = np.array([lineups.chances(p, k, before, HALF_LIFE) for p, k in zip(g["Player"], g["Group"], strict=True)])
        chance = np.clip(g["Likely"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
        rng = np.random.default_rng(int(before))
        votes = np.zeros((len(g), len(lineups.slots)))
        for _ in range(DRAWS):
            ten = np.argsort(-(np.log(chance / (1 - chance)) + rng.logistic(size=len(g))))[:10]
            codes = lineups.assign(team, logs[ten], before, FORMATIONS)
            if codes is not None:
                votes[ten, codes] += 1
        total = votes.sum(axis=1)
        for i, row in enumerate(g.index):
            if total[i]:
                out.append((row, lineups.slots[votes[i].argmax()], votes[i].max() / total[i], total[i]))
    return out


def voted(starts, squads, pool):
    """squads with Vote, Share and In; teams are split over the pool."""
    parts = [(starts[starts["Season"].le(season)].reset_index(drop=True), g) for (season, _), g in
             squads.groupby(["Season", squads["Team"].map(hash) % 3])]
    votes = pd.DataFrame([r for part in pool.map(vote, parts) for r in part], columns=["row", "Vote", "Share", "In"]).set_index("row")
    return squads.join(votes)


def usual_starters(starts, frames, seasons):
    """Each team's players before each match with a stand-in start chance: how many of its last five matches he started."""
    group = pd.concat([frames[p][["Player", "Season"]].assign(Group=p) for p in "MFD"]).drop_duplicates(["Player", "Season"], keep="last")
    group = group.set_index(["Player", "Season"])["Group"]
    out = []
    for (season, team), g in starts[starts["Season"].isin(seasons)].groupby(["Season", "Team"]):
        matches = g.drop_duplicates("Match")[[*MATCH, "Match"]]
        table = pd.crosstab(g["Match"], g["Player"]).reindex(matches["Match"])
        recent = table.shift().rolling(5, min_periods=1).sum()
        for m in matches.iloc[1:].itertuples(index=False):
            likely = (recent.loc[m.Match] + .25) / 5.5
            squad = pd.DataFrame({"Player": likely.index, "Likely": likely.to_numpy()})
            out.append(squad[squad["Likely"].gt(.05)].assign(Season=season, Team=team, Opponent=m.Opponent, Venue=m.Venue, Match=m.Match))
            # Anyone starting for the first time in five keeps his last slot, as he is seldom in a drawn line-up.
    out = pd.concat(out, ignore_index=True)
    return out.assign(Group=[group.get(k, "M") for k in zip(out["Player"], out["Season"], strict=True)])


def second():
    frames, starts = sf.load(), starts_table().reset_index(drop=True)
    rows = pd.concat([d.assign(_pos=p) for p, d in ((p, frames[p][frames[p]["IsForward"].eq(0)] if p == "M" else frames[p]) for p in "DM")])
    rows = rows[rows["Last_Slot"].notna()][[*sf.KEYS, "_pos", "Minutes", "Last_Slot", "Last_Role", "Arrival"]]
    now = forecast_squads(starts)
    captured = now.groupby(["GW", "Team", "Opponent", "Venue"])["P_Full"].transform("sum").gt(0)
    now["Likely"] = np.where(captured, (now["P_Full"] + now["P_SubOff"]).fillna(0), now["P60"])
    with ProcessPoolExecutor(5) as pool:
        past = voted(starts, usual_starters(starts, frames, (2022, 2023, 2024, 2025)), pool)
        now = voted(starts, now, pool)
    past, now = (rows.merge(v[[*sf.KEYS, "Vote", "Share", "In"]], on=sf.KEYS) for v in (past, now))
    truth = starts[[*sf.KEYS, "Slot"]]

    def line(d, share):
        use = d["Share"].ge(d["_pos"].map(share)) & d["In"].ge(FEWEST)
        return d.assign(Line=d["Vote"].where(use, d["Last_Slot"]))

    dev = past[past["Season"].lt(2025)].merge(truth, on=sf.KEYS)
    best = {}
    for pos in "DM":
        d = dev[dev["_pos"].eq(pos)]
        right = {t: line(d, {pos: t})["Line"].eq(d["Slot"].to_numpy()).to_numpy().mean() for t in SHARES}
        print(f"development {pos}: last slot {d['Last_Slot'].eq(d['Slot']).mean():.4f}, by share", {t: round(v, 4) for t, v in right.items()}, flush=True)
        best[pos] = max(right, key=right.get)
    result = {"share": best}
    for name, season, d in (("2025/26, stand-in chances", 2025, line(past[past["Season"].eq(2025)], best)), ("GW10-17, forecast chances", 2026, line(now, best))):
        result[name] = {"naming": naming(name, d.merge(truth, on=sf.KEYS))}
        d = d.drop_duplicates(sf.KEYS)
        d.to_csv(OUT / f"second_{season}.csv", index=False, encoding="utf-8")
        result[name]["hits"] = rescore(name, frames, d, season)
    (OUT / "results_second.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")


def first():
    frames, starts = sf.load(), starts_table()
    starts = starts.reset_index(drop=True)
    lineups = Lineups(starts)
    rows = pd.concat([d.assign(_pos=p) for p, d in ((p, frames[p][frames[p]["IsForward"].eq(0)] if p == "M" else frames[p]) for p in "DM")])
    rows = rows[[*sf.KEYS, "_pos", "Minutes", "Last_Slot", "Last_Role", "Arrival"]]
    truth = starts[[*sf.KEYS, "Slot"]]

    dev = real_squads(starts, frames, (2022, 2023, 2024))
    accuracy = {}
    for option in OPTIONS:
        accuracy[option] = forecast(lineups, dev, option).eq(dev["Slot"]).mean()
        print("development, half-life %d, formations %d:" % option, f"{accuracy[option]:.4f}", flush=True)
    option = max(accuracy, key=accuracy.get)
    result = {"option": option}
    for name, season, squads in (("2025/26, real XI", 2025, real_squads(starts, frames, (2025,))), ("GW10-17, forecast XI", 2026, forecast_squads(starts))):
        squads["Line"] = forecast(lineups, squads, option)
        line = squads.dropna(subset=["Line"])[[*sf.KEYS, "Line"]].drop_duplicates(sf.KEYS)
        named = rows[rows["Last_Slot"].notna()].merge(truth, on=sf.KEYS).merge(line, on=sf.KEYS)
        result[name] = {"naming": naming(name, named), "hits": rescore(name, frames, line, season)}
        named.to_csv(OUT / f"named_{season}.csv", index=False, encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    {"first": first, "second": second}[sys.argv[1]]()
