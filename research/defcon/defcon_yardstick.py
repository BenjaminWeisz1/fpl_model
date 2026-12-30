"""One scorer for the defcon improvement series: forecasts against FPL's real defensive-contribution hits.

Two tables (protocol: data/validation/defcon_minutes_20261227/protocol.md; plan: data/validation/defcon_plan_20261227/PLAN.md):

- `held_out_rows()`: the production heads trained on earlier seasons only, for 2025/26 and 2026/27, one row per
  appearance. It runs predict.py's own code up to its validation section, so features and models are production's; nothing
  is written to data/current or the model cache. Scores rates, at the minutes played.
- `frozen_rows()`: the last pre-deadline part-2 snapshot of each gameweek, every forecast player of a played match. Scores
  points, at the minutes forecast before the deadline.

Later steps import `points_mse`, `log_loss`, `compare` and `group_table` and add their own forecast columns.

Run (under a minute; about five when player_match_stats.csv has changed, as the held-out frames are rebuilt):
    python -u -X utf8 -m research.defcon.defcon_yardstick
"""
import ast
import contextlib
import io
import pickle

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.assemble.build_simulation_features import DEFCON_P90_MAX
from fpl_model.defcon import model_cache
from fpl_model.defcon_scaling import nb_sf, points_mu90
from fpl_model.solio.compare_solio import solio_for_snapshot

OUT = paths.VALIDATION / "defcon_minutes_20261227"
SEASON = 2026
FIRST_FROZEN_GW = 10
THRESHOLD = {"D": 10, "M": 12, "F": 12}
KEYS = ["Season", "Team", "Opponent", "Venue", "Player"]
ROLE = {"CB": "CB", "LB": "FB", "RB": "FB", "WB": "FB", "DM": "DM", "CM": "DM", "AM": "AM", "LM": "AM", "RM": "AM",
        "LW": "AM", "RW": "AM", "FW": "FW"}
FALLBACK_ROLE = {"D": "FB", "M": "AM", "F": "FW"}
BANDS = [-0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
EXPERIENCE = [-1, 9, 37, 113, 10_000]        # matches before: under 10, to one season, to three, more
LAST_SEASON_WEIGHT, PRIOR_MATCHES = 0.5, 4   # the plain average; chosen before scoring, not tuned
DRAWS, SEED = 2000, 20261227


def read(name):
    return pd.read_csv(paths.current_file(name), encoding="utf-8-sig", low_memory=False)


def fpl_era_matches():
    """FPL-era player matches in playing order, with the round (2026/27), slot played and team-match number."""
    h = read("player_match_stats.csv")
    h = h[h["Data_Source"].eq("FPL_API")].copy()
    fx = read("fixtures.csv")
    rounds = pd.concat([fx.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home"),
                        fx.rename(columns={"Away": "Team", "Home": "Opponent"}).assign(Venue="Away")])
    h = h.merge(rounds[["Season", "Team", "Opponent", "Venue", "Round"]], on=KEYS[:4], how="left", validate="many_to_one")
    pos = read("player_match_positions.csv")[[*KEYS, "Position_Resolved"]].drop_duplicates(KEYS)
    h = h.merge(pos, on=KEYS, how="left", validate="many_to_one")
    # MatchIDs are per row but in fetch order; 2026/27 has rounds, which outrank them.
    first = h.groupby(KEYS[:4])["MatchID"].transform("min")
    h["_key"] = h["Round"].fillna(0) * 1e7 + first
    h["Team_Match"] = h.groupby(["Season", "Team"])["_key"].rank(method="dense").astype(int)
    return h.sort_values(["Season", "_key"]).drop(columns="_key").reset_index(drop=True)


def prior_role(matches):
    """Each appearance's usual slot group before it: the most common of his earlier FPL-era matches, else that match's own."""
    group = matches["Position_Resolved"].map(ROLE)
    counts = pd.get_dummies(group).groupby(matches["Player"]).cumsum() - pd.get_dummies(group).astype(int)
    usual = counts.idxmax(axis=1).where(counts.max(axis=1) > 0)
    return usual.fillna(group)


def _held_out_models():
    """Run predict.py up to its ablation section; return its scope and the held-out models by label."""
    path = paths.ROOT / "fpl_model" / "defcon" / "predict.py"
    body = ast.parse(path.read_text(encoding="utf-8-sig")).body

    def assigned(node):
        return {t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)}

    split = next(i for i, n in enumerate(body) if isinstance(n, ast.FunctionDef) and n.name == "evaluate_oot") + 1
    stop = next(i for i, n in enumerate(body) if "_prior_players" in assigned(n))
    scope, models = {"__file__": str(path), "__name__": "defcon_held_out"}, {}
    # The production cache is read, never written.
    model_cache._store_cached_model = lambda *a, **k: None
    model_cache._initialise_model_cache = lambda: None
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        exec(compile(ast.Module(body[:split], []), str(path), "exec"), scope)
        scope["report_metrics"] = scope["score_validation"] = lambda *a, **k: None
        evaluate = scope["evaluate_oot"]

        def keep(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            models[args[5]] = result[0]
            return result

        scope["evaluate_oot"] = keep
        exec(compile(ast.Module(body[split:stop], []), str(path), "exec"), scope)
    print(f"held-out models: {log.getvalue().count('cache hit')} of 6 from the cache")
    return scope, models


def implied_mean(prob, pos):
    """The 90-minute mean behind a 90-minute chance, on the points scale (build_simulation_features.invert_mu, vectorised)."""
    grid = np.linspace(1e-6, 60, 60_001)
    prob, pos = np.minimum(np.asarray(prob, dtype=float), DEFCON_P90_MAX), np.asarray(pos)
    k = np.vectorize(THRESHOLD.get)(pos) - 1
    mu = np.zeros(len(prob))
    for value in np.unique(k):
        mu[k == value] = np.interp(prob[k == value], nb_sf(grid, value), grid)
    return points_mu90(np.where(prob <= 1e-9, 0.0, mu), pos)


def held_out_rows(refresh=False):
    """Appearances of 2025/26 and 2026/27 with the held-out 90-minute mean (`mu`), the count and the hit."""
    cache = OUT / "held_out_rows.pkl"
    matches = fpl_era_matches()
    if cache.is_file() and not refresh:
        saved = pickle.loads(cache.read_bytes())
        if saved["matches"] == len(matches):
            return saved["rows"]
    scope, models = _held_out_models()
    parts = []
    for season in (SEASON - 1, SEASON):
        for pos, frame, cols, start in (("D", "df_def", "DEF_FEATURE_COLS", "Defender ("),
                                        ("M", "df_mid", "MID_FEATURE_COLS", "Midfielder/Forward ("),
                                        ("F", "df_fwd", "FWD_FEATURE_COLS", "Forward-only (")):
            d = scope[frame]
            d = d[d["Season"].eq(season) & (d["IsForward"].eq(0) if pos == "M" else True)]
            model = next(m for label, m in models.items() if label.startswith(f"{start}Season {season}"))
            p90 = model.predict_proba(d[scope[cols]].values)[:, 1]
            parts.append(d[[*KEYS, "MatchesPlayed"]].assign(Pos=pos, mu=implied_mean(p90, np.full(len(d), pos))))
    r = pd.concat(parts)
    duplicated = r.duplicated(KEYS, keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows are in two heads' frames")
    matches["Role"] = prior_role(matches)
    r = r.merge(matches[[*KEYS, "Minutes", "Defensive_Contribution", "Round", "Team_Match", "Role"]], on=KEYS,
                how="left", validate="one_to_one")
    before = read("player_match_stats.csv").groupby("Player")["Season"].min()
    r["Arrival"] = r["Player"].map(before).eq(r["Season"])
    r = r.rename(columns={"Defensive_Contribution": "DC"})
    r["Role"] = r["Role"].fillna(r["Pos"].map(FALLBACK_ROLE))
    r["Threshold"] = r["Pos"].map(THRESHOLD)
    r["Hit"] = r["DC"].ge(r["Threshold"]).astype(float)
    if r["DC"].isna().any():
        raise ValueError("held-out rows without a defensive contribution count")
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps({"matches": len(matches), "rows": r}))
    return r


def last_snapshot(gameweek):
    """The gameweek's last pre-deadline part-2 snapshot, or None."""
    found = sorted((paths.SNAPSHOTS / str(SEASON) / f"GW{gameweek:02d}").glob("*_pre_deadline_partall"))
    return found[-1] if found else None


def frozen_rows(first=FIRST_FROZEN_GW, last=38):
    """Every outfield forecast row of a played match in its own gameweek, from the last pre-deadline snapshots."""
    matches = fpl_era_matches()
    matches["Role"] = prior_role(matches)
    now = matches[matches["Season"].eq(SEASON)]
    played = set(zip(now["Team"], now["Opponent"], now["Venue"], now["Round"]))
    players = read("players_current.csv")
    full = dict(zip(players["Team_Short"], players["Team"]))
    parts = []
    for gw in range(first, last + 1):
        snap = last_snapshot(gw)
        if snap is None:
            continue
        s = pd.read_csv(snap / "outputs" / "simulation_features.csv", encoding="utf-8-sig")
        s = s[s["Pos"].isin(THRESHOLD)].copy()
        s["mu"] = points_mu90(s["Defcon_Mu90"].fillna(0.0), s["Pos"])
        s["Team"], s["Opponent"] = s["Team"].replace(full), s["Opponent"].replace(full)
        s["Fixture_Factor"] = (s["mu"] / s.groupby(["Player", "Team"])["mu"].transform("mean")).fillna(1.0)
        s = s[s["Round"].eq(gw)]
        s = s[[key in played for key in zip(s["Team"], s["Opponent"], s["Venue"], s["Round"])]]
        if s.empty:
            continue
        solio, _ = solio_for_snapshot(snap)
        if solio is None:
            s["Solio_DC90"] = np.nan
        else:
            s["_short"] = s["Team"].map(dict(zip(players["Team"], players["Team_Short"])))
            s = s.merge(solio[["Web_Name", "Team_Short", "Solio_DC90"]].rename(columns={"Team_Short": "_short"}),
                        on=["Web_Name", "_short"], how="left", validate="many_to_one")
        parts.append(s[["Player", "Web_Name", "Team", "Opponent", "Venue", "Pos", "Round", "xMins", "xMins_Raw", "P1", "P60",
                        "mu", "Fixture_Factor", "Solio_DC90"]].assign(GW=gw, Snapshot=snap.name))
    r = pd.concat(parts, ignore_index=True)
    r = r.merge(now[["Player", "Team", "Opponent", "Venue", "Minutes", "Defensive_Contribution"]],
                on=["Player", "Team", "Opponent", "Venue"], how="left", validate="one_to_one")
    r = r.rename(columns={"Defensive_Contribution": "DC"}).fillna({"Minutes": 0, "DC": 0})
    # For grouping only: his usual slot as known at the last match, not at the forecast.
    group = matches.dropna(subset=["Role"]).groupby("Player")["Role"].last()
    r["Role"] = r["Player"].map(group).fillna(r["Pos"].map(FALLBACK_ROLE))
    everyone = read("player_match_stats.csv")
    r["Arrival"] = r["Player"].map(everyone.groupby("Player")["Season"].min()).fillna(SEASON).eq(SEASON)
    earlier = everyone[everyone["Season"].lt(SEASON)].groupby("Player").size()
    r["MatchesPlayed"] = r["Player"].map(earlier).fillna(0)
    r["Threshold"] = r["Pos"].map(THRESHOLD)
    r["Hit"] = r["DC"].ge(r["Threshold"]).astype(float)
    return r


def plain_average(r, matches):
    """DC per 90 before each row: this season, half of last season, and four matches of his role's 2025/26 mean."""
    long = matches[matches["Minutes"].ge(60)]
    role = long.assign(g=long["Position_Resolved"].map(ROLE)).query("Season == @SEASON - 1").groupby("g")
    # 2025/26 has no earlier FPL-era season, so its rows take the season's own role mean (a benchmark, never an arm).
    level = role["Defensive_Contribution"].sum() / role["Minutes"].sum() * 90
    order = "Round" if "GW" in r else "Team_Match"
    stats = ["Defensive_Contribution", "Minutes"]
    # Sums over his rows up to each match, looked up strictly before the forecast's match.
    h = long[["Season", "Player", order, *stats]].dropna(subset=[order]).sort_values(order, kind="stable")
    h[stats] = h.groupby(["Season", "Player"])[stats].cumsum().astype(float)
    h[order] = h[order].astype(float)
    left = r[["Season", "Player"]].assign(**{order: r[order].astype(float)}, _row=np.arange(len(r))).sort_values(order)
    now = pd.merge_asof(left, h, on=order, by=["Season", "Player"], allow_exact_matches=False).set_index("_row")[stats].sort_index()
    last = long.groupby(["Season", "Player"])[stats].sum()
    before = last.reindex(pd.MultiIndex.from_arrays([r["Season"] - 1, r["Player"]])).fillna(0).to_numpy()
    total = now.fillna(0).to_numpy() + LAST_SEASON_WEIGHT * before
    return (total[:, 0] + PRIOR_MATCHES * r["Role"].map(level).to_numpy()) / (total[:, 1] / 90 + PRIOR_MATCHES)


def hit_chance(mu90, minutes, threshold):
    """Chance of reaching the threshold with a 90-minute mean and given minutes."""
    return nb_sf(np.asarray(mu90, dtype=float) * np.asarray(minutes, dtype=float) / 90, np.asarray(threshold) - 1)


def points_mse(hit, chance):
    """Squared error of the two defcon points, per row."""
    return 4 * (np.asarray(hit, dtype=float) - np.asarray(chance, dtype=float)) ** 2


def log_loss(hit, chance):
    """Log loss per row."""
    p, y = np.clip(np.asarray(chance, dtype=float), 1e-4, 1 - 1e-4), np.asarray(hit, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def compare(rows, candidate, control, cluster="Player"):
    """Mean of candidate - control per-row losses with a 95% interval, resampling clusters. Below 0 favours the candidate."""
    d = np.asarray(candidate, dtype=float) - np.asarray(control, dtype=float)
    codes, names = pd.factorize(rows[cluster])
    sums = np.column_stack([np.bincount(codes, d, len(names)), np.bincount(codes, minlength=len(names))])
    draws = np.random.default_rng(SEED).multinomial(len(names), np.full(len(names), 1 / len(names)), size=DRAWS) @ sums
    lo, hi = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def groupings(r, chance):
    """The groups every step reports, as (name, mask)."""
    yield "all", pd.Series(True, index=r.index)
    yield "D+M", r["Pos"].isin(["D", "M"])
    for column, label in (("Pos", "pos"), ("Role", "role")):
        for value in sorted(r[column].unique()):
            yield f"{label} {value}", r[column].eq(value)
    yield "arrivals", r["Arrival"]
    yield "established", ~r["Arrival"]
    for column, edges, label in ((pd.Series(chance, index=r.index), BANDS, "band"), (r["MatchesPlayed"], EXPERIENCE, "matches")):
        cut = pd.cut(column, edges)
        for value in cut.cat.categories:
            yield f"{label} {value}", cut.eq(value)


def group_table(r, arms, control, loss):
    """Per group: rows, hits, each arm's mean chance and loss, and its change from the control with an interval.

    Args:
        r: Rows from held_out_rows() or frozen_rows().
        arms: {name: hit chance per row}, the control included.
        control: The control's name; bands use its chances.
        loss: points_mse or log_loss.
    """
    out = []
    losses = {name: loss(r["Hit"], p) for name, p in arms.items()}
    for name, mask in groupings(r, arms[control]):
        m = mask.to_numpy()
        if m.sum() < 30:
            continue
        row = {"Group": name, "Rows": int(m.sum()), "Players": r["Player"][m].nunique(), "Hit_rate": r["Hit"][m].mean()}
        for arm, p in arms.items():
            row[f"{arm}_mean"], row[f"{arm}_loss"] = np.asarray(p)[m].mean(), losses[arm][m].mean()
            if arm != control:
                row[f"{arm}_diff"], row[f"{arm}_lo"], row[f"{arm}_hi"] = compare(r[m], losses[arm][m], losses[control][m])
        out.append(row)
    return pd.DataFrame(out)


def main():
    matches = fpl_era_matches()
    held = held_out_rows()
    held["plain"] = plain_average(held, matches)
    arms = {"ours": hit_chance(held["mu"], held["Minutes"], held["Threshold"]),
            "plain": hit_chance(held["plain"], held["Minutes"], held["Threshold"])}
    tables = {}
    for season, label in ((SEASON - 1, "2025"), (SEASON, "2026")):
        m = held["Season"].eq(season).to_numpy()
        tables[f"rates_{label}"] = group_table(held[m].reset_index(drop=True), {k: v[m] for k, v in arms.items()}, "ours", log_loss)

    frozen = frozen_rows()
    frozen["Season"] = SEASON
    frozen["plain"] = plain_average(frozen, matches) * frozen["Fixture_Factor"].clip(0.5, 2)
    frozen["ours"] = hit_chance(frozen["mu"], frozen["xMins"], frozen["Threshold"])
    tables["points_frozen"] = group_table(frozen, {"ours": frozen["ours"].to_numpy(), "plain": hit_chance(
        frozen["plain"], frozen["xMins"], frozen["Threshold"])}, "ours", points_mse)
    s = frozen[frozen["Solio_DC90"].notna() & frozen["Minutes"].gt(0)].reset_index(drop=True)
    tables["solio_at_minutes_played"] = group_table(s, {
        "ours": hit_chance(s["mu"], s["Minutes"], s["Threshold"]),
        "solio": hit_chance(s["Solio_DC90"], s["Minutes"], s["Threshold"]),
        "solio_fx": hit_chance(s["Solio_DC90"] * s["Fixture_Factor"].clip(0.5, 2), s["Minutes"], s["Threshold"])}, "ours", points_mse)

    print("frozen rows by gameweek:", frozen.groupby("GW").size().to_dict(), "| Solio weeks:", sorted(s["GW"].unique().tolist()))
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        for name, t in tables.items():
            t.round(5).to_csv(OUT / f"yardstick_{name}.csv", index=False, encoding="utf-8-sig")
            print(f"\n{name} (diff = change from ours, below 0 = better than ours)\n{t.round(4).to_string(index=False)}")
    frozen.to_csv(OUT / "frozen_rows.csv.gz", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
