"""
Defensive contributions, ours v Solio, in depth: spread, calibration, accuracy by role, hits, what Solio knows
that we don't, and the players we disagree on (protocol: data/validation/solio_outcomes_20261215/defcon_protocol.md).

Reads score_solio_outcomes.py's player_rows.csv.gz (run that first) and writes defcon_*.csv beside it.

Run:
    python -m research.solio.defcon_vs_solio [--folder solio_outcomes_<date>]
"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fpl_model import paths
from fpl_model.defcon_scaling import nb_sf
from fpl_model.solio.compare_solio import solio_for_snapshot
from research.solio.score_solio_outcomes import OUT, SEASON, snapshot_for

DRAWS = 2000
SEED = 20261215
REGULAR = 60
MIN_XMINS = 18
ROLE_ROUNDS = 10             # role = most common start in 2026 rounds 1..10, all before GW11
RECENT = 5
DIVERGE = 1.0                # per 90, for the sign test
ROLE = {"CB": "CB", "RB": "FB", "LB": "FB", "WB": "FB", "DM": "DM", "CM": "CM", "AM": "AW", "LW": "AW", "RW": "AW",
        "LM": "AW", "RM": "AW", "FW": "FW"}
ROLES = ["CB", "FB", "DM", "CM", "AW", "FW", "none"]


def read(name):
    return pd.read_csv(paths.current_file(name), encoding="utf-8-sig", low_memory=False)


def codes_by_id(gameweeks):
    """FPL element id -> FPL (Opta) code, from each week's Solio table."""
    tables = [solio_for_snapshot(snapshot_for(gw))[0][["FPL_ID", "FPL_Code"]] for gw in gameweeks]
    return pd.concat(tables).drop_duplicates("FPL_ID").set_index("FPL_ID")["FPL_Code"]


def match_history():
    """2026 player matches with their round and FPL code."""
    stats = read("player_match_stats.csv")
    stats = stats[stats["Season"].eq(SEASON)]
    fixtures = read("fixtures.csv")
    fixtures = fixtures[fixtures["Season"].eq(SEASON)]
    home = fixtures.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home")
    away = fixtures.rename(columns={"Away": "Team", "Home": "Opponent"}).assign(Venue="Away")
    rounds = pd.concat([home, away])[["Team", "Opponent", "Venue", "Round"]]
    codes = read("fpl_player_codes.csv").drop_duplicates("Player", keep=False)[["Player", "Opta_Code"]]
    m = stats.merge(rounds, on=["Team", "Opponent", "Venue"], how="left").merge(codes, on="Player", how="left")
    pos = read("player_match_positions.csv")
    pos = pos[pos["Season"].eq(SEASON)][["Team", "Opponent", "Venue", "Player", "Position_Resolved", "Is_Starter"]]
    return m.merge(pos, on=["Team", "Opponent", "Venue", "Player"], how="left")


def roles(history):
    starts = history[history["Is_Starter"].astype(str).eq("True") & history["Round"].le(ROLE_ROUNDS)]
    starts = starts.assign(Role=starts["Position_Resolved"].map(ROLE)).dropna(subset=["Role", "Opta_Code"])
    return starts.groupby("Opta_Code")["Role"].agg(lambda s: s.mode().iloc[0])


def prior_rates(history, row):
    """Season-to-date and recent DC per 90 from 60+ minute appearances before the forecast's round."""
    h = history[history["Minutes"].ge(60) & history["Round"].lt(row) & history["Opta_Code"].notna()].sort_values("Round")
    g = h.groupby("Opta_Code")
    season = g["Defensive_Contribution"].sum() / g["Minutes"].sum() * 90
    last = h.groupby("Opta_Code").tail(RECENT).groupby("Opta_Code")
    recent = last["Defensive_Contribution"].sum() / last["Minutes"].sum() * 90
    return pd.DataFrame({"Season_DC90": season, "Recent_DC90": recent, "Season_Apps60": g.size()})


def build(folder=OUT):
    j = pd.read_csv(folder / "player_rows.csv.gz")
    j = j[j["Origin"].eq(j["Round"]) & j["Pos"].isin(["D", "M", "F"])].copy()
    j["FPL_Code"] = j["FPL_ID"].map(codes_by_id(sorted(j["Origin"].unique())))
    history = match_history()
    j["Role"] = j["FPL_Code"].map(roles(history)).fillna("none")
    prior = pd.concat([prior_rates(history, gw).assign(Round=gw) for gw in sorted(j["Round"].unique())])
    j = j.merge(prior.reset_index().rename(columns={"Opta_Code": "FPL_Code"}), on=["FPL_Code", "Round"], how="left")
    j["Ours_DC90"] = j["DC"] / j["xMins"] * 90
    j["Regular"] = j["xMins"].ge(REGULAR) & j["Solio_Mins"].ge(REGULAR)
    keep = j["Solio_DC90"].notna() & j["xMins"].ge(MIN_XMINS) & j["minutes"].gt(0)
    j = j[keep].copy()
    m = j["minutes"] / 90
    j["Y"] = j["defensive_contribution"]
    j["Ours"], j["Solio"] = j["Ours_DC90"] * m, j["Solio_DC90"] * m
    j["Season_At"], j["Recent_At"] = j["Season_DC90"] * m, j["Recent_DC90"] * m
    threshold = np.where(j["Pos"].eq("D"), 10, 12)
    j["Hit"] = (j["Y"] >= threshold).astype(int)
    j["P_Ours"] = nb_sf(j["Ours"], threshold - 1)
    j["P_Solio"] = nb_sf(j["Solio"], threshold - 1)
    return j


def cluster_sums(d, cols):
    return d.groupby("FPL_ID")[cols].sum()


def boot_counts(n, rng):
    return rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)


def accuracy(d, rng):
    eps = 1e-6
    po, ps = d["P_Ours"].clip(eps, 1 - eps), d["P_Solio"].clip(eps, 1 - eps)
    parts = pd.DataFrame({"FPL_ID": d["FPL_ID"], "n": 1.0,
                          "so": (d["Y"] - d["Ours"]) ** 2, "ss": (d["Y"] - d["Solio"]) ** 2,
                          "a": (d["Y"] - d["Solio"]) * (d["Ours"] - d["Solio"]), "b": (d["Ours"] - d["Solio"]) ** 2,
                          "bo": (d["Hit"] - po) ** 2, "bs": (d["Hit"] - ps) ** 2,
                          "lo": -(d["Hit"] * np.log(po) + (1 - d["Hit"]) * np.log(1 - po)),
                          "ls": -(d["Hit"] * np.log(ps) + (1 - d["Hit"]) * np.log(1 - ps)), "h": d["Hit"]})
    sums = cluster_sums(parts, ["n", "so", "ss", "a", "b", "bo", "bs", "lo", "ls", "h"]).to_numpy()
    boot = boot_counts(len(sums), rng) @ sums
    t = sums.sum(axis=0)

    def pct(i, k, total, bt):
        v = (total[i] - total[k]) / total[k] * 100
        b = (bt[:, i] - bt[:, k]) / bt[:, k] * 100
        return v, np.percentile(b, 2.5), np.percentile(b, 97.5)

    mse = pct(1, 2, t, boot)
    brier = pct(5, 6, t, boot)
    ll = pct(7, 8, t, boot)
    w = boot[:, 3] / boot[:, 4]
    return {"players": len(sums), "rows": int(t[0]), "hits": int(t[9]), "hit_rate": t[9] / t[0],
            "mean_y": d["Y"].mean(), "mean_ours": d["Ours"].mean(), "mean_solio": d["Solio"].mean(),
            "mse_diff_pct": mse[0], "mse_lo": mse[1], "mse_hi": mse[2],
            "w_ours": t[3] / t[4], "w_lo": np.percentile(w, 2.5), "w_hi": np.percentile(w, 97.5),
            "p_ours": d["P_Ours"].mean(), "p_solio": d["P_Solio"].mean(),
            "brier_diff_pct": brier[0], "brier_lo": brier[1], "brier_hi": brier[2],
            "logloss_diff_pct": ll[0], "ll_lo": ll[1], "ll_hi": ll[2]}


def spread(d):
    """Among regulars: one row per player (means over his rows), SD, correlation and slope of ours on Solio."""
    p = d[d["Regular"]].groupby("FPL_ID")[["Ours_DC90", "Solio_DC90"]].mean()
    if len(p) < 5:
        return {}
    slope = np.polyfit(p["Solio_DC90"], p["Ours_DC90"], 1)[0]
    return {"reg_players": len(p), "reg_mean_ours90": p["Ours_DC90"].mean(), "reg_mean_solio90": p["Solio_DC90"].mean(),
            "sd_ours90": p["Ours_DC90"].std(), "sd_solio90": p["Solio_DC90"].std(),
            "corr": p["Ours_DC90"].corr(p["Solio_DC90"]), "slope_ours_on_solio": slope}


def calibration_slopes(d):
    out = {}
    for side in ("Ours", "Solio"):
        origin = (d["Y"] * d[side]).sum() / (d[side] ** 2).sum()
        mz = sm.OLS(d["Y"], sm.add_constant(d[side])).fit()
        logit = sm.GLM(d["Hit"], sm.add_constant(np.log(d[f"P_{side}"].clip(1e-6, 1 - 1e-6) / (1 - d[f"P_{side}"].clip(1e-6, 1 - 1e-6)))),
                       family=sm.families.Binomial()).fit()
        out.update({f"{side}_slope_origin": origin, f"{side}_mz_intercept": mz.params["const"], f"{side}_mz_slope": mz.params[side],
                    f"{side}_hit_logit_slope": logit.params.iloc[1]})
    return out


def by_group(j, rng):
    rows = []
    groups = [("all", j)] + [(f"pos_{p}", j[j["Pos"].eq(p)]) for p in "DMF"] + [(f"role_{r}", j[j["Role"].eq(r)]) for r in ROLES]
    groups += [("regulars", j[j["Regular"]])]
    for name, d in groups:
        if d["FPL_ID"].nunique() < 15:
            continue
        rows.append({"Group": name, **accuracy(d, rng), **spread(d), **calibration_slopes(d)})
    return pd.DataFrame(rows)


def deciles(j):
    out = []
    for side in ("Ours", "Solio"):
        p = j[f"P_{side}"]
        bins = pd.qcut(p.rank(method="first"), 10, labels=False)
        g = j.assign(B=bins).groupby("B")
        out.append(pd.DataFrame({"Side": side, "Decile": range(1, 11), "Rows": g.size().values,
                                 "Mean_P": g[f"P_{side}"].mean().values, "Hit_Rate": g["Hit"].mean().values}))
    return pd.concat(out)


def what_solio_knows(j, rng):
    """Our count error on the other forecasts' departures from ours; cluster-bootstrapped coefficients."""
    d = j.dropna(subset=["Season_At", "Recent_At"]).copy()
    d["E"] = d["Y"] - d["Ours"]
    specs = {"solio": ["Solio"], "season+recent": ["Season_At", "Recent_At"], "all": ["Solio", "Season_At", "Recent_At"]}
    ids = d["FPL_ID"].unique()
    index = {k: np.flatnonzero(d["FPL_ID"].to_numpy() == k) for k in ids}
    out = []
    for name, cols in specs.items():
        x = np.column_stack([d[c] - d["Ours"] for c in cols])
        y = d["E"].to_numpy()
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        draws = []
        for _ in range(DRAWS):
            pick = np.concatenate([index[k] for k in rng.choice(ids, len(ids))])
            draws.append(np.linalg.lstsq(x[pick], y[pick], rcond=None)[0])
        draws = np.array(draws)
        for i, c in enumerate(cols):
            out.append({"Spec": name, "Term": f"{c} - Ours", "Coef": coef[i],
                        "Lo": np.percentile(draws[:, i], 2.5), "Hi": np.percentile(draws[:, i], 97.5), "Rows": len(d)})
    return pd.DataFrame(out)


def players(j):
    g = j.assign(OM=j["Ours_DC90"] * j["minutes"], SM=j["Solio_DC90"] * j["minutes"]).groupby(["FPL_ID", "Player", "Team", "Pos", "Role"])
    p = pd.DataFrame({"Rows": g.size(), "Minutes": g["minutes"].sum(), "Ours90": g["OM"].sum() / g["minutes"].sum(),
                      "Solio90": g["SM"].sum() / g["minutes"].sum(), "Realized90": g["Y"].sum() / g["minutes"].sum() * 90,
                      "Season90_preGW11": g["Season_DC90"].first(), "Apps60_preGW11": g["Season_Apps60"].first(),
                      "Regular": g["Regular"].all()}).reset_index()
    p["Gap"] = p["Ours90"] - p["Solio90"]
    p["Closer"] = np.where((p["Realized90"] - p["Ours90"]).abs() < (p["Realized90"] - p["Solio90"]).abs(), "ours", "solio")
    return p.sort_values("Gap", key=np.abs, ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=OUT.name, help="score_solio_outcomes' folder under data/validation/")
    folder = paths.VALIDATION / parser.parse_args().folder
    rng = np.random.default_rng(SEED)
    j = build(folder)
    groups = by_group(j, rng).round(4)
    dec = deciles(j).round(4)
    know = what_solio_knows(j, rng).round(4)
    ps = players(j).round(2)
    groups.to_csv(folder / "defcon_groups.csv", index=False, encoding="utf-8-sig")
    dec.to_csv(folder / "defcon_deciles.csv", index=False, encoding="utf-8-sig")
    know.to_csv(folder / "defcon_what_solio_knows.csv", index=False, encoding="utf-8-sig")
    ps.to_csv(folder / "defcon_players.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 260, "display.max_columns", 60, "display.max_rows", 200):
        print(groups.to_string(index=False))
        print(dec.to_string(index=False))
        print(know.to_string(index=False))
        reg = ps[ps["Regular"] & ps["Rows"].ge(3)]
        print(reg.head(30).to_string(index=False))
        big = reg[reg["Gap"].abs().ge(DIVERGE)]
        print(f"\ngap >= {DIVERGE}/90 among regulars with 3+ rows: {len(big)} players; closer: {big['Closer'].value_counts().to_dict()}")
        for sign, part in (("ours higher", big[big["Gap"] > 0]), ("Solio higher", big[big["Gap"] < 0])):
            print(f"  {sign}: {len(part)}, closer {part['Closer'].value_counts().to_dict()}, "
                  f"realized - ours {(part['Realized90'] - part['Ours90']).mean():+.2f}, realized - Solio {(part['Realized90'] - part['Solio90']).mean():+.2f}")
        print("\nroles:", j.groupby("Role")["FPL_ID"].nunique().to_dict())


if __name__ == "__main__":
    main()
