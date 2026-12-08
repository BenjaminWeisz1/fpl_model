"""The FotMob path for new-player priors: FotMob seasons as a third source for PriorModel.

Builds a player-season table from the frozen FotMob league lists (data/raw/fotmob/,
fpl_model/fetch/fetch_fotmob_leagues.py), matches arrivals to it by name or by
data/current/lookups/fotmob_id_overrides.csv, and extends new_player_priors.PriorModel with "F:" slots: up to three
FotMob seasons with their own pooled league mean (mu_F) and club-strength coefficient (beta_F); the other parameters
are shared (§116). Used by build_new_player_priors.py and the validation scripts; reads only.
"""
import difflib
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_leagues import CALENDAR_LEAGUES, FIRST_SEASON, LEAGUE_DIR, LEAGUES  # noqa: E402
from fpl_model.player_ratings import new_player_priors as npp  # noqa: E402

FID_LEAGUE = {fid: name for name, (fid, _) in LEAGUES.items()}


def _normalize_name(name):
    """Return a name's lower-case tokens with accents dropped.

    The same rule as build_new_player_priors._norm, repeated here because importing it would be circular.
    """
    t = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", t).split()
OVERRIDES = paths.current_file("fotmob_id_overrides.csv", root=npp.DATA)
MIN_TEAMS = 8          # a league-season listing fewer clubs is a fragment and is dropped (§119)
MIN_LIST_SHARE = 0.5   # an xG (xA) list summing to less than this share of goals (assists) is partial (§119)


def _load_stat_list(path):
    """Return one FotMob stat list as a frame, or None when the file is missing or empty."""
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for tl in d.get("TopLists", []) for r in tl["StatList"]]
    return pd.DataFrame(rows) if rows else None


def load_fotmob():
    """Return one row per league, season and FotMob player.

    Columns: FM_ID, Name, TeamId, Minutes, Matches, PenGoals, NPG, npxG (NPG where the league-season has no usable xG
    list), xA (assists where it has no usable xA list), Has_xG, Has_xA, z (club strength), League and Season.
    """
    out = []
    keys = sorted({tuple(p.stem.split("_")[:2]) for p in LEAGUE_DIR.glob("*_*_*.json")})
    for fid, season in keys:
        fid, season = int(fid), int(season)
        L = {s: _load_stat_list(LEAGUE_DIR / f"{fid}_{season}_{s}.json") for s in
             ("mins_played", "expected_goals", "expected_assists", "goals", "goal_assist")}
        if L["mins_played"] is None:
            continue
        mp = L["mins_played"]
        df = pd.DataFrame({"FM_ID": mp["ParticiantId"], "Name": mp["ParticipantName"], "TeamId": mp["TeamId"],
                           "Minutes": mp["StatValue"].astype(float), "Matches": mp["MatchesPlayed"]})

        def col(name, field="StatValue"):
            s = L[name]  # noqa: B023 (col is called only within this iteration)
            return dict(zip(s["ParticiantId"], s[field].astype(float))) if s is not None else {}

        pen = col("goals", "SubStatValue")
        goals = col("goals")
        if df["TeamId"].nunique() < MIN_TEAMS:     # a fragment, such as Greece 2021 with two clubs
            continue
        # Some xG and xA lists are partial (Brazil 2020-22 sums to 0.1-0.2 of goals), and a player missing from one
        # would get 0. Use a list only if it sums to at least MIN_LIST_SHARE of the goals (assists) (§119).
        has_xg = L["expected_goals"] is not None and \
            L["expected_goals"]["StatValue"].sum() >= MIN_LIST_SHARE * sum(goals.values())
        has_xa = L["expected_assists"] is not None and \
            L["expected_assists"]["StatValue"].sum() >= MIN_LIST_SHARE * sum(col("goal_assist").values())
        df["PenGoals"] = df["FM_ID"].map(pen).fillna(0.0)
        df["NPG"] = (df["FM_ID"].map(goals).fillna(0.0) - df["PenGoals"]).clip(lower=0)
        if has_xg:
            df["npxG"] = (df["FM_ID"].map(col("expected_goals")).fillna(0.0) - df["PenGoals"]).clip(lower=0)
        else:
            df["npxG"] = df["NPG"]
        df["xA"] = df["FM_ID"].map(col("expected_assists") if has_xa else col("goal_assist")).fillna(0.0)
        df["Has_xG"], df["Has_xA"] = has_xg, has_xa
        team = df.groupby("TeamId").agg(x=("npxG", "sum"), n=("Matches", "max"))
        rate = team["x"] / team["n"].clip(lower=1)
        rate = rate[rate > 0]
        df["z"] = df["TeamId"].map(np.log(rate / rate.mean())).fillna(0.0)
        df["League"], df["Season"] = FID_LEAGUE[fid], season
        out.append(df)
    return pd.concat(out, ignore_index=True)


def match_fotmob_id(player, pool):
    """Return the FotMob ID of the one player in `pool` matching a transfers.csv name, else None.

    The rule of build_new_player_priors.match_ids_by_name.
    """
    tok = set(_normalize_name(player))
    names = list(zip(pool["FM_ID"], pool["Name"]))
    hits = {int(i) for i, n in names
            if tok and (tok <= set(_normalize_name(n)) or (len(set(_normalize_name(n))) >= 2 and set(_normalize_name(n)) <= tok))}
    if not hits:
        full = " ".join(_normalize_name(player))
        hits = {int(i) for i, n in names if difflib.SequenceMatcher(None, full, " ".join(_normalize_name(n))).ratio() >= 0.88}
    return hits.pop() if len(hits) == 1 else None


def find_last_season(league, season):
    """Return the FotMob season an arrival in Premier League season S last played.

    S - 1 for leagues on a European calendar (2025 is 2025/26); S itself for calendar-year leagues, which he leaves
    part-way through, as transfers.csv's Min_Old does.
    """
    return season if league in CALENDAR_LEAGUES else season - 1


def attach_fotmob(arr, slots, fm):
    """Replace the slots of arrivals found in FotMob with their FotMob seasons.

    Up to three seasons from the last one, none before FIRST_SEASON. An override ID with no row in the last season is
    treated like an unmatched name.

    Args:
        arr, slots: new_player_priors.attach_priors' output.
        fm: load_fotmob()'s table.

    Returns:
        (arr with FM_ID, FM_Seasons, FM_NoXG and Path "fotmob" where matched, a copy of slots).
    """
    arr = arr.copy()
    slots = {"m": slots["m"].copy(), "z": slots["z"].copy(), "league": slots["league"].copy(),
             "x": {k: v.copy() for k, v in slots["x"].items()}}
    by_id = {k: g for k, g in fm[fm["Minutes"] > 0].groupby("FM_ID")}
    overrides = {}
    if OVERRIDES.exists():   # hand-found FotMob IDs for names the matcher misses, maintained by the user
        o = pd.read_csv(OVERRIDES, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        overrides = {(r.Player, int(r.Season)): int(r.FotMob_ID) for r in o.itertuples() if r.FotMob_ID.strip()}
    pools = {k: g for k, g in fm[fm["Minutes"] > 0].groupby(["League", "Season"])}
    ids, n_seasons, no_xg = [], [], []
    K = slots["m"].shape[1]
    for i, r in enumerate(arr.itertuples()):
        fid = None
        last = find_last_season(r.League, r.Season)
        if r.League in LEAGUES and last >= FIRST_SEASON and (r.League, last) in pools:
            fid = overrides.get((r.Player, r.Season)) or match_fotmob_id(r.Player, pools[(r.League, last)])
            if fid is not None and (fid not in by_id or not (by_id[fid]["Season"] == last).any()):
                if (r.Player, r.Season) in overrides:
                    print(f"[fotmob] override ID {fid} for {r.Player} ({r.Season}) has no {last} row; "
                          f"transfers.csv values kept")
                fid = None
        ids.append(fid)
        if fid is None:
            n_seasons.append(0)
            no_xg.append(False)
            continue
        g = by_id[fid]
        slots["m"][i, :] = 0
        slots["z"][i, :] = 0
        slots["league"][i, :] = ""
        for v in slots["x"].values():
            v[i, :] = 0
        found, lacks = 0, False
        for k in range(K):
            rows = g[g["Season"] == last - k]
            if not len(rows):
                continue
            found += 1
            lacks |= not rows["Has_xG"].all()
            slots["m"][i, k] = rows["Minutes"].sum()
            slots["x"]["npxG"][i, k] = rows["npxG"].sum()
            slots["x"]["xAG"][i, k] = rows["xA"].sum()
            slots["league"][i, k] = "F:" + rows.sort_values("Minutes").iloc[-1]["League"]
            slots["z"][i, k] = float(np.average(rows["z"], weights=rows["Minutes"]))
        n_seasons.append(found)
        no_xg.append(lacks)
    arr["FM_ID"] = ids
    arr["FM_Seasons"] = n_seasons
    arr["FM_NoXG"] = no_xg
    arr.loc[arr["FM_ID"].notna(), "Path"] = "fotmob"
    return arr, slots


class FPriorModel(npp.PriorModel):
    """PriorModel with the FotMob path.

    theta = [d, beta_U, b, M0, gamma, mu_U, mu_M, alpha, mu_F, beta_F, u...].
    """

    def __init__(self, target, use_strength=True, lam=1.0, use_age=False, use_strength_f=True):
        super().__init__(target, use_strength, lam, use_age)
        self.use_strength_f = use_strength_f

    def _unpack(self, theta, leagues):
        p = super()._unpack(np.r_[theta[:8], theta[10:]], leagues)
        p["mu_F"] = theta[8]
        p["beta_F"] = theta[9] if self.use_strength_f else 0.0
        return p

    @staticmethod
    def predict_with(p, arr, slots, target, pre=None):
        """Return the prior of every arrival under parameters p, with "F:" slots on their own mean and strength."""
        pre = npp.PriorModel.arrays(arr, target) if pre is None else pre
        lg = slots["league"]
        if "_codes" not in slots:
            slots["_codes"], inv = np.unique(lg.astype(str), return_inverse=True)
            slots["_inv"] = inv.reshape(lg.shape)

        def mu(L):
            return p["mu_U"] if L.startswith("U:") else p.get("mu_F", 0.0) if L.startswith("F:") else p["mu_M"]

        table = np.array([0.0 if not L else mu(L) + p["u"].get(L, 0.0) for L in slots["_codes"]])
        btab = np.array([p["beta"] if L.startswith("U:") else p.get("beta_F", 0.0) if L.startswith("F:") else 0.0
                         for L in slots["_codes"]])
        logf = table[slots["_inv"]]
        beta = btab[slots["_inv"]]
        w = p["d"] ** np.arange(lg.shape[1])
        V = (slots["m"] / 90.0 * w).sum(1)
        X = (w * np.exp(logf + beta * slots["z"]) * slots["x"][target]).sum(1)
        return ((X + p["b"] * pre["pos"] * p["M0"] / 90) / (V + p["M0"] / 90) * pre["tar"] ** p["gamma"]
                * np.exp(p.get("alpha", 0.0) * pre["age"]))

    def fit(self, arr, slots, tag="all"):
        """Fit the parameters as PriorModel.fit does, with mu_F and beta_F added; return self."""
        t = self.target
        leagues = sorted({L for L in slots["league"].ravel() if L})
        A = arr[f"{tag}_{t}_A"].to_numpy()
        B = arr[f"{tag}_{t}_B"].to_numpy()
        scale = max(B.sum(), 1.0) / 1000.0
        pre = self.arrays(arr, t)

        def loss(theta):
            p = self._unpack(theta, leagues)
            pr = self.predict_with(p, arr, slots, t, pre)
            return ((B * pr ** 2 - 2 * A * pr).sum() / scale
                    + self.lam * sum(v ** 2 for v in p["u"].values()))

        theta0 = np.r_[0.0, 0.0, 0.0, np.log(500.0), 0.15, np.log(0.7), np.log(0.7), 0.0, np.log(0.7), 0.0,
                       np.zeros(len(leagues))]
        bounds = [(-6, 6), (-2, 3), (np.log(0.2), np.log(5)), (np.log(10), np.log(20000)), (-1, 2),
                  (np.log(0.1), np.log(3)), (np.log(0.1), np.log(3)), (-0.3, 0.3),
                  (np.log(0.1), np.log(3)), (-2, 3)] + [(-2, 2)] * len(leagues)
        res = minimize(loss, theta0, method="L-BFGS-B", bounds=bounds)
        self.p = self._unpack(res.x, leagues)
        self.converged = bool(res.success)
        return self

    def summary(self):
        """Return PriorModel.summary() with the FotMob path's mean and strength coefficient."""
        out = super().summary()
        p = self.p
        out["f"] = {L: float(np.exp((p["mu_U"] if L.startswith("U:") else p["mu_F"] if L.startswith("F:")
                                     else p["mu_M"]) + u)) for L, u in p["u"].items()}
        out["f_mean_fotmob"] = float(np.exp(p["mu_F"]))
        out["beta_F"] = float(p["beta_F"])
        return out


def fit_with_cv(arr, slots, target, use_strength_f=True):
    """Return an FPriorModel fitted with the ridge strength chosen by leave-one-season-out CV, as npp.fit_with_cv."""
    seasons = sorted(arr["Season"].unique())
    best = None
    for lam in npp.LAMBDAS:
        tot = 0.0
        for s in seasons:
            tr, trs = npp.select_rows(arr, slots, arr["Season"] != s)
            te, tes = npp.select_rows(arr, slots, arr["Season"] == s)
            mdl = FPriorModel(target, lam=lam, use_strength_f=use_strength_f).fit(tr, trs)
            tot += npp.sse(mdl.predict(te, tes), te, target).sum()
        if best is None or tot < best[1]:
            best = (lam, tot)
    mdl = FPriorModel(target, lam=best[0], use_strength_f=use_strength_f).fit(arr, slots)
    mdl.lam_cv = best[0]
    return mdl
