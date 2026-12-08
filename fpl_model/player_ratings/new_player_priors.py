"""Goal and assist priors for players new to the Premier League: data, model and fitting.

Shared by the production writer, build_new_player_priors.py, and the validation scripts in research/player_ratings/.
Builds the arrivals dataset (transfers.csv rows with blank Notes, a league other than the Premier League and an
outfield position), attaches up to three earlier seasons from the frozen Understat league files
(data/raw/understat/league/) or the row's manual values, and fits PriorModel to the arrivals' first Premier League
seasons (§103). Reads only; fpl_model/player_ratings/fotmob_priors.py adds the FotMob path.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fpl_model import paths

ROOT = paths.ROOT
DATA = paths.CURRENT
LEAGUE_CACHE = paths.RAW / "understat" / "league"

AVG_NPG_CONCEDED = 1.32023              # reference non-penalty goals per team-match, as in build_player_ratings.py
UNDERSTAT_LEAGUE = {"La Liga": "La_liga", "Bundesliga": "Bundesliga", "Serie A": "Serie_A",
                    "Ligue 1": "Ligue_1", "Russian Premier League": "RFPL"}
REST_OF_WORLD = {"Brazilian Série A", "Brazilian Série B", "Liga Argentina", "MLS", "Paraguayan Primera Div",
                 "K League", "J. League", "Liga MX", "Saudi Pro League", "Chinese Super League",
                 "Ecuador Serie A"}
N_PRIOR_SEASONS = 3                 # earlier seasons each arrival's prior uses
# Per target: (Understat column, transfers.csv expected and real columns, position-prior column).
TARGETS = {"npxG": ("npxG", "npxG_Old", "NPG_Old", "NPG/90"),
           "xAG": ("xA", "xAG_Old", "Assists_Old", "Assists/90")}


def classify_league(league):
    """Return the league group an arrival's prior is adopted or rejected by."""
    if league in ("La Liga", "Bundesliga", "Serie A"):
        return "top3"
    if league == "Ligue 1":
        return "ligue1"
    if league == "Championship":
        return "championship"
    if league in REST_OF_WORLD:
        return "rest_of_world"
    return "other_europe"


# Understat league data
def load_understat():
    """Return player-season totals and team-season strength for the five Understat leagues.

    A team's strength is z = log(team npxG per match / the league-season's mean team npxG per match).

    Returns:
        (players, teams): players with ULeague, Season, Understat_ID, Name, Team, Minutes, npxG, xA, Position and z;
        teams with ULeague, Season, Team and z.
    """
    players, teams = [], []
    for path in sorted(LEAGUE_CACHE.glob("*_*.json")):
        league, season = path.stem.rsplit("_", 1)
        if league == "EPL" or not season.isdigit():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        season = int(season)
        tstr = {}
        for t in d["teams"].values():
            h = t["history"]
            if h:
                tstr[t["title"]] = sum(float(m["npxG"]) for m in h) / len(h)
        mean = np.mean(list(tstr.values()))
        for title, v in tstr.items():
            teams.append({"ULeague": league, "Season": season, "Team": title, "z": float(np.log(v / mean))})
        for p in d["players"]:
            players.append({"ULeague": league, "Season": season, "Understat_ID": int(p["id"]),
                            "Name": p["player_name"], "Team": p["team_title"], "Minutes": float(p["time"]),
                            "npxG": float(p["npxG"]), "xA": float(p["xA"]), "Position": p["position"]})
    players, teams = pd.DataFrame(players), pd.DataFrame(teams)
    zmap = {(r.ULeague, r.Season, r.Team): r.z for r in teams.itertuples()}
    # A player who moved within the league lists "A,B": average the teams' strengths.
    players["z"] = [np.mean([zmap.get((r.ULeague, r.Season, t.strip()), 0.0) for t in str(r.Team).split(",")])
                    for r in players.itertuples()]
    return players, teams


# Position priors
def load_position_priors(positions):
    """Return {Pos: {'NPG/90', 'Assists/90'}} from position_combinations.csv.

    Uses build_player_ratings.position_prior's rule: each listed position counts twice the next.
    """
    single = pd.read_csv(paths.current_file("position_combinations.csv", root=DATA)).set_index("Pos")
    out = {}
    for pos in set(positions):
        parts = [p.strip() for p in str(pos).split(",")]
        w = [2.0 ** (len(parts) - 1 - i) for i in range(len(parts))]
        out[pos] = {c: float(np.average(single.loc[parts, c], weights=w)) for c in ["NPG/90", "Assists/90"]}
    return out


# Arrivals dataset
def select_arrivals():
    """Return the arrivals: transfers.csv rows since 2017 with blank Notes, a non-PL league and no GK position."""
    t = pd.read_csv(paths.current_file("transfers.csv", root=DATA), encoding="utf-8-sig")
    for c in ["Min_Old", "npxG_Old", "xAG_Old", "NPG_Old", "Assists_Old", "Team_Attack_Rating"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t[t["Notes"].isna() & (t["League"] != "Premier League") & (t["Pos"] != "GK") & (t["Season"] > 2016)].copy()


def load_understat_ids():
    """Return {player_match_stats.csv name: Understat ID} from the crosswalk, under both name conventions."""
    cw = pd.read_csv(paths.current_file("understat_fpl_crosswalk.csv", root=DATA), encoding="utf-8-sig")
    ids = {}
    for col in ["PMS_Player_fbref", "PMS_Player_FPL"]:
        for name, uid in zip(cw[col], cw["Player_ID_Understat"]):
            if isinstance(name, str):
                ids.setdefault(name, int(uid))
    return ids


def attach_priors(arr, uplayers, ids=None):
    """Attach each arrival's earlier seasons, the model's inputs.

    An arrival from an Understat league found by ID takes up to N_PRIOR_SEASONS Understat seasons (slot k = 0 is the
    last season); any other takes his manual transfers.csv values in slot 0.

    Args:
        arr: select_arrivals() rows.
        uplayers: load_understat()'s players.
        ids: {player: Understat ID}; None reads load_understat_ids().

    Returns:
        (arr with Understat_ID, Group, position priors and Path, slots): slots holds arrays m (minutes), z (club
        strength), league ("U:<league>" or "M:<league>") and x (npxG and xAG), one row per arrival and one column
        per season.
    """
    ids = load_understat_ids() if ids is None else ids
    arr = arr.copy()
    arr["Understat_ID"] = arr["Player"].map(ids)
    arr["Group"] = arr["League"].map(classify_league)
    pp = load_position_priors(arr["Pos"])
    arr["pos_npxG"] = arr["Pos"].map(lambda p: pp[p]["NPG/90"])
    arr["pos_xAG"] = arr["Pos"].map(lambda p: pp[p]["Assists/90"])
    by_id = {k: g for k, g in uplayers.groupby("Understat_ID")}
    K = N_PRIOR_SEASONS
    n = len(arr)
    m = np.zeros((n, K))
    z = np.zeros((n, K))
    lg = np.full((n, K), "", dtype=object)
    xs = {"npxG": np.zeros((n, K)), "xAG": np.zeros((n, K))}
    path = []
    for i, r in enumerate(arr.itertuples()):
        use_u = False
        if r.League in UNDERSTAT_LEAGUE and r.Understat_ID == r.Understat_ID and int(r.Understat_ID) in by_id:
            g = by_id[int(r.Understat_ID)]
            for k in range(K):
                rows = g[(g["Season"] == r.Season - 1 - k) & (g["Minutes"] > 0)]
                if len(rows):
                    use_u = True
                    m[i, k] = rows["Minutes"].sum()
                    xs["npxG"][i, k] = rows["npxG"].sum()
                    xs["xAG"][i, k] = rows["xA"].sum()
                    # League and strength of the season's main club, the one he played most minutes for.
                    top = rows.sort_values("Minutes").iloc[-1]
                    lg[i, k] = "U:" + top["ULeague"]
                    z[i, k] = float(np.average(rows["z"], weights=rows["Minutes"]))
        if not use_u:
            m[i, :] = 0
            z[i, :] = 0
            lg[i, :] = ""
            xs["npxG"][i, :] = 0
            xs["xAG"][i, :] = 0
            m[i, 0] = r.Min_Old if r.Min_Old == r.Min_Old else 0.0
            lg[i, 0] = "M:" + r.League
            xs["npxG"][i, 0] = r.npxG_Old if r.npxG_Old == r.npxG_Old else (r.NPG_Old if r.NPG_Old == r.NPG_Old else 0.0)
            xs["xAG"][i, 0] = r.xAG_Old if r.xAG_Old == r.xAG_Old else (r.Assists_Old if r.Assists_Old == r.Assists_Old else 0.0)
        path.append("understat" if use_u else "manual")
    arr["Path"] = path
    arr = arr.reset_index(drop=True)
    return arr, {"m": m, "z": z, "league": lg, "x": xs}


# Per target, the pre-match log's (actual per 90, predicted per 90, rating) columns.
LOG_COLS = {"npxG": ("npxg90", "pred_goals_90", "NPG_Rating_Pre"),
            "xAG": ("xag90", "pred_ast_90", "Assist_Rating_Pre")}


def attach_outcomes(arr, pms, log):
    """Attach each arrival's first-season outcomes, summed so the fit never revisits match rows.

    A match's prediction is prior x the row's loop factor (venue x opponent x substitute uplift: pred_90 / rating in
    the log) x minutes / 90, so its squared error is C - 2 x prior x A + prior^2 x B. Columns
    <tag>_<target>_<A|B|C|Y|M|N> hold those sums per arrival, for the tags all (every first-season match), f10 (the
    first 10) and plain (no loop factor).

    Args:
        arr: Arrivals.
        pms: player_match_stats.csv.
        log: A pre-match log (GOAL_MODEL_PREMATCH_LOG).

    Returns:
        arr with First_PL_Season, New (his arrival season is his first in the data) and the sums.
    """
    pms = pms[pms["Minutes"] > 0].copy()
    pms["Season"] = np.where(pms["Data_Source"] == "fbref", 2017 + pms["MatchID"] // 380, pms["Season"])
    first_pl = pms.groupby("Player")["Season"].min()
    arr = arr.copy()
    arr["First_PL_Season"] = arr["Player"].map(first_pl)
    arr["New"] = arr["First_PL_Season"] == arr["Season"]
    key = set(zip(arr["Player"], arr["Season"]))
    sub = log[[k in key for k in zip(log["Player"], log["Season"])]].copy()
    sub["rank"] = sub.groupby(["Player", "Season"]).cumcount()
    stats = {}
    for tag, frame in [("all", sub), ("f10", sub[sub["rank"] < 10]), ("plain", sub)]:
        for t, (act, pred, rating) in LOG_COLS.items():
            y = frame[act] * frame["weight"]
            factor = 1.0 if tag == "plain" else (frame[pred] / frame[rating]).fillna(1.0)
            mm = frame["weight"] * factor
            g = pd.DataFrame({"Player": frame["Player"], "Season": frame["Season"], "A": y * mm,
                              "B": mm ** 2, "C": y ** 2, "Y": y, "M": mm, "N": 1.0})
            agg = g.groupby(["Player", "Season"]).sum()
            for c in ["A", "B", "C", "Y", "M", "N"]:
                stats[f"{tag}_{t}_{c}"] = agg[c]
    out = pd.DataFrame(stats).reset_index()
    return arr.merge(out, on=["Player", "Season"], how="left").fillna(
        {c: 0.0 for c in out.columns if c not in ("Player", "Season")})


def attach_incumbent_priors(arr, log):
    """Attach the incumbent prior: each arrival's first logged pre-match rating in his arrival season."""
    first = log.groupby(["Player", "Season"], sort=False).first().reset_index()
    first = first.rename(columns={"NPG_Rating_Pre": "inc_npxG", "Assist_Rating_Pre": "inc_xAG"})
    return arr.merge(first[["Player", "Season", "inc_npxG", "inc_xAG"]], on=["Player", "Season"], how="left")


def load_birth_dates():
    """Return {player name: birth timestamp} from the cached Sofascore line-ups."""
    dob = {}
    for f in sorted((ROOT / "data" / "raw" / "sofascore" / "matches").glob("*/*.json")):
        p = json.loads(f.read_text(encoding="utf-8")).get("payload") or {}
        for side in ("home", "away"):
            for pl in (p.get(side) or {}).get("players", []):
                q = pl.get("player", {})
                if q.get("dateOfBirthTimestamp") is not None:
                    dob[q["id"]] = q["dateOfBirthTimestamp"]
    s = pd.read_csv(paths.current_file("sofascore_player_match_stats.csv", root=DATA), encoding="utf-8-sig", low_memory=False,
                    usecols=["Player_ID_Sofascore", "Local_Player"]).dropna().drop_duplicates()
    s["dob"] = s["Player_ID_Sofascore"].map(dob)
    return s.dropna(subset=["dob"]).groupby("Local_Player")["dob"].agg(lambda x: x.mode().iloc[0]).to_dict()


def attach_age(arr, dob):
    """Attach Age on 1 August of the arrival season (25 when unknown) and Has_DOB."""
    start = pd.to_datetime(arr["Season"].astype(int).astype(str) + "-08-01").astype("int64") // 10 ** 9
    ts = arr["Player"].map(dob)
    arr = arr.copy()
    arr["Age"] = ((start - ts) / (365.25 * 86400)).fillna(25.0)
    arr["Has_DOB"] = ts.notna()
    return arr


def build_dataset(log_path):
    """Return (arrivals, slots) with outcomes, incumbent priors and ages, for the validation scripts."""
    uplayers, _ = load_understat()
    pms = pd.read_csv(paths.current_file("player_match_stats.csv", root=DATA), encoding="utf-8-sig", low_memory=False)
    log = pd.read_csv(log_path, encoding="utf-8-sig")
    arr = attach_outcomes(select_arrivals(), pms, log)
    arr, slots = attach_priors(arr, uplayers)
    arr = attach_incumbent_priors(arr, log)
    arr = attach_age(arr, load_birth_dates())
    return arr, slots


# Prior model
class PriorModel:
    """The new-player prior for one target (npxG or xAG), on the per-90 rating scale.

        V = sum_k d^k m_k / 90                          (minutes, recency-weighted; k = 0 is the last season)
        X = sum_k d^k f_L(k) e^(beta z_k) x_k           (output, translated to the Premier League)
        prior = (X + b p M0 / 90) / (V + M0 / 90) x (TAR / AVG_NPG_CONCEDED)^gamma x e^(alpha (age - 25))

    p is the position prior, TAR the new team's attack rating and f_L the league's translation factor,
    log f_L = mu_path + u_L: Understat and manual leagues each pool towards their own mean, with a ridge penalty
    lam x sum u_L^2. Manual rows have one season and no club strength. Fitted parameters are in self.p.
    """

    def __init__(self, target, use_strength=True, lam=1.0, use_age=False):
        self.target, self.use_strength, self.lam, self.use_age = target, use_strength, lam, use_age
        self.p = None

    def _unpack(self, theta, leagues):
        p = {"d": 1 / (1 + np.exp(-theta[0])), "beta": theta[1] if self.use_strength else 0.0,
             "b": np.exp(theta[2]), "M0": np.exp(theta[3]), "gamma": theta[4],
             "mu_U": theta[5], "mu_M": theta[6], "alpha": theta[7] if self.use_age else 0.0}
        p["u"] = dict(zip(leagues, theta[8:]))
        return p

    @staticmethod
    def arrays(arr, target):
        """Return the per-arrival inputs as plain arrays, computed once outside the optimiser's loss."""
        return {"pos": arr[f"pos_{target}"].to_numpy(dtype=float),
                "tar": (arr["Team_Attack_Rating"].fillna(AVG_NPG_CONCEDED).to_numpy(dtype=float) / AVG_NPG_CONCEDED),
                "age": arr["Age"].to_numpy(dtype=float) - 25.0 if "Age" in arr else np.zeros(len(arr))}

    @staticmethod
    def predict_with(p, arr, slots, target, pre=None):
        """Return the prior of every arrival under parameters p."""
        pre = PriorModel.arrays(arr, target) if pre is None else pre
        lg = slots["league"]
        if "_codes" not in slots:
            slots["_codes"], inv = np.unique(lg.astype(str), return_inverse=True)
            slots["_inv"] = inv.reshape(lg.shape)
        table = np.array([0.0 if not L else (p["mu_U"] if L.startswith("U:") else p["mu_M"]) + p["u"].get(L, 0.0)
                          for L in slots["_codes"]])
        logf = table[slots["_inv"]]
        w = p["d"] ** np.arange(lg.shape[1])
        V = (slots["m"] / 90.0 * w).sum(1)
        X = (w * np.exp(logf + p["beta"] * slots["z"]) * slots["x"][target]).sum(1)
        return ((X + p["b"] * pre["pos"] * p["M0"] / 90) / (V + p["M0"] / 90) * pre["tar"] ** p["gamma"]
                * np.exp(p.get("alpha", 0.0) * pre["age"]))

    def fit(self, arr, slots, tag="all"):
        """Fit the parameters by minimising the arrivals' squared error (L-BFGS-B, bounded); return self."""
        t = self.target
        leagues = sorted({L for L in slots["league"].ravel() if L})
        A = arr[f"{tag}_{t}_A"].to_numpy()
        B = arr[f"{tag}_{t}_B"].to_numpy()
        scale = max(B.sum(), 1.0) / 1000.0  # keeps the loss O(1) per thousand match-90s
        pre = self.arrays(arr, t)

        def loss(theta):
            p = self._unpack(theta, leagues)
            pr = self.predict_with(p, arr, slots, t, pre)
            return ((B * pr ** 2 - 2 * A * pr).sum() / scale
                    + self.lam * sum(v ** 2 for v in p["u"].values()))

        theta0 = np.r_[0.0, 0.0, 0.0, np.log(500.0), 0.15, np.log(0.7), np.log(0.7), 0.0, np.zeros(len(leagues))]
        bounds = [(-6, 6), (-2, 3), (np.log(0.2), np.log(5)), (np.log(10), np.log(20000)), (-1, 2),
                  (np.log(0.1), np.log(3)), (np.log(0.1), np.log(3)), (-0.3, 0.3)] + [(-2, 2)] * len(leagues)
        res = minimize(loss, theta0, method="L-BFGS-B", bounds=bounds)
        self.p = self._unpack(res.x, leagues)
        self.converged = bool(res.success)
        return self

    def predict(self, arr, slots):
        """Return the prior of every arrival under the fitted parameters."""
        return self.predict_with(self.p, arr, slots, self.target)

    def summary(self):
        """Return the fitted parameters with each league's translation factor."""
        p = self.p
        out = {k: float(p[k]) for k in ["d", "beta", "b", "M0", "gamma", "alpha"]}
        out["f"] = {L: float(np.exp((p["mu_U"] if L.startswith("U:") else p["mu_M"]) + u)) for L, u in p["u"].items()}
        out["f_mean_understat"] = float(np.exp(p["mu_U"]))
        out["f_mean_manual"] = float(np.exp(p["mu_M"]))
        return out


def select_rows(arr, slots, mask):
    """Return the arrivals and slots selected by a boolean mask."""
    mask = np.asarray(mask)
    return arr[mask].reset_index(drop=True), {"m": slots["m"][mask], "z": slots["z"][mask],
                                              "league": slots["league"][mask],
                                              "x": {k: v[mask] for k, v in slots["x"].items()}}


def sse(pred, arr, t, tag="all"):
    """Return each arrival's squared error for predictions `pred`, from attach_outcomes' sums."""
    return arr[f"{tag}_{t}_C"].to_numpy() - 2 * pred * arr[f"{tag}_{t}_A"].to_numpy() + pred ** 2 * arr[f"{tag}_{t}_B"].to_numpy()


LAMBDAS = [0.3, 1.0, 3.0, 10.0, 30.0]


def fit_with_cv(arr, slots, target, use_strength=True, use_age=False):
    """Return a PriorModel fitted with the ridge strength chosen by leave-one-season-out CV.

    The candidates are LAMBDAS; with fewer than two seasons the strength is 3.
    """
    seasons = sorted(arr["Season"].unique())
    best = None
    if len(seasons) >= 2:
        for lam in LAMBDAS:
            tot = 0.0
            for s in seasons:
                tr, trs = select_rows(arr, slots, arr["Season"] != s)
                te, tes = select_rows(arr, slots, arr["Season"] == s)
                mdl = PriorModel(target, use_strength, lam, use_age).fit(tr, trs)
                tot += sse(mdl.predict(te, tes), te, target).sum()
            if best is None or tot < best[1]:
                best = (lam, tot)
    lam = best[0] if best else 3.0
    mdl = PriorModel(target, use_strength, lam, use_age).fit(arr, slots)
    mdl.lam_cv = lam
    return mdl
