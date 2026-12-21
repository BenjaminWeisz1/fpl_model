"""Draw three fixture tickers for the next 8 gameweeks to images/fdr/:

    fixture_ticker_overall.png  (Overall) expected goals scored + clean-sheet chance
    fixture_ticker_attack.png   (Attack)  expected goals scored: the opponent's defence, for attackers
    fixture_ticker_defense.png  (Defense) clean-sheet chance: the opponent's attack, for defenders and keepers

Each run overwrites the three files, as the other weekly image folders do; the gameweeks are in each title.

    python -u -X utf8 -m fpl_model.optimizer.fixture_ticker

The gameweek comes from FPL, so it needs no edits week to week. Each of the 40 possible fixtures (20 opponents, home or
away) gets an average team's expected goals for and against in it, from team_ratings_current.csv and the same formula
as predict_fixture_goals.py, penalties included (league_rates.penalty_rates). The clean-sheet chance is
exp(-goals against), as the points model's. Every measure is a good thing that is never negative, so a second fixture
in a gameweek always adds to it, whatever the opponent: in FPL a double beats a single (user decision 2026-12-21,
replacing goal difference and goals conceded). Each ticker's 40 values are grouped into six bands by k-means, which
puts the breaks where the natural gaps are, and each ticker has its own team order. Fixtures come live from FPL, so
moved games, blanks and doubles show as they stand.

Each fixture counts at its likelihood from fixture_slate.csv (FPL Review's chance it is played that gameweek), and a
possible match FPL Review lists in another gameweek is added there: its cell is split, the possible match on the right
with its chance under it (user decision 2026-12-21, §318). Without a slate for these gameweeks every fixture counts 1.

Teams are sorted easiest run first, by total difficulty with each week's fixtures weighted 0.85 ^ (weeks ahead) and by
their likelihood: a blank adds nothing and a double counts both games. data/optimizer/GW<nn>/fixture_difficulty.csv
holds the 40 values of each. A part-2 stage, after the fixture slate.
"""
import json
import os

import matplotlib

from fpl_model import paths

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")  # joblib otherwise warns: Windows 11 has no wmic
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

_ROOT = paths.ROOT
_DATA = paths.CURRENT
_IMAGES = paths.IMAGES / "fdr"

import numpy as np  # noqa: E402

from fpl_model.league_rates import penalty_rates  # noqa: E402
from fpl_model.team_ratings.predict_fixture_goals import HOME_ADVANTAGE, LEAGUE_MEAN_NPG  # noqa: E402

BASE_URL = "https://fantasy.premierleague.com/api"
WEEKS = 8
LAST_GW = 38
DECAY = 0.85
BANDS = 6
KMEANS_RESTARTS = 50
KMEANS_SEED = 42

BACKGROUND = "#0b1622"
TEXT = "#d8e4ee"
MUTED = "#7f95a8"
CELL_TEXT = "#0b1622"
DARK_BAND_TEXT = "#ffffff"
DARK_BAND = 1
BLANK = "#1a2a3a"
TICKERS = (  # (title suffix, score column, file suffix); every score is higher = easier, and never negative
    ("Overall", "Goals_Plus_CS", "_overall"),
    ("Attack", "Goals_For", "_attack"),
    ("Defense", "CS_Chance", "_defense"),
)
BAND_COLOURS = {1: "#15894f", 2: "#54c078", 3: "#b4e3a0", 4: "#f2e394", 5: "#f5a35c", 6: "#e0483e"}

TEAM_WIDTH = 0.7  # inches, as are the next three
CELL_WIDTH = 1.15
CELL_HEIGHT = 0.36
HEADER_HEIGHT = 0.75
CELL_GAP = 0.012
DPI = 200


def fetch(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def build_difficulty(codes):
    """One row per (Opponent, Venue); Venue is where the team facing that opponent plays."""
    ratings = pd.read_csv(paths.current_file("team_ratings_current.csv", root=_DATA), encoding="utf-8-sig").set_index("Team")
    current = pd.read_csv(paths.current_file("players_current.csv", root=_DATA), encoding="utf-8-sig")
    code_of = current.drop_duplicates("Team").set_index("Team")["Team_Short"]
    ratings["Code"] = ratings.index.map(code_of)
    ratings = ratings[ratings["Code"].isin(codes)]
    assert set(ratings["Code"]) == set(codes), set(codes) - set(ratings["Code"])

    attack, defence = ratings["Attack_Rating"].mean(), ratings["Defense_Rating"].mean()
    attempts_per_goal, conversion = penalty_rates()
    with_penalties = 1 + attempts_per_goal * conversion
    rows = []
    for row in ratings.itertuples():
        for venue, own, theirs in (("H", HOME_ADVANTAGE, 2 - HOME_ADVANTAGE), ("A", 2 - HOME_ADVANTAGE, HOME_ADVANTAGE)):
            scored = attack * (row.Defense_Rating / LEAGUE_MEAN_NPG) * own * with_penalties
            conceded = row.Attack_Rating * (defence / LEAGUE_MEAN_NPG) * theirs * with_penalties
            rows.append({"Opponent": row.Code, "Venue": venue, "Goals_For": scored, "Goals_Against": conceded})
    table = pd.DataFrame(rows)
    assert len(table) == 2 * len(codes)
    table["CS_Chance"] = np.exp(-table["Goals_Against"])
    table["Goals_Plus_CS"] = table["Goals_For"] + table["CS_Chance"]
    for _, column, _ in TICKERS:
        model = KMeans(BANDS, n_init=KMEANS_RESTARTS, random_state=KMEANS_SEED).fit(table[[column]])
        easiest_first = model.cluster_centers_.ravel().argsort()[::-1]  # k-means numbers its clusters arbitrarily
        table[f"Band_{column}"] = pd.Series(model.labels_).map({c: b for b, c in enumerate(easiest_first, start=1)})
    return table.sort_values("Goals_Plus_CS", ascending=False).reset_index(drop=True)


def add_likelihoods(grid, slate, code_of, gws):
    """Turn each grid entry (opponent, venue) into (opponent, venue, likelihood) and add possible matches.

    Args:
        grid: {(team code, gameweek): [(opponent, venue), ...]} from FPL's live fixtures.
        slate: fixture_slate.csv, or None.
        code_of: {team name: short code}.
        gws: the gameweeks drawn.

    Returns:
        The grid with likelihoods: FPL's fixtures take the slate's likelihood for the same round, home and away side
        (1 if the slate has no such row), and unscheduled slate rows in these gameweeks are added after them.
    """
    chance, possible = {}, []
    if slate is not None:
        for r in slate[slate["Round"].isin(gws)].itertuples():
            home, away = code_of[r.Home], code_of[r.Away]
            chance[r.Round, home, away] = float(r.Likelihood)
            if not r.Scheduled:
                possible.append((r.Round, home, away, float(r.Likelihood)))
    out = {}
    for (team, gw), games in grid.items():
        out[team, gw] = [(o, v, chance.get((gw, team, o) if v == "H" else (gw, o, team), 1.0)) for o, v in games]
    for gw, home, away, likelihood in possible:
        if (away, "H") not in grid[home, gw]:  # FPL may have scheduled it since the slate was built.
            out[home, gw].append((away, "H", likelihood))
            out[away, gw].append((home, "A", likelihood))
    return out


def load_slate(gws):
    """fixture_slate.csv if it covers the gameweeks drawn, else None (every fixture then counts 1)."""
    path = paths.current_file("fixture_slate.csv", root=_DATA)
    if not path.exists():
        return None
    slate = pd.read_csv(path, encoding="utf-8-sig")
    return slate if set(gws) <= set(slate["Round"]) else None


def draw(path, title, gws, teams, grid, lookup, band_column):
    """Axes are in inches from the top left, so cells keep their size whatever the number of gameweeks.

    A cell holding a match below certain is split: each match its own colour, a possible one with its chance under
    it. Otherwise a double shares one cell in its easier game's colour.
    """
    width = TEAM_WIDTH + CELL_WIDTH * len(gws) + 0.15
    height = HEADER_HEIGHT + CELL_HEIGHT * len(teams) + 0.15
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(width, height), facecolor=BACKGROUND)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    ax.text(TEAM_WIDTH, 0.27, title, color=TEXT, fontsize=15, fontweight="bold", va="center")
    for col, gw in enumerate(gws):
        ax.text(TEAM_WIDTH + CELL_WIDTH * (col + 0.5), HEADER_HEIGHT - 0.14, f"GW{gw}", color=MUTED, fontsize=10.5, fontweight="bold", ha="center", va="center")

    for row, team in enumerate(teams):
        top = HEADER_HEIGHT + CELL_HEIGHT * row
        ax.text(TEAM_WIDTH - 0.1, top + CELL_HEIGHT / 2, team, color=TEXT, fontsize=11, fontweight="bold", ha="right", va="center")
        for col, gw in enumerate(gws):
            games = grid[team, gw]
            left = TEAM_WIDTH + CELL_WIDTH * col
            parts = [[g] for g in games] if any(likelihood < 1 for _, _, likelihood in games) else [games]
            part_width = CELL_WIDTH / len(parts)
            for k, part in enumerate(parts):
                band = min((getattr(lookup[o, v], band_column) for o, v, _ in part), default=None)  # a double takes its easier game's colour
                colour = BAND_COLOURS.get(band, BLANK)
                ink = DARK_BAND_TEXT if band == DARK_BAND else CELL_TEXT if part else MUTED
                x0 = left + part_width * k
                ax.add_patch(FancyBboxPatch(
                    (x0 + CELL_GAP, top + CELL_GAP), part_width - 2 * CELL_GAP, CELL_HEIGHT - 2 * CELL_GAP,
                    boxstyle="round,pad=0,rounding_size=0.03", facecolor=colour, edgecolor="none",
                ))
                label = "  ".join(f"{opponent} ({venue})" for opponent, venue, _ in part) or "-"
                small = len(games) >= 2
                centre = x0 + part_width / 2
                if len(part) == 1 and part[0][2] < 1:
                    ax.text(centre, top + CELL_HEIGHT * 0.38, label, color=ink, fontsize=7.5 if small else 9.5,
                            fontweight="bold", ha="center", va="center")
                    ax.text(centre, top + CELL_HEIGHT * 0.76, f"{round(100 * part[0][2])}%", color=ink, fontsize=6,
                            ha="center", va="center")
                else:
                    ax.text(centre, top + CELL_HEIGHT / 2, label, color=ink, fontsize=7.5 if small else 10.5,
                            fontweight="bold", ha="center", va="center")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=BACKGROUND)
    plt.close(fig)


def main():
    fpl = fetch(f"{BASE_URL}/bootstrap-static/")
    fixtures = fetch(f"{BASE_URL}/fixtures/")
    next_gw = next(e["id"] for e in fpl["events"] if e["is_next"])
    gws = list(range(next_gw, min(next_gw + WEEKS, LAST_GW + 1)))
    code = {t["id"]: t["short_name"] for t in fpl["teams"]}

    difficulty = build_difficulty(sorted(code.values()))
    lookup = {(r.Opponent, r.Venue): r for r in difficulty.itertuples()}

    grid = {(c, gw): [] for c in code.values() for gw in gws}
    for f in fixtures:
        if f["event"] in gws:
            home, away = code[f["team_h"]], code[f["team_a"]]
            grid[home, f["event"]].append((away, "H"))
            grid[away, f["event"]].append((home, "A"))

    current = pd.read_csv(paths.current_file("players_current.csv", root=_DATA), encoding="utf-8-sig")
    grid = add_likelihoods(grid, load_slate(gws), dict(zip(current["Team"], current["Team_Short"])), gws)

    def run_score(team, column):
        return sum(DECAY ** (gw - next_gw) * likelihood * getattr(lookup[o, v], column)
                   for gw in gws for o, v, likelihood in grid[team, gw])

    orders, written = {}, []
    for name, column, suffix in TICKERS:
        teams = sorted(code.values(), key=lambda t: run_score(t, column), reverse=True)
        path = _IMAGES / f"fixture_ticker{suffix}.png"
        draw(path, f"Fixture ticker GW{gws[0]}-{gws[-1]} ({name})", gws, teams, grid, lookup, f"Band_{column}")
        orders[name] = ", ".join(f"{t} {run_score(t, column):+.2f}" for t in teams)
        written.append(path)

    out_dir = _ROOT / "data" / "optimizer" / f"GW{next_gw:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    difficulty.to_csv(out_dir / "fixture_difficulty.csv", index=False, encoding="utf-8")
    counts = {gw: round(sum(g[2] for c in code.values() for g in grid[c, gw]) / 2, 2) for gw in gws}
    print(json.dumps({"fixtures_per_gw": counts}))  # likelihood-weighted
    for name, order in orders.items():
        print(f"{name}: {order}")
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
