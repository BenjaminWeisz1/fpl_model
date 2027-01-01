"""Draw EDA charts of fast breaks by team this season, for defences and for attacks.

Reads the FotMob shots and writes four charts to images/fast_breaks/: fast-break xG against non-penalty xG per match,
and teams ranked by the share of their xG from fast breaks, each for conceded and created. On demand, after part 1.

A fast break is a shot Opta tags with the situation "FastBreak"; penalties and own goals are left out. Fast-break xG is
part of non-penalty xG, so the two axes are not independent. The charts show what has happened, not a stable trait:
random halves of a team's matches barely agree. They feed no model.

set_pieces.py draws the same charts for set pieces by passing another Chance to main.

    python -m fpl_model.eda.fast_breaks
"""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox

from fpl_model import league_rates, paths, squad_pitch

IMAGES = paths.ROOT / "images"
NPXG, CHANCE_XG = "npxG", "Chance xG"
SIDES = {"conceded": "Opponent", "created": "Team"}  # the shots' column naming the team a chart is about


@dataclass(frozen=True)
class Chance:
    """A way of creating chances, with its names in the charts and its situations in the two shot sources."""
    title: str          # "Fast Breaks"
    short: str          # "break", heading the player chart's figures
    xg_label: str       # "Fast-break xG"
    phrase: str         # "on the break", in the quarters' notes
    folder: str         # under images/
    file_stem: str      # "fast_break", starting every file name
    fotmob: tuple
    sofascore: tuple
    y_step: float       # between the scatter's horizontal grid lines


FAST_BREAKS = Chance("Fast Breaks", "break", "Fast-break xG", "on the break", "fast_breaks", "fast_break",
                     ("FastBreak",), ("fast-break",), 0.05)

# Page and plot area in pixels, y down (the shirts are drawn in page pixels).
PAGE_W, PAGE_H = 1960, 1400
LEFT, TOP, RIGHT, BOTTOM = 130, 130, 1910, 1270
PAD_X, PAD_Y = 110, 125      # space between the plot's edge and the outermost shirts
INK, MUTED, LINE = "#1b2333", "#6b7385", "#8b93a5"
GOOD, MIXED, WEAK = ("#e6f4ea", "#2f7d4a"), ("#f6f4ee", "#8a7a4d"), ("#fbe9e7", "#b5433a")
QUARTERS = {  # (good overall, good at this kind of chance): (tint and text colour, note)
    (True, True): (GOOD, "Good overall and"), (True, False): (MIXED, "Good overall, weak"),
    (False, True): (MIXED, "Weak overall, good"), (False, False): (WEAK, "Weak overall and")}
SHIRT_BOX_H = squad_pitch.SHIRT_W * 60 / 64
LABEL_ROUNDS = 3

# Share charts: one row per team, the bars starting at BAR_LEFT and the longest ending at BAR_RIGHT.
SHARE_W, SHARE_TOP, ROW_H, BAR_H = 1400, 175, 66, 38
SHARE_LEFT, BAR_LEFT, BAR_RIGHT = 50, 400, 1260
ABOVE, BELOW, ROW_LINE = "#3b62a8", "#a9bcdf", "#edeff3"


class _Page(squad_pitch._Canvas):
    """squad_pitch's canvas at this chart's size."""

    def __init__(self, width=PAGE_W, height=PAGE_H):
        self.fig, self.ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.set_axis_off()
        self.layer = 0

    def words(self, x, y, text, size, colour=INK, weight="normal", ha="center", va="center", **style):
        self.layer += 1
        return self.ax.text(x, y, text, fontsize=size * 0.72, color=colour, fontweight=weight, ha=ha, va=va,
                            family=squad_pitch.FONTS, zorder=self.layer, **style)

    def shirt(self, x, y, club):
        """The club's shirt centred on (x, y)."""
        squad_pitch._shirt(self, x - squad_pitch.SHIRT_W / 2, y - SHIRT_BOX_H / 2, club, "M")

    def dotted(self, xs, ys):
        self.layer += 1
        self.ax.plot(xs, ys, color=LINE, lw=2, ls=(0, (1, 2.2)), dash_capstyle="round", zorder=self.layer)

    def save(self, path, count, what="teams"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=130, facecolor="white")
        plt.close(self.fig)
        print(f"  Saved {path.relative_to(paths.ROOT).as_posix()}  ({count} {what})")


def team_table(shots, season, side, chance):
    """One row per team: non-penalty xG and the chance's xG per match, conceded or created."""
    season_shots = shots[shots["Season"] == season]
    appearances = pd.concat([season_shots[["MatchID_FotMob", column]].set_axis(["Match", "Team"], axis=1)
                             for column in SIDES.values()])
    matches = appearances.drop_duplicates().groupby("Team").size()
    kept = season_shots[(season_shots["Situation"] != "Penalty") & ~season_shots["Own_Goal"].astype(bool)]
    of_kind = kept[kept["Situation"].isin(chance.fotmob)]
    return pd.DataFrame({NPXG: kept.groupby(SIDES[side])["xG"].sum() / matches,
                         CHANCE_XG: of_kind.groupby(SIDES[side])["xG"].sum().reindex(matches.index).fillna(0) / matches})


def scale(values, start, end):
    """Function from a value to its pixel, the lowest value landing on *start* and the highest on *end*."""
    low, high = values.min(), values.max()
    return lambda v: start + (v - low) / (high - low) * (end - start)


def ticks(to_pixel, step, first, last):
    """Multiples of *step* whose pixels fall between *first* and *last*."""
    marks = np.arange(0, 5, step)
    return [(v, to_pixel(v)) for v in marks if min(first, last) < to_pixel(v) < max(first, last)]


def place_names(page, spots, average_x, average_y, blocked):
    """Write each team's name beside its shirt, on the side where it covers least: shirts, names and notes, the
    plot's edge, and then the average lines."""
    w, h = squad_pitch.SHIRT_W / 2 + 7, SHIRT_BOX_H / 2 + 4
    sides = [((0, h), "center", "top"), ((w, 0), "left", "center"), ((0, -h), "center", "bottom"),
             ((-w, 0), "right", "center"), ((12, -h - 14), "center", "bottom"),
             # Fallbacks for crowded spots: lined up with the shirt's edge, or a little further below it.
             ((w - 7, h), "right", "top"), ((7 - w, h), "left", "top"), ((0, h + 16), "center", "top")]
    page.fig.canvas.draw()
    renderer = page.fig.canvas.get_renderer()
    to_page = page.ax.transData.inverted()
    shirts = {team: Bbox.from_bounds(x - w + 7, y - h + 4, 2 * w - 14, 2 * h - 8) for team, (x, y) in spots.items()}
    placed = {}  # team -> (cost, label, box)
    for team in list(spots) * LABEL_ROUNDS:  # later rounds move names away from ones placed after them
        if team in placed:
            placed.pop(team)[1].remove()
        others = [*blocked, *(box for _cost, _label, box in placed.values()),
                  *(box for other, box in shirts.items() if other != team)]
        best = None
        for (dx, dy), ha, va in sides:
            x, y = spots[team]
            label = page.words(x + dx, y + dy, team, 23, weight=600, ha=ha, va=va)
            corners = to_page.transform(label.get_window_extent(renderer).get_points())
            box = Bbox([corners.min(axis=0), corners.max(axis=0)]).expanded(1, 0.75)  # without the line spacing
            cost = sum(box.overlaps(other) for other in others)
            cost += box.x0 < LEFT or box.x1 > RIGHT or box.y0 < TOP or box.y1 > BOTTOM
            cost += 0.4 * ((box.x0 < average_x < box.x1) + (box.y0 - 6 < average_y < box.y1 + 6))
            if best is None or cost < best[0]:
                if best:
                    best[1].remove()
                best = (cost, label, box)
            else:
                label.remove()
        placed[team] = best
    for team, (cost, _label, _box) in placed.items():
        if cost >= 1:
            print(f"  [WARN] {team}'s name overlaps something")


def draw(teams, short_names, season, side, chance):
    more_is_good = side == "created"
    page = _Page()
    to_x = scale(teams[NPXG], LEFT + PAD_X, RIGHT - PAD_X)
    to_y = scale(teams[CHANCE_XG], BOTTOM - PAD_Y, TOP + PAD_Y)
    average_x, average_y = to_x(teams[NPXG].mean()), to_y(teams[CHANCE_XG].mean())

    for (good, good_kind), ((tint, _ink), _note) in QUARTERS.items():
        x0, x1 = (average_x, RIGHT) if good == more_is_good else (LEFT, average_x)
        y0, y1 = (TOP, average_y) if good_kind == more_is_good else (average_y, BOTTOM)
        page.box(x0, y0, x1 - x0, y1 - y0, tint)
    for value, x in ticks(to_x, 0.2, LEFT, RIGHT):
        page.box(x - 0.75, TOP, 1.5, BOTTOM - TOP, "white")
        page.words(x, BOTTOM + 26, f"{value:.1f}", 20, MUTED)
    for value, y in ticks(to_y, chance.y_step, BOTTOM, TOP):
        page.box(LEFT, y - 0.75, RIGHT - LEFT, 1.5, "white")
        page.words(LEFT - 14, y, f"{value:.2f}", 20, MUTED, ha="right")
    page.dotted((average_x, average_x), (TOP, BOTTOM))
    page.dotted((LEFT, RIGHT), (average_y, average_y))

    blocked = []
    for (good, good_kind), ((_tint, ink), note) in QUARTERS.items():
        right, top = good == more_is_good, good_kind == more_is_good
        x, y = (RIGHT - 20 if right else LEFT + 20), (TOP + 30 if top else BOTTOM - 30)
        page.words(x, y, f"{note} {chance.phrase}", 22, ink, 600, ha="right" if right else "left")
        blocked.append(Bbox.from_extents(x - 360 * right, y - 16, x + 360 * (not right), y + 16))

    spots = {team: (to_x(row[NPXG]), to_y(row[CHANCE_XG])) for team, row in teams.iterrows()}
    for team, (x, y) in spots.items():
        page.shirt(x, y, short_names[team])
    place_names(page, spots, average_x, average_y, blocked)

    page.words(LEFT, 66, f"{chance.title} {side.title()} {season}/{str(season + 1)[-2:]}", 46, INK, 700, ha="left")
    page.words((LEFT + RIGHT) / 2, BOTTOM + 80, f"{NPXG} {side} per match", 25, INK, 600)
    page.words(32, (TOP + BOTTOM) / 2, f"{chance.xg_label} {side} per match", 25, INK, 600, rotation=90)
    page.save(IMAGES / chance.folder / f"{chance.file_stem}s_{side}.png", len(teams))


def draw_shares(teams, short_names, season, side, chance):
    """Rank the teams by the chance's xG as a share of their non-penalty xG, highest first."""
    shares = (teams[CHANCE_XG] / teams[NPXG]).sort_values(ascending=False)
    league = teams[CHANCE_XG].sum() / teams[NPXG].sum()
    bottom = SHARE_TOP + ROW_H * len(shares)
    page = _Page(SHARE_W, bottom + 40)
    per_share = (BAR_RIGHT - BAR_LEFT) / shares.max()
    average_x = BAR_LEFT + league * per_share
    for i, (team, share) in enumerate(shares.items()):
        y = SHARE_TOP + ROW_H * (i + 0.5)
        if i:
            page.box(SHARE_LEFT, y - ROW_H / 2 - 0.75, SHARE_W - 2 * SHARE_LEFT, 1.5, ROW_LINE)
        page.words(SHARE_LEFT + 30, y, str(i + 1), 21, MUTED, ha="right")
        page.shirt(SHARE_LEFT + 82, y, short_names[team])
        page.words(SHARE_LEFT + 128, y, team, 24, weight=600, ha="left")
        page.box(BAR_LEFT, y - BAR_H / 2, share * per_share, BAR_H, ABOVE if share > league else BELOW, 5)
    page.dotted((average_x, average_x), (SHARE_TOP - 6, bottom))
    for i, share in enumerate(shares):  # after the average line, which the white box interrupts
        page.words(BAR_LEFT + share * per_share + 12, SHARE_TOP + ROW_H * (i + 0.5), f"{share:.0%}", 24, weight=700,
                   ha="left", bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5})
    page.words(average_x, SHARE_TOP - 24, f"Average {league:.0%}", 20, MUTED, 600)
    page.words(SHARE_LEFT, 66, f"Share of npxG {side.title()} from {chance.title} {season}/{str(season + 1)[-2:]}", 42,
               INK, 700, ha="left")
    page.save(IMAGES / chance.folder / f"{chance.file_stem}_share_{side}.png", len(shares))


def main(chance=FAST_BREAKS):
    season = league_rates.current_season()
    shots = pd.read_csv(paths.current_file("fotmob_shots.csv"), encoding="utf-8-sig")
    players = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    short_names = players.drop_duplicates("Team").set_index("Team")["Team_Short"]
    for side in SIDES:
        teams = team_table(shots, season, side, chance)
        draw(teams, short_names, season, side, chance)
        draw_shares(teams, short_names, season, side, chance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
