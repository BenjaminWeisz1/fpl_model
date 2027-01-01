"""Draw EDA charts of where the best attackers' chances come from: open play, set pieces or fast breaks.

Takes the 30 players with the most predicted goals + assists over the next six gameweeks (predicted_components.csv) and
their shots this season (Sofascore); writes npxgi_by_chance_type.png (per 90 minutes) and npxgi_share_by_chance_type.png
(shares) to images/player_ratings/. On demand, after part 2 and after the last round's Sofascore pages are imported.
They feed no model.

npxGI is counted as in fast_break_players.py, and open play is everything that is neither a set piece nor a fast break.
Nothing is shrunk or adjusted for opponents, so figures from few minutes say little.

    python -m fpl_model.eda.chance_types
"""
import pandas as pd

from fpl_model import league_rates, paths
from fpl_model.eda import fast_breaks as fb
from fpl_model.eda.fast_break_players import involvements
from fpl_model.eda.set_pieces import SET_PIECES

PLAYERS, NEXT_GAMEWEEKS = 30, 6
OPEN_PLAY, SET_PIECE, FAST_BREAK = "Open play", "Set pieces", "Fast breaks"
COLOURS = {OPEN_PLAY: ("#3b62a8", "white"), SET_PIECE: ("#e08a2e", fb.INK), FAST_BREAK: ("#2a9d8f", fb.INK)}

WIDTH, LEFT, TOP, ROW_H, BAR_H = 1520, 50, 235, 62, 38
NAME_X, BAR_X, BAR_W = 178, 420, 960
SEGMENT_GAP, LABEL_MIN_W = 3, 50     # white between segments; segments narrower than this go without a figure
BAR_SHARE_W = WIDTH - LEFT - BAR_X + SEGMENT_GAP     # a full bar ends level with the row lines


def chance_type(situation):
    """The chart's category for one of Sofascore's shot situations."""
    if situation in SET_PIECES.sofascore:
        return SET_PIECE
    return FAST_BREAK if situation in fb.FAST_BREAKS.sofascore else OPEN_PLAY


def player_table(shots, components, minutes, players):
    """The players with the most predicted goals + assists, with their npxGI per 90 by type of chance."""
    gameweeks = sorted(components["Round"].unique())[:NEXT_GAMEWEEKS]
    ahead = components[components["Round"].isin(gameweeks)]
    predicted = ((ahead["Goals"] + ahead["Assists"]) * ahead["Likelihood"]).groupby(
        [ahead["Player"], ahead["Team"]]).sum().nlargest(PLAYERS)
    names = players[["Web_Name", "Team_Short", "Player"]].set_axis(["Player", "Team", "Full"], axis=1)
    chosen = predicted.rename("Predicted").reset_index().merge(names, on=["Player", "Team"], how="left",
                                                               validate="one_to_one")
    chosen["Minutes"] = chosen["Full"].map(minutes).fillna(0)
    npxgi = shots.assign(Type=shots["Situation"].map(chance_type)).pivot_table(
        index="Player", columns="Type", values="xG", aggfunc="sum", fill_value=0)
    for kind in COLOURS:
        chosen[kind] = chosen["Full"].map(npxgi[kind]).fillna(0) * 90 / chosen["Minutes"].where(chosen["Minutes"] > 0)
    chosen["npxGI/90"] = chosen[list(COLOURS)].sum(axis=1)
    return chosen.sort_values("npxGI/90", ascending=False, ignore_index=True), gameweeks


def draw(table, gameweeks, season, share=False):
    """Stacked bars of npxGI per 90 by type of chance or, with *share*, of each type's share of it."""
    if share:
        table = table.assign(**{kind: table[kind] / table["npxGI/90"] for kind in COLOURS})
        table = table.sort_values(OPEN_PLAY, ascending=False, ignore_index=True)
    page = fb._Page(WIDTH, TOP + ROW_H * len(table) + 40)
    per_unit = BAR_SHARE_W if share else BAR_W / table["npxGI/90"].max()
    for i, row in enumerate(table.to_dict("records")):
        y = TOP + ROW_H * (i + 0.5)
        if i:
            page.box(LEFT, y - ROW_H / 2 - 0.75, WIDTH - 2 * LEFT, 1.5, fb.ROW_LINE)
        page.words(LEFT + 30, y, str(i + 1), 21, fb.MUTED, ha="right")
        page.shirt(LEFT + 82, y, row["Team"])
        page.words(NAME_X, y, row["Player"], 24, weight=600, ha="left")
        x = BAR_X
        for kind, (colour, ink) in COLOURS.items():
            width = row[kind] * per_unit
            if width > SEGMENT_GAP:
                page.box(x, y - BAR_H / 2, width - SEGMENT_GAP, BAR_H, colour)
            if width >= LABEL_MIN_W:
                page.words(x + (width - SEGMENT_GAP) / 2, y, f"{row[kind]:.0%}" if share else f"{row[kind]:.2f}", 19, ink, 600)
            x += width
        if not share:
            page.words(x + 10, y, f"{row['npxGI/90']:.2f}", 24, weight=700, ha="left")
    for kind, x in zip(COLOURS, (BAR_X, BAR_X + 185, BAR_X + 380)):
        page.box(x, TOP - 46, 24, 24, COLOURS[kind][0], 4)
        page.words(x + 34, TOP - 34, kind, 22, weight=600, ha="left")
    title = "Share of npxGI" if share else "npxGI per 90"
    page.words(LEFT, 62, f"{title} by Type of Chance {season}/{str(season + 1)[-2:]}", 46, fb.INK, 700, ha="left")
    page.words(LEFT, 118, f"Top {len(table)} players by predicted goals + assists, GW{gameweeks[0]}–{gameweeks[-1]}", 25,
               fb.MUTED, ha="left")
    name = "npxgi_share_by_chance_type.png" if share else "npxgi_by_chance_type.png"
    page.save(fb.IMAGES / "player_ratings" / name, len(table), "players")


def main():
    season = league_rates.current_season()
    components = pd.read_csv(paths.current_file("predicted_components.csv"), encoding="utf-8-sig")
    players = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    stats = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    minutes = stats[stats["Season"] == season].groupby("Player")["Minutes"].sum()
    table, gameweeks = player_table(involvements(season), components, minutes, players)
    missing = table.loc[table["Full"].isna() | ~(table["npxGI/90"] > 0), "Player"].tolist()
    if missing:
        print(f"  [WARN] no shots, assists or minutes found for {', '.join(missing)}")
    draw(table, gameweeks, season)
    draw(table, gameweeks, season, share=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
