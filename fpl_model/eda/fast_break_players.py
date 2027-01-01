"""Draw an EDA chart of the share of each player's attacking threat that comes from fast breaks.

Reads predicted_points.csv (for the 50 midfielders and forwards with the most predicted points) and Sofascore's shot
maps and commentary; writes images/fast_breaks/fast_break_share_players.png. On demand, after part 2 and after the last
round's Sofascore pages are imported. It feeds no model.

npxGI here is the xG of a player's own shots plus the xG of the shots he set up, without penalties: Opta's xA can't be
split by type of attack. A share resting on a small total says little.

    python -m fpl_model.eda.fast_break_players
"""
import pandas as pd

from fpl_model import league_rates, paths
from fpl_model.eda import fast_breaks as fb
from fpl_model.fetch import sofascore_set_pieces as sp

PLAYERS, NEXT_GAMEWEEKS, PANELS = 50, 5, 2
OF_KIND, TOTAL = "npxGI of this kind", "npxGI"

PANEL_W, GAP, TOP, ROW_H, BAR_H = 1060, 60, 215, 66, 34
NAME_X, BAR_X, BAR_W = 128, 345, 490     # within a panel, in pixels


def involvements(season):
    """Every non-penalty shot this season twice over: a row for its shooter and a row for whoever set it up."""
    names = sp.local_names(paths.CURRENT)
    rows, unmatched = [], 0
    for event in sorted(sp.cached_events(sp.f.RAW, season)):
        comments = sp.load(sp.feed_path(sp.f.RAW, "comments", season, event))["payload"]["comments"]
        shots = sp.load(sp.feed_path(sp.f.RAW, "shotmap", season, event))["payload"]["shotmap"]
        lineup = sp.load(sp.Path(sp.f.RAW) / "matches" / str(season) / f"{event}.json")["payload"]
        players, pairs = sp.lineup_players(lineup), sp.pair_shots(shots, comments)
        for i, shot in enumerate(shots):
            if shot["situation"] == "penalty":
                continue
            involved = [shot["player"]["id"]]
            assist = sp.ASSIST.search(pairs[i].get("text", "")) if i in pairs else None
            if assist:
                side = "home" if shot["isHome"] else "away"
                assister = sp.match_name(assist.group(1).strip(), {p: v for p, v in players.items() if v[0] == side})
                unmatched += assister is None
                involved += [assister] if assister is not None else []
            rows += [{"Player": names.get((event, str(player))), "xG": shot.get("xg") or 0.0,
                      "Situation": shot["situation"]} for player in involved]
    if unmatched:
        print(f"  [NOTE] {unmatched} assisted shots have no identified assister")
    return pd.DataFrame(rows)


def player_table(shots, predicted, players, chance):
    """The most-predicted midfielders and forwards with their npxGI, in total and from this kind of chance, by share."""
    gameweeks = sorted((c for c in predicted.columns if c.isdigit()), key=int)[:NEXT_GAMEWEEKS]
    chosen = predicted[predicted["Pos"].isin(["M", "F"])].copy()
    chosen["Points"] = chosen[gameweeks].sum(axis=1)
    chosen = chosen.nlargest(PLAYERS, "Points")[["Player", "Team"]]
    names = players[["Web_Name", "Team_Short", "Player"]].set_axis(["Player", "Team", "Full"], axis=1)
    chosen = chosen.merge(names, on=["Player", "Team"], how="left", validate="one_to_one")
    chosen[TOTAL] = chosen["Full"].map(shots.groupby("Player")["xG"].sum()).fillna(0)
    chosen[OF_KIND] = chosen["Full"].map(shots[shots["Situation"].isin(chance.sofascore)].groupby("Player")["xG"].sum()).fillna(0)
    chosen["Share"] = (chosen[OF_KIND] / chosen[TOTAL]).fillna(0)
    return chosen.sort_values(["Share", TOTAL], ascending=[False, False], ignore_index=True), gameweeks


def draw(table, gameweeks, season, chance):
    rows = -(-len(table) // PANELS)
    width = 2 * fb.SHARE_LEFT + PANELS * PANEL_W + (PANELS - 1) * GAP
    bottom = TOP + ROW_H * rows
    page = fb._Page(width, bottom + 40)
    average = table[OF_KIND].sum() / table[TOTAL].sum()
    per_share = BAR_W / table["Share"].max()
    for panel in range(PANELS):
        left = fb.SHARE_LEFT + panel * (PANEL_W + GAP)
        part = table.iloc[panel * rows:(panel + 1) * rows]
        average_x = left + BAR_X + average * per_share
        for i, row in enumerate(part.itertuples()):
            y = TOP + ROW_H * (i + 0.5)
            if i:
                page.box(left, y - ROW_H / 2 - 0.75, PANEL_W, 1.5, fb.ROW_LINE)
            page.words(left + 30, y, str(row.Index + 1), 21, fb.MUTED, ha="right")
            page.shirt(left + 82, y, row.Team)
            page.words(left + NAME_X, y, row.Player, 24, weight=600, ha="left")
            if row.Share:
                page.box(left + BAR_X, y - BAR_H / 2, row.Share * per_share, BAR_H,
                         fb.ABOVE if row.Share > average else fb.BELOW, min(5, row.Share * per_share / 2))
        page.dotted((average_x, average_x), (TOP - 6, TOP + ROW_H * len(part)))
        page.words(average_x, TOP - 24, f"Average {average:.0%}", 20, fb.MUTED, 600)
        page.words(left + PANEL_W, TOP - 24, f"npxGI on {chance.short} / total", 20, fb.MUTED, 600, ha="right")
        for i, values in enumerate(part[["Share", OF_KIND, TOTAL]].itertuples(index=False)):
            y = TOP + ROW_H * (i + 0.5)     # after the average line, which the white box interrupts
            share, of_kind, total = values
            page.words(left + BAR_X + share * per_share + 10, y, f"{share:.0%}", 24, weight=700, ha="left",
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
            page.words(left + PANEL_W, y, f"{of_kind:.1f} / {total:.1f}", 21, fb.MUTED, ha="right")
    page.words(fb.SHARE_LEFT, 62, f"Share of npxGI from {chance.title} {season}/{str(season + 1)[-2:]}", 46, fb.INK, 700,
               ha="left")
    page.words(fb.SHARE_LEFT, 118, f"Top {len(table)} midfielders and forwards by predicted points, "
               f"GW{gameweeks[0]}–{gameweeks[-1]}", 25, fb.MUTED, ha="left")
    page.save(fb.IMAGES / chance.folder / f"{chance.file_stem}_share_players.png", len(table), "players")


def main(chance=fb.FAST_BREAKS):
    season = league_rates.current_season()
    predicted = pd.read_csv(paths.current_file("predicted_points.csv"), encoding="utf-8-sig")
    players = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    table, gameweeks = player_table(involvements(season), predicted, players, chance)
    missing = table.loc[table["Full"].isna() | (table[TOTAL] == 0), "Player"].tolist()
    if missing:
        print(f"  [WARN] no shots or assists found for {', '.join(missing)}")
    draw(table, gameweeks, season, chance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
