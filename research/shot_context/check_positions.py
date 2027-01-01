"""Compare Premier League goals with npxG by match position, on the figures the ratings are built from.

Exploratory. Centre-backs score about 15% fewer goals than their npxG, and the career finishing ratio doesn't correct
it. Prints its results.

    python -X utf8 -m research.shot_context.check_positions
"""
import numpy as np
import pandas as pd

from fpl_model import paths

KEYS = ["Season", "Team", "Opponent", "Venue", "Player"]


def interval(d, rng):
    by = d.groupby("Player")[["NPG", "npxG", "forecast"]].sum().to_numpy()
    draws = rng.multinomial(len(by), np.full(len(by), 1 / len(by)), size=2000) @ by
    total = by.sum(0)
    return [total[0], total[0] / total[1], *np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5]),
            total[0] / total[2], *np.percentile(draws[:, 0] / draws[:, 2], [2.5, 97.5])]


def main():
    pm = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    slots = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    slots = slots.drop_duplicates(KEYS)
    d = pm.merge(slots[[*KEYS, "Position_Resolved"]], on=KEYS, how="left", validate="many_to_one")
    d[["NPG", "npxG"]] = d[["NPG", "npxG"]].fillna(0)
    # The finishing ratio production applies, from each player's earlier seasons only.
    season = d.groupby(["Player", "Season"])[["NPG", "npxG"]].sum().sort_index()
    past = season.groupby("Player").cumsum() - season
    past["finishing"] = (past.NPG + 30) / (past.npxG + 30)
    d = d.join(past["finishing"], on=["Player", "Season"])
    d["forecast"] = d.npxG * d.finishing
    rng = np.random.default_rng(1)
    names = ["goals", "G/npxG", "low", "high", "G/(npxG x finishing)", "low", "high"]
    for era, part in (("2017-24", d[d.Season <= 2024]), ("2025-26", d[d.Season >= 2025]), ("all", d)):
        table = {p: interval(g, rng) for p, g in part.groupby("Position_Resolved") if g.npxG.sum() > 20}
        table["ALL"] = interval(part, rng)
        print(era)
        print(pd.DataFrame(table, index=names).T.round(3).to_string())


if __name__ == "__main__":
    main()
