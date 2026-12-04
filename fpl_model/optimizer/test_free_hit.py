"""Free Hit solver: squad rules hold and the obvious picks are made (synthetic players, no data needed)."""

import pandas as pd

from fpl_model.optimizer.free_hit import formation, solve_free_hit
from fpl_model.optimizer.squad_rules import MAX_PER_TEAM, SQUAD


def _pool():
    rows = []
    for pos, n in {"G": 6, "D": 12, "M": 12, "F": 8}.items():
        for i in range(n):
            rows.append({"Player": f"{pos}{i}", "Pos": pos, "Team": f"T{i % 6}",
                         "Price": 4.0 + i * 0.5, "Points": 2.0 + i * 0.3})
    return pd.DataFrame(rows)


def test_squad_rules_hold():
    squad = solve_free_hit(_pool())
    assert len(squad) == 15
    assert squad["Pos"].value_counts().to_dict() == SQUAD
    assert squad["Team"].value_counts().max() <= MAX_PER_TEAM
    assert squad["Price"].sum() <= 100.0 + 1e-9
    assert (squad["Role"] != "bench").sum() == 11
    assert (squad["Role"] == "captain").sum() == 1
    d, m, f = (int(x) for x in formation(squad).split("-"))
    assert d >= 3 and m >= 2 and f >= 1 and d + m + f == 10
    bench = squad[squad["Role"] == "bench"].sort_values("Bench_Order")
    assert bench["Bench_Order"].tolist() == [0, 1, 2, 3] and bench.iloc[0]["Pos"] == "G"


def test_captain_is_best_starter_and_budget_binds():
    pool = _pool()
    pool.loc[pool["Player"] == "M3", ["Points", "Price"]] = [20.0, 5.0]
    squad = solve_free_hit(pool)
    assert squad.loc[squad["Role"] == "captain", "Player"].item() == "M3"
    cheap = solve_free_hit(pool, budget=75.0)
    assert cheap["Price"].sum() <= 75.0 + 1e-9
    assert cheap.loc[cheap["Role"] != "bench", "Score"].sum() <= squad.loc[squad["Role"] != "bench", "Score"].sum()
