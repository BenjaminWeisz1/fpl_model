"""Tests for the team-linked goal and assist ratings, on made-up matches."""
import numpy as np
import pandas as pd
import pytest

from fpl_model.player_ratings import team_linked_ratings as tl

BETA = {"n": .7, "x": .8}


def matches(n_rounds=70):
    """Two clubs a round, home and away; A's three players and B's three, one per role, with steady output."""
    rng, rows = np.random.default_rng(1), []
    for i in range(n_rounds):
        for team, opp, venue in (("A", "B", "Home"), ("B", "A", "Away")):
            for j, group in enumerate(("CB", "CM", "FW")):
                y = (.05, .1, .5)[j] * rng.uniform(.5, 1.5)
                rows.append({"Season": 2026, "Team": team, "Opponent": opp, "Venue": venue, "Player": f"{team}{group}", "group": group,
                             "match": i, "team_match": 2 * i + (team == "B"), "order": len(rows), "weight": 1., "Opp_Factor": 1., "T": 1.4 if team == "A" else 1.,
                             "NPG_Rating_Pre": .2, "Assist_Rating_Pre": .1, "p_n": .2, "p_x": .1, "y_n": y, "y_x": y / 2,
                             "Crosses": 1., "Corners": 0., "Key_Passes": 1., "Final_Third_Passes": 2.})
    return pd.DataFrame(rows)


def test_weights_file_matches_the_code():
    w = tl.load_weights()
    assert {c: len(w[c]) for c in w} == {"n": 18, "x": 30}


def test_forecast_never_sees_its_own_or_later_matches():
    d = matches()
    cut = d.match.eq(40).idxmax()
    late = d.copy()
    late.loc[cut:, ["y_n", "y_x"]] *= 5
    seen = []
    for f in (d, late):
        levels, _ = tl.league_levels(d)
        seen.append(tl.learn(f, levels, BETA, keep=True)[1])
    upto = d.index[d.match.le(40)]
    assert all(np.array_equal(seen[0][i][0], seen[1][i][0]) and np.array_equal(seen[0][i][1], seen[1][i][1]) for i in upto)
    assert not np.array_equal(seen[0][-1][0], seen[1][-1][0])


def test_ease_in_starts_at_the_loop_and_ends_at_the_new_rating():
    assert tl.ease_in(.2, .4, 0) == .2
    assert tl.ease_in(.2, .4, tl.EASE_IN / 2) == pytest.approx(.3)
    assert tl.ease_in(.2, .4, 500) == pytest.approx(.4)


def rate(rated, attack_a=1.4):
    current = pd.DataFrame({"Team": ["A", "B"], "Attack_Rating": [attack_a, 1.], "Defense_Rating": [1., 1.]})
    history = pd.DataFrame({"Season": [2026], "Home": ["A"], "Away": ["B"], "Home_Prediction": [1.4], "Away_Prediction": [1.], "Home_Attack_Rating": [1.4],
                            "Away_Attack_Rating": [1.], "Home_Defense_Rating": [1.], "Away_Defense_Rating": [1.]})
    return tl.team_linked_ratings(rated, matches(), current, history, BETA, lambda p: None)


def test_keepers_and_players_without_a_match_keep_the_loop_rating_and_a_stronger_team_raises_the_rest():
    rated = pd.DataFrame({"Player": ["AFW", "New", "Keeper"], "Pos": ["F", "M", "G"], "Team": "A", "NPG/90": [.2, .15, .001], "Assists/90": [.1, .12, .002],
                          "Conversion": [1.1, 1., 1.]})
    out, stronger = rate(rated), rate(rated, attack_a=2.)
    for i in (1, 2):
        assert out.loc[i, ["NPG/90", "Assists/90"]].tolist() == pytest.approx(rated.loc[i, ["NPG/90", "Assists/90"]].tolist())
    assert out.at[0, "NPG/90"] > .3                      # he makes .5 a match; the loop says .2
    assert stronger.at[0, "NPG/90"] > out.at[0, "NPG/90"]


def test_an_unknown_club_stops():
    with pytest.raises(ValueError, match="no team rating"):
        rate(pd.DataFrame({"Player": ["AFW"], "Pos": ["F"], "Team": ["C"], "NPG/90": [.2], "Assists/90": [.1], "Conversion": [1.]}))
