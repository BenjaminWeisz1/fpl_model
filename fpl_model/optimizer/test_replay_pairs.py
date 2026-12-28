"""Each week's sales and purchases are listed by position, so every page pairs a player with one of the same position."""
from fpl_model.optimizer.replay_plans import by_position


def test_three_transfers_pair_by_position():
    live = {1: {"element_type": 4}, 2: {"element_type": 2}, 3: {"element_type": 3},  # out, in the solver's order
            4: {"element_type": 3}, 5: {"element_type": 4}, 6: {"element_type": 2}}  # in
    sold, bought = by_position([1, 2, 3], live), by_position([4, 5, 6], live)
    assert list(zip(sold, bought, strict=True)) == [(2, 6), (3, 4), (1, 5)]


def test_players_of_one_position_keep_their_order():
    live = {p: {"element_type": 3 if p != 9 else 1} for p in (7, 8, 9)}
    assert by_position([8, 7, 9], live) == [9, 8, 7]
