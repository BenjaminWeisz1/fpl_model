"""Draw EDA charts of set pieces this season, in the same form as the fast-break charts.

Reads what fast_breaks.py and fast_break_players.py read; writes to images/set_pieces/ four team charts (set_pieces_* and
set_piece_share_*, for conceded and created) and set_piece_share_players.png. On demand, after part 2 and after the last
round's Sofascore pages are imported. They feed no model.

Set pieces are corners, free kicks (direct shots too) and attacks from a throw-in, as Opta tags them; penalties are
left out.

    python -m fpl_model.eda.set_pieces
"""
from fpl_model.eda import fast_break_players, fast_breaks

SET_PIECES = fast_breaks.Chance("Set Pieces", "set pieces", "Set-piece xG", "on set pieces", "set_pieces", "set_piece",
                                ("FromCorner", "SetPiece", "FreeKick", "ThrowInSetPiece"),
                                ("corner", "set-piece", "free-kick", "throw-in-set-piece"), 0.1)


def main():
    return fast_breaks.main(SET_PIECES) or fast_break_players.main(SET_PIECES)


if __name__ == "__main__":
    raise SystemExit(main())
