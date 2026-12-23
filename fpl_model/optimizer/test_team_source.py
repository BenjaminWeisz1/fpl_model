"""Tests for team_source.py and solver_jobs.py's pure parts, on fake FPL responses (no network):
python -m unittest fpl_model/optimizer/test_team_source.py"""
import copy
import unittest

from fpl_model.optimizer import solve_modes, solver_jobs, team_source
from fpl_model.optimizer.team_source import BASE_URL, TeamError  # noqa: E402

TYPES = [1] * 2 + [2] * 5 + [3] * 5 + [4] * 3  # players 1-15, then 16-20 as spare buys


def world(next_gw=5, transfers=(), chips=(), charged=None, first_bank=None):
    """A team that picked players 1-15 at 50 (start price) each in GW1 (bank 250), then made `transfers`
    ((gw, out, in, out_cost, in_cost), ...)."""
    elements = [{"id": i, "element_type": TYPES[i - 1] if i <= 15 else 3, "now_cost": 52, "cost_change_start": 2,
                 "team": i, "web_name": f"P{i}"}
                for i in range(1, 21)]
    static = {"elements": elements, "events": [{"id": g, "is_next": g == next_gw} for g in range(1, 39)],
              "chips": [{"name": n, "number": 1, "start_event": 1 if n in ("bboost", "3xc") else 2, "stop_event": 19}
                        for n in ("wildcard", "freehit", "bboost", "3xc")]}
    rows = [{"event": gw, "element_out": o, "element_in": i, "element_out_cost": oc, "element_in_cost": ic,
             "time": f"2026-0{gw}-01T00:00:{k:02d}Z"} for k, (gw, o, i, oc, ic) in enumerate(transfers)]
    fh = {c[1] for c in chips if c[0] == "freehit"}
    squad, bank = set(range(1, 16)), 250
    by_gw = {}
    for r in rows:
        if r["event"] in fh or r["event"] >= next_gw:
            continue
        squad = (squad - {r["element_out"]}) | {r["element_in"]}
        bank += r["element_out_cost"] - r["element_in_cost"]
        by_gw[r["event"]] = (set(squad), bank)
    history = {"current": [{"event": g, "event_transfers_cost": (charged or {}).get(g, 0)} for g in range(1, next_gw)],
               "chips": [{"name": n, "event": e} for n, e in chips]}
    last = next_gw - 1
    latest_squad, latest_bank = set(range(1, 16)), 250
    for g in range(1, last + 1):
        if g in by_gw:
            latest_squad, latest_bank = by_gw[g]
    responses = {
        f"{BASE_URL}/bootstrap-static/": static,
        f"{BASE_URL}/entry/7/history/": history,
        f"{BASE_URL}/entry/7/transfers/": list(reversed(rows)),
        f"{BASE_URL}/entry/7/event/1/picks/": {"picks": [{"element": i} for i in range(1, 16)],
                                               "entry_history": {"bank": 250 if first_bank is None else first_bank}},
        f"{BASE_URL}/entry/7/event/{last}/picks/": {"picks": [{"element": i} for i in latest_squad],
                                                    "entry_history": {"bank": latest_bank}},
    }
    return lambda url: copy.deepcopy(responses[url])


class TestTeamFromId(unittest.TestCase):
    def test_no_transfers(self):
        team = team_source.team_from_id(7, world())
        self.assertEqual(team["transfers"], {"bank": 250, "limit": 4, "made": 0})  # 1 in GW2, +1 a week to GW5
        pick = team["picks"][0]
        self.assertEqual((pick["purchase_price"], pick["selling_price"]), (50, 51))  # half the 0.2 rise

    def test_transfers_bank_and_free_transfers(self):
        team = team_source.team_from_id(7, world(transfers=[(2, 8, 16, 52, 45), (3, 9, 17, 52, 60), (3, 10, 18, 52, 50)],
                                                 charged={3: 4}))
        self.assertEqual(team["transfers"]["bank"], 250 + 7 - 8 + 2)
        # GW2: 1 FT, 1 used -> 1 for GW3; GW3: 2 used (one hit) -> 1 for GW4; GW4: none used -> 2 for GW5
        self.assertEqual(team["transfers"]["limit"], 2)
        self.assertTrue({16, 17, 18} <= {p["element"] for p in team["picks"]})

    def test_hit_mismatch_uses_what_fpl_charged_and_warns(self):
        fetch = world(transfers=[(2, 8, 16, 52, 45), (3, 9, 17, 52, 60), (3, 10, 18, 52, 50)], charged={3: 4})
        team_source.team_from_id(7, fetch)  # 4 points charged: the rule agrees
        team = team_source.team_from_id(7, world(transfers=[(2, 8, 16, 52, 45), (3, 9, 17, 52, 60), (3, 10, 18, 52, 50)],
                                                 charged={3: 0}))
        self.assertEqual(len(team["warnings"]), 1)
        self.assertEqual(team["transfers"]["limit"], 2)  # at least 2 held in GW3, both used -> 1 for GW4, 2 for GW5

    def test_free_hit_moves_revert_and_keep_fts(self):
        team = team_source.team_from_id(7, world(next_gw=6, transfers=[(4, 8, 16, 52, 45)], chips=[("freehit", 4)]))
        self.assertNotIn(16, {p["element"] for p in team["picks"]})
        self.assertEqual(team["transfers"]["limit"], 4)  # GW2 1, GW3 2, GW4 3 carried over the Free Hit, GW5 4
        fh = next(c for c in team["chips"] if c["name"] == "freehit")
        self.assertEqual((fh["status_for_entry"], fh["played_by_entry"]), ("played", [4]))

    def test_pending_transfer_counts_as_made(self):
        team = team_source.team_from_id(7, world(transfers=[(5, 8, 16, 52, 45)]))
        self.assertEqual(team["transfers"]["made"], 1)
        self.assertIn(16, {p["element"] for p in team["picks"]})
        self.assertEqual(team["transfers"]["bank"], 257)

    def test_late_first_squad_uses_the_prices_of_its_first_gameweek(self):
        """Prices had moved before the first squad was picked: 15 players at 51, bank 235."""
        def fetch(url, price=51):
            if "element-summary" in url:
                return {"history": [{"round": 1, "value": price}, {"round": 2, "value": 99}]}
            response = world(first_bank=235)(url)
            if "/event/4/picks/" in url:
                response["entry_history"]["bank"] = 235
            return response
        team = team_source.team_from_id(7, fetch)
        self.assertEqual((team["picks"][0]["purchase_price"], team["transfers"]["bank"], team["warnings"]), (51, 235, []))
        estimated = team_source.team_from_id(7, lambda url: fetch(url, 50))  # doesn't add up to what the squad cost
        self.assertEqual((estimated["transfers"]["bank"], len(estimated["warnings"])), (235, 1))

    def test_free_transfers_cap(self):
        self.assertEqual(team_source.free_transfers({}, 1, 12, set()), 5)


class TestApplyChanges(unittest.TestCase):
    def setUp(self):
        fetch = world()
        self.static = fetch(f"{BASE_URL}/bootstrap-static/")
        self.team = team_source.team_from_id(7, fetch)  # bank 250, 4 free transfers, every selling price 51, price 52

    def apply(self, **changes):
        return team_source.apply_changes(self.team, changes, self.static)

    def test_a_transfer_changes_squad_bank_and_count(self):
        team = self.apply(moves=[{"out": 8, "in": 16}])
        self.assertEqual(team["transfers"], {"bank": 250 + 51 - 52, "limit": 4, "made": 1})
        picks = {p["element"]: p for p in team["picks"]}
        self.assertNotIn(8, picks)
        self.assertEqual((picks[16]["purchase_price"], picks[16]["selling_price"], len(picks)), (52, 52, 15))
        self.assertEqual(self.team["transfers"]["made"], 0)  # the loaded team is untouched

    def test_a_chain_of_transfers(self):
        team = self.apply(moves=[{"out": 8, "in": 16}, {"out": 16, "in": 17}])
        self.assertEqual(team["transfers"], {"bank": 249, "limit": 4, "made": 2})

    def test_an_entered_bank_wins(self):
        team = self.apply(moves=[{"out": 8, "in": 16}], bank=3)
        self.assertEqual(team["transfers"], {"bank": 3, "limit": 4, "made": 1})

    def test_changes_that_cannot_be_right(self):
        for changes in ({"moves": [{"out": 16, "in": 17}]}, {"moves": [{"out": 8, "in": 9}]}, {"moves": [{"out": 1, "in": 16}]},
                        {"moves": [{"out": 8, "in": None}]}, {"bank": -1}, {"chip": "nope"},
                        {"chip": "fh", "moves": [{"out": 8, "in": 16}]}):
            with self.subTest(changes), self.assertRaises(TeamError):
                self.apply(**changes)

    def test_overspending_needs_the_real_bank(self):
        self.team["transfers"]["bank"] = 0
        with self.assertRaises(TeamError):
            self.apply(moves=[{"out": 8, "in": 16}])
        self.assertEqual(self.apply(moves=[{"out": 8, "in": 16}], bank=0)["transfers"]["bank"], 0)

    def test_club_limit(self):
        for e in self.static["elements"]:
            if e["id"] in (1, 2, 3, 16):
                e["team"] = 1
        with self.assertRaises(TeamError):
            self.apply(moves=[{"out": 8, "in": 16}])


class TestJobs(unittest.TestCase):
    def test_error_message_is_the_python_error(self):
        job = solver_jobs.Job()
        job.state = {"lines": ["Traceback (most recent call last):", '  File "x.py"', "ValueError: Free Hit in GW25 is outside."]}
        self.assertEqual(job._tail(), "Free Hit in GW25 is outside.")
        job.state = {"lines": ["something else", "went wrong"]}
        self.assertEqual(job._tail(), "something else\nwent wrong")

    def test_time_limits_cover_the_solver_limits(self):
        for mode in solve_modes.MODES:
            options = solve_modes.solver_options(mode)
            self.assertGreater(solve_modes.time_limit(mode), options["secs"])

    def test_bad_requests_do_not_start(self):
        job = solver_jobs.Job()
        self.assertIn("mode", job.start({"mode": "nope", "team": {}}))
        self.assertIn("Horizon", job.start({"horizon": 0, "team": {"x": 1}}))
        self.assertIn("Load a team", job.start({}))
        self.assertEqual(job.status()["status"], "idle")


if __name__ == "__main__":
    unittest.main()
