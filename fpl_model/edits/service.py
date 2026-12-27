"""Behind the local website's editable figures: loads the model in the background, applies the user's edits and hands
the edited projections to the pages and to the Solver. site/server.py is the only user; the public site has no edits.
"""
import json
import shutil
import threading
import traceback
from datetime import UTC, datetime

from fpl_model import paths
from fpl_model.edits import edit_store
from fpl_model.optimizer import availability, solver_jobs
from fpl_model.site_export import deadlines

FOLDER = paths.DATA / "site_edits"
SOLVER_FOLDER = FOLDER / "solver"      # the edited projections, laid out like data/current
SOLVER_FILES = ("predicted_points.csv", "minutes.csv", "players_current.csv")
PAGES = ("projections", "ratings", "teams")
# A new version of any of these means part 1 or 2 has run, so the model is loaded again.
WATCHED = ("predicted_components.csv", "predicted_points.csv", "player_ratings.csv", "team_ratings_current.csv", "minutes.csv")
WAIT_SECONDS = 180


def versions():
    return tuple(p.stat().st_mtime_ns if (p := paths.current_file(name)).exists() else 0 for name in WATCHED)


def planned_gameweek(rounds, now=None):
    """The first gameweek of the forecasts whose deadline hasn't passed."""
    now = now or datetime.now(UTC)
    times = deadlines.payload()["deadlines"]
    for week in rounds:
        deadline = times.get(str(week))
        if deadline and datetime.fromisoformat(deadline.replace("Z", "+00:00")) > now:
            return week
    return rounds[0]


class EditService:
    def __init__(self, folder=FOLDER):
        self.folder = folder
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.model = self.store = self.result = self.edits = self.problem = None
        self.loaded = None      # the versions() the model was loaded from
        self.gameweek = None
        self.generated = None

    def start(self):
        """Load the model in the background, if it isn't loaded or the forecasts are new. Returns self."""
        with self.lock:
            now = versions()
            if now != self.loaded:
                self.loaded, self.problem = now, None
                self.ready.clear()
                threading.Thread(target=self._load, args=(now,), daemon=True).start()
        return self

    def _load(self, wanted):
        try:
            from fpl_model.edits.recalculate import Model
            model = Model()
            with self.lock:
                if wanted != self.loaded:
                    return
                season = model.published[0]["meta"]["season"]
                self.model, self.store = model, edit_store.EditStore(self.folder / str(season))
                self.generated = self._generated(model)
                self.gameweek = None
                self._refresh()
            self.ready.set()
            model.warm_up()
        except Exception as error:  # noqa: BLE001  (the site must still open; the page says why it can't edit)
            traceback.print_exc()
            with self.lock:
                if wanted == self.loaded:
                    self.model, self.problem = None, f"{type(error).__name__}: {error}"
            self.ready.set()

    @staticmethod
    def _generated(model):
        """When the forecasts were made: part 3's own time if its files are of the same forecasts, else the file's."""
        made = datetime.fromtimestamp(paths.current_file("predicted_points.csv").stat().st_mtime, UTC)
        exported = paths.SITE / "data" / "meta.json"
        if exported.exists():
            meta = json.loads(exported.read_text(encoding="utf-8"))
            if meta["rounds"] == model.rounds and datetime.fromisoformat(meta["generated_utc"]) >= made:
                return meta["generated_utc"]
        return made.isoformat(timespec="seconds")

    def _refresh(self):
        """Move on to the next gameweek if a deadline has passed."""
        gameweek = planned_gameweek(self.model.rounds)
        if gameweek != self.gameweek:
            self.gameweek = gameweek
            self._use(self.store.load(gameweek))

    def _use(self, edits):
        result = self.model.recalculate(edits)
        for page in (result.projections, result.ratings):
            page["meta"]["generated_utc"] = self.generated
        folder = None
        if edit_store.count(self.model.applicable(edits)):
            folder = self.folder / SOLVER_FOLDER.name
            shutil.rmtree(folder, ignore_errors=True)
            for name in SOLVER_FILES:
                self._write_csv(result.frames[name], folder, name)
            if result.chances is not None:
                self._write_csv(result.chances, folder, availability.CHANCES_FILE)
        self.edits, self.result = edits, result
        solver_jobs.use_projections(folder)

    @staticmethod
    def _write_csv(frame, folder, name):
        path = paths.current_file(name, root=folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding="utf-8")

    def settle(self, always=False):
        """Wait until the edits are in the Solver's projections; without saved edits there is nothing to wait for."""
        self.start()
        if not always and not any(self.folder.glob("*/current.json")):
            return
        self.ready.wait(WAIT_SECONDS)
        with self.lock:
            if self.model:
                self._refresh()

    # ── What the server answers ───────────────────────────────────────────────────────────────────────────────────
    def page(self, name):
        """projections, ratings or teams with the edits, or None while the model isn't ready (the exported file serves)."""
        self.start()
        with self.lock:
            if not self.ready.is_set() or not self.model:
                return None
            self._refresh()
            return getattr(self.result, name)

    def status(self):
        self.start()
        with self.lock:
            if not self.ready.is_set():
                return {"state": "loading"}
            if not self.model:
                return {"state": "off", "message": self.problem}
            self._refresh()
            previous = self.store.previous(self.gameweek)
            return {"state": "ready", "gameweek": self.gameweek, "starts": self.model.has_starts, "edits": self._listed(),
                    "previous": previous and {"gameweek": previous["gameweek"], "count": edit_store.count(previous["edits"])}}

    def _listed(self):
        """One entry per edited figure: what the bar shows, and the change that undoes it."""
        out, active = [], self.model.applicable(self.edits)
        name = lambda i: self.model.names.get(int(i), (f"Player {i}", ""))[0]  # noqa: E731
        for player, weeks in active["start"].items():
            values, gws = sorted(set(weeks.values())), sorted(int(w) for w in weeks)
            span = f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]}–{gws[-1]}" if gws[-1] - gws[0] == len(gws) - 1 else f"{len(gws)} weeks"
            shown = f"{100 * values[0]:.0f}%" if len(values) == 1 else f"{100 * values[0]:.0f}–{100 * values[-1]:.0f}%"
            out.append({"text": f"{name(player)} start {shown} {span}", "undo": {"stat": "start", "id": int(player), "weeks": gws, "value": None}})
        for part, key in (("players", "id"), ("teams", "team")):
            for owner, rating in active[part].items():
                for stat, value in rating.items():
                    shown = f"{100 * value:.0f}%" if stat in edit_store.PERCENT else f"{value:.2f}"
                    label = edit_store.NAMES[stat].removesuffix(" %")
                    label = label if stat == "npg" else label.lower()
                    out.append({"text": f"{owner if part == 'teams' else name(owner)} {label} {shown}",
                                "undo": {"stat": stat, key: owner if part == "teams" else int(owner), "value": None}})
        return out

    def change(self, body):
        """{"changes": [...]}, {"reset": true} or {"restore": true} -> the new status; raises ValueError with a message."""
        self.settle(always=True)
        with self.lock:
            if not self.model:
                raise ValueError(f"Editing isn't available: {self.problem}")
            if body.get("reset"):
                edits = edit_store.empty_edits()
            elif body.get("restore"):
                previous = self.store.previous(self.gameweek)
                if not previous:
                    raise ValueError("There are no earlier edits to bring back.")
                edits = previous["edits"]
            else:
                edits = self.edits
                try:
                    for one in body["changes"]:
                        edits = edit_store.changed(edits, one)
                except (KeyError, TypeError) as error:
                    raise ValueError("That change can't be read.") from error
            self._use(edits)
            self.store.save(self.gameweek, edits)
            return self.status()
