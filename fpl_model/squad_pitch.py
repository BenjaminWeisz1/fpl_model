"""Draws a 15-player squad on a pitch as a PNG, in the look of the website's Planner page.

Sizes and colours follow the .pl-* rules of site/style.css, in the page's own pixels. The clubs' shirts are read from
site/kits.js, so a new kit is entered there only. Called by export_weekly_heatmaps.py in part 2 for next_gw_free_hit.png.
"""
import functools
import json
import re

import matplotlib
import pandas as pd

from fpl_model import paths

matplotlib.use("Agg")            # headless -- no GUI event loop

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as Outline

WIDTH, MARGIN = 820, 16          # the Planner's page width, and the white border around it
CARD_W, CARD_GAP, ROW_GAP = 118, 16, 12
SHIRT_W, SHIRT_H = 62, 58
NAME_H, POINTS_H, FIXTURE_H = 26, 24, 15
SLOT_H = 19                      # the "1. DEF" line above a bench shirt
HEADER_H, STATS_H = 62, 62
PITCH_TOP, PITCH_BOTTOM, STRIPE_H = 14, 20, 76
TEXT, MUTED, LINE, ACCENT = "#1d2330", "#677085", "#d9dde5", "#37003c"
FONTS = ["Segoe UI", "Arial", "DejaVu Sans"]
SLOTS = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}

_CODES = {"M": [Outline.MOVETO], "L": [Outline.LINETO], "Q": [Outline.CURVE3, Outline.CURVE3]}
_BODY = "M21 5 Q32 13 43 5 L48 8 L48 57 Q32 60 16 57 L16 8 Z"
_SLEEVES = ("M17 7 L3 18 L9 31 L17 26 Z", "M47 7 L61 18 L55 31 L47 26 Z")


@functools.cache
def load_kits() -> dict:
    """Shirts from site/kits.js: club -> [body, sleeves, trim, optional [pattern, colours...]], plus KEEPER, UNKNOWN."""
    source = (paths.SITE / "kits.js").read_text(encoding="utf-8")
    clubs = source[source.index("const CLUBS = {"):]
    clubs = clubs[:clubs.index("};")]
    kits = {club: json.loads(kit) for club, kit in re.findall(r"^\s*([A-Z]{3}): (\[.*\]),?\s*$", clubs, re.M)}
    for name in ("KEEPER", "UNKNOWN"):
        kits[name] = json.loads(re.search(rf"const {name} = (\[.*?\]);", source).group(1))
    return kits


def _outline(d: str, x: float, y: float, scale: float) -> Outline:
    """An SVG path of M, L, Q and Z commands (absolute, a letter for each) placed at (x, y)."""
    points, codes = [], []
    for command, numbers in re.findall(r"([MLQZ])([^MLQZ]*)", d):
        if command == "Z":
            points.append((x, y))
            codes.append(Outline.CLOSEPOLY)
            continue
        values = [float(v) for v in numbers.split()]
        points += [(x + scale * a, y + scale * b) for a, b in zip(values[::2], values[1::2], strict=True)]
        codes += _CODES[command]
    return Outline(points, codes)


def _pattern(kind: str, colours: list) -> list:
    """(SVG path, colour) pieces of a shirt's pattern, as PATTERNS in site/kits.js."""
    def bar(x, y, w, h):
        return f"M{x} {y} L{x + w} {y} L{x + w} {y + h} L{x} {y + h} Z"

    if kind == "stripes":
        return [(bar(x, 0, 5, 60), colours[0]) for x in (20, 29.5, 39)]
    if kind == "pinstripes":
        return [(bar(x, 0, 1, 60), colours[0]) for x in (20.5, 26, 31.5, 37, 42.5)]
    if kind == "hoops":
        return [(bar(0, y, 64, 1.3), colours[i % 2]) for i, y in enumerate((18, 25, 32, 39, 46, 53))]
    if kind == "sash":
        return [("M17 6 L23 6 L50 46 L50 55 Z", colours[0]), ("M16 11 L17 6 L50 55 L46 57 Z", colours[1])]
    raise ValueError(f"site/kits.js has a pattern this chart can't draw: {kind}")


class _Canvas:
    """A figure measured in page pixels, y down; saved at twice that size."""

    def __init__(self, height: float):
        self.fig, self.ax = plt.subplots(figsize=((WIDTH + 2 * MARGIN) / 100, height / 100), dpi=100)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax.set_xlim(-MARGIN, WIDTH + MARGIN)
        self.ax.set_ylim(height - MARGIN, -MARGIN)
        self.ax.set_axis_off()
        self.layer = 0

    def add(self, patch, clip=None):
        self.layer += 1
        patch.set_zorder(self.layer)
        self.ax.add_patch(patch)
        if clip is not None:
            patch.set_clip_path(clip)
        return patch

    def path(self, d, x, y, scale, clip=None, **style):
        if "linewidth" in style:
            style["linewidth"] *= scale * 0.72      # pixels to points
        return self.add(PathPatch(_outline(d, x, y, scale), **style), clip)

    def box(self, x, y, w, h, colour, radius=0.0, clip=None, **style):
        style = {"edgecolor": "none", "linewidth": 0, **style}
        if not radius:
            return self.add(Rectangle((x, y), w, h, facecolor=colour, **style), clip)
        shape = f"round,pad=0,rounding_size={radius}"
        return self.add(FancyBboxPatch((x, y), w, h, boxstyle=shape, facecolor=colour, **style), clip)

    def text(self, x, y, words, size, colour=TEXT, weight=400, fit=None, **style):
        """Text centred on (x, y), *size* in pixels; made smaller when wider than *fit*."""
        self.layer += 1
        label = self.ax.text(x, y, words, fontsize=size * 0.72, color=colour, fontweight=weight, family=FONTS,
                             zorder=self.layer, **{"ha": "center", "va": "center_baseline", **style})
        if fit:
            wide = label.get_window_extent(self.fig.canvas.get_renderer()).width
            if wide > fit:
                label.set_fontsize(size * 0.72 * fit / wide)
        return label


def _shirt(canvas, x, y, team, pos):
    kits = load_kits()
    body, sleeves, trim, *pattern = kits["KEEPER"] if pos == "G" else kits.get(team, kits["UNKNOWN"])
    scale = SHIRT_W / 64
    for d in (*_SLEEVES, _BODY):                    # soft shadow
        canvas.path(d, x, y + 1.5, scale, facecolor="black", edgecolor="black", alpha=0.14, linewidth=2)
    edge = {"edgecolor": (0, 0, 0, 0.33), "linewidth": 0.8, "joinstyle": "round"}
    for d in _SLEEVES:
        canvas.path(d, x, y, scale, facecolor=sleeves, **edge)
    clip = canvas.path(_BODY, x, y, scale, facecolor=body, **edge)
    for d, colour in _pattern(pattern[0][0], pattern[0][1:]) if pattern else []:
        canvas.path(d, x, y, scale, clip, facecolor=colour, edgecolor="none")
    canvas.path("M40 0 L64 0 L64 60 L44 60 Z", x, y, scale, clip, facecolor="black", edgecolor="none", alpha=0.08)
    canvas.path("M21 5 Q32 14 43 5", x, y, scale, facecolor="none", edgecolor=trim, linewidth=3, capstyle="butt")
    for d in ("M5 22 L9 31 L12 29", "M59 22 L55 31 L52 29"):
        canvas.path(d, x, y, scale, facecolor="none", edgecolor=trim, linewidth=1.6, capstyle="butt")


def _fixtures(player) -> list:
    return player.Fixtures or ["No fixture"]


def _card(canvas, x, y, player, colour, slot=""):
    """One player centred on *x*: shirt, armband, name, points on *colour* and each fixture."""
    if slot:
        canvas.text(x, y + SLOT_H / 2, slot, 12, "#525b6e", 700)
        y += SLOT_H
    _shirt(canvas, x - SHIRT_W / 2, y, player.Team, player.Pos)
    if player.Armband:
        vice = player.Armband == "V"
        canvas.add(Circle((x + 29, y + 11), 10, facecolor="white" if vice else ACCENT,
                          edgecolor=ACCENT if vice else "white", linewidth=1.44))
        canvas.text(x + 29, y + 11, player.Armband, 12, ACCENT if vice else "white", 700)
    top, left, fixtures = y + SHIRT_H - 3, x - CARD_W / 2, _fixtures(player)
    height = NAME_H + POINTS_H + FIXTURE_H * len(fixtures) + 3
    for spread in (2, 1, 0):                        # soft shadow
        canvas.box(left - spread, top + 1.5 - spread, CARD_W + 2 * spread, height + 2 * spread, "black", 6 + spread,
                   alpha=0.07)
    clip = canvas.box(left, top, CARD_W, height, "white", 6)
    canvas.box(left, top + NAME_H, CARD_W, height - NAME_H, colour, clip=clip)
    canvas.text(x, top + NAME_H / 2, player.Player, 14, weight=600, fit=CARD_W - 8)
    canvas.text(x, top + NAME_H + 13, f"{player.Points:.1f}" if player.Fixtures else "–", 17, weight=700)
    for i, fixture in enumerate(fixtures):
        canvas.text(x, top + NAME_H + POINTS_H + FIXTURE_H * (i + 0.5), fixture, 12, fit=CARD_W - 6)


def _row_height(players: pd.DataFrame) -> float:
    most = max(len(_fixtures(p)) for p in players.itertuples())
    return SHIRT_H + NAME_H + POINTS_H + FIXTURE_H * most


def _row(canvas, y, players, colour, slots=None):
    left = WIDTH / 2 - (len(players) - 1) * (CARD_W + CARD_GAP) / 2
    for i, player in enumerate(players.itertuples()):
        _card(canvas, left + i * (CARD_W + CARD_GAP), y, player, colour(player.Points), slots[i] if slots else "")


def draw_squad(starters: pd.DataFrame, bench: pd.DataFrame, colour, title: str, tag: str, stats: list, path):
    """Save the squad as a PNG at *path*.

    Args:
        starters: The eleven: Player, Pos (G/D/M/F), Team (short code), Points, Armband ("C", "V" or "") and Fixtures
            (a list such as ["HUL (H)"], empty without a match).
        bench: The substitutes in order, keeper first; the same columns.
        colour: Function from points to the colour behind them.
        title: Heading, e.g. "Gameweek 17".
        tag: Short label beside the heading, e.g. "Free Hit".
        stats: (value, name) pairs for the strip under the heading.
        path: Where to save.
    """
    rows = [starters[starters["Pos"] == pos].sort_values("Points", ascending=False) for pos in "GDMF"]
    heights = [_row_height(row) for row in rows]
    bar_h = HEADER_H + STATS_H
    pitch_y = bar_h + 12
    pitch_h = PITCH_TOP + sum(heights) + ROW_GAP * 3 + PITCH_BOTTOM
    bench_y = pitch_y + pitch_h
    bench_h = 8 + SLOT_H + _row_height(bench) + 10
    canvas = _Canvas(bench_y + bench_h + 2 * MARGIN)

    # Heading and stats
    canvas.box(0, 0, WIDTH, bar_h, "white", 6, edgecolor=LINE, linewidth=0.72)
    heading = canvas.text(0, HEADER_H / 2, title, 24, weight=700, ha="left")
    label = canvas.text(0, HEADER_H / 2, tag, 15, "white", 600, ha="left")
    renderer = canvas.fig.canvas.get_renderer()
    heading_w, label_w = (t.get_window_extent(renderer).width for t in (heading, label))
    left = (WIDTH - heading_w - label_w - 32) / 2
    heading.set_x(left)
    canvas.box(left + heading_w + 12, HEADER_H / 2 - 13, label_w + 20, 26, ACCENT, 13)
    label.set_x(left + heading_w + 22)
    label.set_zorder(canvas.layer + 1)
    canvas.layer += 1
    canvas.box(1, HEADER_H, WIDTH - 2, STATS_H - 4, "#fbfbfd")
    canvas.box(0, HEADER_H, WIDTH, 1, LINE)
    for i, (value, name) in enumerate(stats):
        x = WIDTH * (i + 0.5) / len(stats)
        canvas.text(x, HEADER_H + 22, value, 21, weight=700)
        canvas.text(x, HEADER_H + 45, name, 13, MUTED)
        if i:
            canvas.box(WIDTH * i / len(stats), HEADER_H, 1, STATS_H, LINE)

    # Pitch: rounded at the top only
    clip = canvas.box(0, pitch_y, WIDTH, pitch_h + 20, "#3f9b69", 8)
    for y in range(STRIPE_H, int(pitch_h), 2 * STRIPE_H):
        canvas.box(0, pitch_y + y, WIDTH, min(STRIPE_H, pitch_h - y), "#459f6f", clip=clip)
    for d in ("M3 100 L3 2 L97 2 L97 100", "M27 2 L27 21 L73 21 L73 2", "M39 2 L39 9 L61 9 L61 2", "M43 21 Q50 26 57 21",
              "M3 97 L97 97"):
        line = _outline(d, 0, 0, 1)
        line = Outline([(x * WIDTH / 100, pitch_y + y * pitch_h / 100) for x, y in line.vertices], line.codes)
        canvas.add(PathPatch(line, facecolor="none", edgecolor=(1, 1, 1, 0.5), linewidth=1.44))
    y = pitch_y + PITCH_TOP
    for row, height in zip(rows, heights, strict=True):
        _row(canvas, y, row, colour)
        y += height + ROW_GAP

    # Bench: rounded at the bottom only
    canvas.box(0, bench_y, WIDTH, bench_h, "#e3e7ec", 8)
    canvas.box(0, bench_y, WIDTH, 10, "#e3e7ec")
    slots = [SLOTS[pos] if pos == "G" else f"{i}. {SLOTS[pos]}" for i, pos in enumerate(bench["Pos"])]
    _row(canvas, bench_y + 8, bench, colour, slots)

    canvas.fig.savefig(path, dpi=200, facecolor="white")
    plt.close(canvas.fig)
