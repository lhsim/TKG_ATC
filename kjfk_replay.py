#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kjfk_replay.py - KJFK runway incursion replay: the window and the controls (matplotlib)

MODULE ROLE
    The presentation layer. It owns the window, turns the current state
    (time, mode, view) into drawings, and handles keyboard, mouse and buttons.
    It holds no incident logic: positions, radio calls, the TKG and the
    what-if scenario all come from tkg_monitor.Scenario.

    A Python port of the HTML demo (three.js). Same data and same TKG
    monitoring logic; the map is a 2D top-down view instead of 3D.

HOW THE MODULES FIT TOGETHER
    data/replay_*.json   tracks, taxiway network, radio calls
            |
    replay_core.py       load the data, interpolate tracks, format times
            |
    tkg_monitor.py       temporal knowledge graph, conformance monitor, what-if
            |
    kjfk_replay.py       THIS FILE: window, drawing, input, export

    strings.py           screen text, used by the last two
    test_replay.py       checks replay_core.py and tkg_monitor.py

WHAT IS IN THIS FILE
    COL, BG, VIEWS, ...  colours and fixed lists (same colours as the HTML demo)
    plane_shapes()       top-view outline of an aircraft
    ReplayApp            the window
        _build_*             create the figure: header, map, panels, timeline, buttons
        seek, set_*, toggle_*, jump_scene
                             change the state
        update()             draw one frame from the state  (the heart of this file)
        _draw_log, _draw_analysis, _draw_timeline
                             rebuild the parts that change rarely
        _on_*                keyboard and mouse handlers
        _tick, _paint        playback loop and fast drawing (blitting)
        snapshot, export     save a PNG, a GIF or an MP4
    fit_scale(), parse_args(), main()
                         start-up

USAGE
    python kjfk_replay.py                      open the window
    python kjfk_replay.py --mode whatif        start in the what-if scenario
    python kjfk_replay.py --report             print the analysis and the TKG facts
    python kjfk_replay.py --snapshot 20:44:42 shot.png --view follow_aal
    python kjfk_replay.py --export clip.gif --from 20:44:05 --to 20:45:30
"""
from __future__ import annotations

import argparse
import math
import sys
import textwrap
import time
from typing import Dict, List

import matplotlib
import numpy as np

from replay_core import AIRCRAFT, KEY_RANGE, SPEC, Replay, fmt_clock, fmt_ft, fmt_zulu, parse_clock
from strings import STR
from tkg_monitor import Scenario, rnd

plt = None  # matplotlib.pyplot; imported in main() once the backend (window or file-only) is chosen

# ---------------------------------------------------------------- colours (same values as the HTML demo)
COL = {"aal": "#F28C28", "dal": "#4DA3FF", "gnd": "#5FD3C6", "twr": "#F2C14E", "pilot": "#C9D3E3",
       "company": "#B89CFF", "alert": "#FF5A5A", "event": "#8C9AAD", "tkg": "#3DDC84"}
BG, PANEL, MAP_BG = "#0A1017", "#0F1822", "#0D151D"
INK, MUTED, LINE, ACTIVE = "#E6EDF5", "#8C9AAD", "#233247", "#1D4A52"
STATE_COL = {"ok": COL["tkg"], "warn": COL["twr"], "bad": COL["alert"]}
STORY = {"A", "B", "J", "K", "TA", "K1", "Y", "Z"}      # taxiways that appear in this incident (drawn brighter)
VIEWS = ("airport", "cross", "follow_aal", "follow_dal")
SPEEDS = (0.5, 1, 2, 5, 15, 60)
SCENES = ("taxi", "cross", "missK", "takeoff", "tkg", "incursion", "alert", "cancel", "clear", "stop")


def plane_shapes(length: float, span: float) -> Dict[str, np.ndarray]:
    """Top-view outline of an aircraft.

    Returns three polygons (body, wing, tail). The nose is at the origin and the
    coordinates are (right, forward) in metres, so update() can rotate them to the heading.
    """
    L, w = length, max(length * 0.05, 2.0)
    return {
        "body": np.array([(0, 0), (w, -0.07 * L), (w, -0.88 * L), (0.3 * w, -L), (-0.3 * w, -L),
                          (-w, -0.88 * L), (-w, -0.07 * L)]),
        "wing": np.array([(0, -0.36 * L), (span / 2, -0.55 * L), (span / 2, -0.61 * L), (0, -0.53 * L),
                          (-span / 2, -0.61 * L), (-span / 2, -0.55 * L)]),
        "tail": np.array([(0, -0.86 * L), (span * 0.17, -0.95 * L), (span * 0.17, -0.985 * L), (0, -0.955 * L),
                          (-span * 0.17, -0.985 * L), (-span * 0.17, -0.95 * L)]),
    }


class ReplayApp:
    """The replay window.

    Holds the state (time, playing, speed, mode, view, zoom) and draws it.
    Every change of state ends in update(), which moves the state onto the screen.

    Screen layout:
        header        title and live numbers (separation, two speeds, status chip)
        map           2D airfield with both aircraft                  (left)
        TKG monitor   valid instruction, readback, distance off route (top right)
        log/analysis  radio and event log, or prevention analysis     (right)
        controls      clock and buttons
        timeline      one tick per radio call, bands, cursor          (bottom)
    """

    def __init__(self, scenario: Scenario, interactive: bool = True, figsize=(15.0, 8.6), dpi: int = 100):
        """Create the figure, build every part of the screen, then start the timer.

        interactive=False builds the same figure without events or a timer; it is
        used by --snapshot and --export.
        """
        self.sc, self.rp = scenario, scenario.replay
        self.S = STR
        self.wrap = 52                                       # characters per line in the log
        self.t = 1195.0                                      # start at 20:43:55, like the HTML demo
        self.playing = interactive
        self.speed = 1.0
        self.view, self.zoom, self.pan = "cross", 1.0, np.zeros(2)
        self.range, self.tab, self.an_scroll = "key", "log", 0
        self.toast, self.toast_until = "", 0.0
        self._log_key = None
        self._drag = None
        self._last = time.perf_counter()
        # Fast drawing (blitting): the unchanging background is drawn once and saved,
        # then each frame redraws only the moving elements (self._dyn) on top of it.
        self.interactive = interactive
        self._dyn: List = []            # moving elements, in drawing order
        self._bg = None                 # the saved background
        self._full = True               # does the background need redrawing?
        self._draw_pending = False
        self._box = None                # map extent of the previous frame

        self.fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=BG)
        self._canvas = self.fig.canvas
        try:
            self.fig.canvas.manager.set_window_title(self.S["title"])
        except Exception:
            pass
        self._build_header()
        self._build_map()
        self._build_panels()
        self._build_timeline()
        self._build_controls()
        self._dyn.sort(key=lambda a: (a.axes is not self.ax, a.get_zorder()))   # map elements first, then by stacking order
        self.set_mode("real", jump=False)
        self.set_view("cross")
        self.update()
        if interactive:
            c = self._canvas
            c.mpl_connect("resize_event", self._on_resize)
            c.mpl_connect("key_press_event", self._on_key)
            c.mpl_connect("scroll_event", self._on_scroll)
            c.mpl_connect("button_press_event", self._on_press)
            c.mpl_connect("motion_notify_event", self._on_motion)
            c.mpl_connect("button_release_event", self._on_release)
            c.mpl_connect("draw_event", self._on_draw)
            c.mpl_connect("close_event", lambda _e: self.timer.stop())
            self.timer = c.new_timer(interval=30)
            self.timer.add_callback(self._tick)
            self.timer.start()

    # ================================================================ building the screen
    def _d(self, artist):
        """Register a moving element and return it.

        Moving elements are left out of the saved background and drawn again every frame.
        """
        artist.set_animated(True)
        self._dyn.append(artist)
        return artist

    def _build_header(self) -> None:
        """Title, subtitle and the four header chips (separation, two speeds, status)."""
        S, f = self.S, self.fig
        f.text(0.006, 0.982, S["title"], color=INK, fontsize=12.5, fontweight="bold", va="center")
        f.text(0.006, 0.958, S["subtitle"], color=MUTED, fontsize=7.5, va="center")
        # A transparent layer for text that changes (header chips, clock). It sits below the other axes so it never takes mouse input
        ov = self.ax_ov = f.add_axes([0, 0, 1, 1], facecolor="none", zorder=-1)
        ov.axis("off"), ov.set_navigate(False)
        fig_xy = dict(transform=f.transFigure, va="center")
        box = dict(boxstyle="round,pad=0.35", fc="#101923", ec=LINE, lw=1)
        mono = dict(family="monospace", fontsize=9.5, color=INK, **fig_xy)
        self.chip_sep = self._d(ov.text(0.585, 0.972, "", bbox=dict(box), **mono))
        self.chip_dal = self._d(ov.text(0.682, 0.972, "", bbox=dict(box), **mono))
        self.chip_aal = self._d(ov.text(0.776, 0.972, "", bbox=dict(box), **mono))
        self.chip_status = self._d(ov.text(0.994, 0.972, "", bbox=dict(box), fontsize=8.5, color=MUTED, ha="right", **fig_xy))

    def _build_map(self) -> None:
        """The airfield map: static layers first, then the elements that move.

        Static: runways, taxiways, gates, tower, hold lines, cleared and actual routes.
        Moving (registered with _d): REL lights, trails, radio beams, separation line,
        aircraft, name tags, alert rings, legend.
        """
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, Polygon
        S, rp = self.S, self.rp
        ax = self.ax = self.fig.add_axes([0.006, 0.20, 0.652, 0.742], facecolor=MAP_BG)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_navigate(False)
        for sp in ax.spines.values():
            sp.set_color(LINE)
        txt = dict(clip_on=True, ha="center", va="center")

        # --- runways: pavement, centreline, edge lights, numbers
        edge = []
        self.map_labels = []            # (Text, x, y, is_major): shown only while inside the view
        for r in rp.runways:
            a, b = np.array(r["a"]), np.array(r["b"])
            L = float(np.hypot(*(b - a)))
            u = (b - a) / L
            n, w = np.array([-u[1], u[0]]), r["w"] / 2
            ax.add_patch(Polygon([a + n * w, b + n * w, b - n * w, a - n * w], closed=True, fc="#2C333F", ec="none", zorder=1))
            ax.plot(*np.array([a + u * 40, b - u * 40]).T, color="#C9CED6", lw=0.8, alpha=0.55, dashes=(7, 7), zorder=2)
            s = np.arange(0.0, L + 1, 60.0)[:, None]
            edge += [a + s * u + n * (w + 1), a + s * u - n * (w + 1)]
            for rid, p in ((r["le"], a + u * 90), (r["he"], b - u * 90)):
                self.map_labels.append((ax.text(p[0], p[1], rid, color="#FFFFFF", fontsize=8.5, fontweight="bold",
                                                family="monospace", zorder=12, **txt), p[0], p[1], True))
        edge = np.vstack(edge)
        ax.scatter(edge[:, 0], edge[:, 1], s=2.4, color="#F4F1E6", linewidths=0, zorder=2)

        # --- taxiways: whole network dim, incident taxiways bright with green centreline lights
        seg = rp.taxi_segments.reshape(-1, 2, 2)
        story = np.array([n in STORY for n in rp.taxi_names])
        ax.add_collection(LineCollection(seg[~story], colors="#6E5B2C", linewidths=0.8, alpha=0.75, zorder=3))
        ax.add_collection(LineCollection(seg[story], colors="#E0A93B", linewidths=1.3, alpha=0.95, zorder=4))
        green = []
        for p, q in seg[story]:
            d = float(np.hypot(*(q - p)))
            green.append(p + (q - p) * (np.arange(0.0, d, 30.0) / max(d, 1e-9))[:, None])
        green = np.vstack(green)
        ax.scatter(green[:, 0], green[:, 1], s=1.8, color=COL["tkg"], alpha=0.7, linewidths=0, zorder=4)
        ax.scatter(rp.gates[:, 0], rp.gates[:, 1], s=2.0, color="#55667a", linewidths=0, zorder=3)
        for name, x, y in rp.labels:
            major = name in STORY
            self.map_labels.append((ax.text(x, y, name, color="#F2C14E" if major else "#8F7A45", zorder=12,
                                            fontsize=8 if major else 7, fontweight="bold" if major else "normal",
                                            family="monospace", **txt), x, y, major))

        # --- tower (symbolic position), hold lines, runway entrance lights (REL)
        ax.plot(*rp.tower, marker="^", ms=9, color="#9FB4CC", mec="#3A4658", zorder=9)
        self.map_labels.append((ax.text(rp.tower[0], rp.tower[1] + 55, S["tower"], color="#9FB4CC", fontsize=7.5,
                                        zorder=12, **txt), rp.tower[0], rp.tower[1], True))
        for h in rp.hold:
            p, hr = np.array(h["p"]), math.radians(h["h"])
            d = np.array([math.cos(hr), -math.sin(hr)]) * 23           # a 46 m bar across the taxiway
            ax.plot(*np.array([p - d, p + d]).T, color="#F2C14E", lw=2.6, solid_capstyle="butt", zorder=6)
        hp = rp.hold[0]["p"]
        self.map_labels.append((ax.text(hp[0] - 38, hp[1] - 48, S["hold_line"], color="#F2C14E", fontsize=7.5, zorder=12,
                                        clip_on=True, ha="right", va="center"), hp[0], hp[1], True))
        self.rel_halo = self._d(ax.scatter(rp.rels[:, 0], rp.rels[:, 1], s=150, color="#FF3B3B", alpha=0.28, linewidths=0, zorder=7))
        self.rel_dots = self._d(ax.scatter(rp.rels[:, 0], rp.rels[:, 1], s=16, color="#3A1010", linewidths=0, zorder=8))

        # --- AAL106 cleared route (dashed) and actual route
        asg, act = rp.routes["aalAssigned"], rp.routes["aalActual"]
        ax.plot(asg[:, 0], asg[:, 1], color="#9FD8FF", lw=1.6, alpha=0.9, dashes=(5, 3.5), zorder=7)
        ax.plot(act[:, 0], act[:, 1], color=COL["aal"], lw=1.4, alpha=0.75, zorder=7)
        lp = asg[-30]
        self.map_labels.append((ax.text(lp[0] - 60, lp[1], S["cleared_route"], color="#9FD8FF", fontsize=7.5,
                                        zorder=12, clip_on=True, ha="right", va="center"), lp[0] - 60, lp[1], True))

        # --- moving elements: trails, radio beams, separation line, aircraft, name tags, alert rings
        self.sep_line = self._d(ax.plot([], [], color="#FFFFFF", lw=1, dashes=(5, 4), zorder=9)[0])
        self.sep_text = self._d(ax.text(0, 0, "", color=INK, fontsize=8, zorder=13, clip_on=True, ha="center", va="center",
                                        bbox=dict(boxstyle="round,pad=0.3", fc=BG, ec="#FFFFFF", lw=0.8, alpha=0.9)))
        self.beams = [self._d(ax.plot([], [], lw=1.4, zorder=9)[0]) for _ in range(4)]
        self.planes = {}
        for cs in AIRCRAFT:
            col, sh = SPEC[cs]["color"], plane_shapes(SPEC[cs]["len"], SPEC[cs]["span"])
            up = cs == "AAL106"                         # AAL tag above, DAL tag below, so they do not overlap
            patches = {"wing": Polygon(sh["wing"], closed=True, fc=col, ec="none", zorder=11),
                       "tail": Polygon(sh["tail"], closed=True, fc=col, ec="none", zorder=11),
                       "body": Polygon(sh["body"], closed=True, fc="#E9EDF2", ec=col, lw=0.6, zorder=11.5)}
            for p in patches.values():
                self._d(ax.add_patch(p))
            ring = Circle((0, 0), 10, fc="none", ec=COL["alert"], lw=2.4, alpha=0.9, zorder=10, visible=False)
            self._d(ax.add_patch(ring))
            self.planes[cs] = {
                "shape": sh, "patch": patches, "ring": ring, "side": 1 if up else -1,
                "trail": self._d(ax.plot([], [], color=col, lw=1.8, alpha=0.85, zorder=8)[0]),
                "label": ax.annotate("", xy=(0, 0), xytext=(0, 30 if up else -30), textcoords="offset points",
                                     ha="center", va="bottom" if up else "top", color=INK, fontsize=8, zorder=14,
                                     family="monospace", linespacing=1.35, annotation_clip=True, clip_on=True,
                                     bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=col, lw=1.1, alpha=0.92),
                                     arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.7)),
                "say": ax.annotate("", xy=(0, 0), xytext=(0, 72 if up else -72), textcoords="offset points",
                                   ha="center", va="bottom" if up else "top", fontsize=8.5, fontweight="bold",
                                   zorder=15, annotation_clip=True, clip_on=True, visible=False,
                                   bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=LINE, lw=1, alpha=0.95)),
            }
            self._d(self.planes[cs]["label"]), self._d(self.planes[cs]["say"])
        self.toast_text = self._d(ax.text(0.5, 0.965, "", transform=ax.transAxes, color=INK, fontsize=9, ha="center", va="top",
                                          zorder=30, bbox=dict(boxstyle="round,pad=0.4", fc=BG, ec=COL["gnd"], lw=1), visible=False))
        self.scale_text = self._d(ax.text(0.008, 0.012, "", transform=ax.transAxes, color=MUTED, fontsize=7.5,
                                          ha="left", va="bottom", zorder=30))

        # --- legend (bottom right of the map; drawn last so it stays above the moving elements)
        from matplotlib.patches import Rectangle
        cols = [COL["aal"], "#9FD8FF", COL["dal"], COL["gnd"], COL["twr"], COL["pilot"], COL["company"], COL["alert"]]
        row, x0, y0 = 0.028, 0.744, 0.010
        self._d(ax.add_patch(Rectangle((x0, y0), 0.250, row * len(cols) + 0.016, transform=ax.transAxes, fc=BG, ec=LINE,
                                       lw=1, alpha=0.9, zorder=25)))
        for i, (c, name) in enumerate(zip(cols, S["legend"])):
            y = y0 + 0.008 + row * (len(cols) - 1 - i + 0.5)
            self._d(ax.add_line(Line2D([x0 + 0.008, x0 + 0.028], [y, y], transform=ax.transAxes, color=c, lw=2, zorder=26,
                                       dashes=(2.5, 1.5) if i == 1 else (None, None))))
            self._d(ax.text(x0 + 0.036, y, name, transform=ax.transAxes, color=INK, fontsize=7.5, va="center", zorder=26))

    def _build_panels(self) -> None:
        """The two right-hand panels: the TKG monitor and the log / analysis panel."""
        S = self.S
        # --- TKG monitor panel
        ax = self.ax_mon = self.fig.add_axes([0.664, 0.742, 0.33, 0.20], facecolor=PANEL)
        self._bare(ax)
        ax.text(0.035, 0.87, S["mon_title"], color=COL["tkg"], fontsize=10, fontweight="bold", va="center")
        self.mon_val = {}
        for i, key in enumerate(("mon_inst", "mon_from", "mon_rb", "mon_off")):
            y = 0.70 - i * 0.135
            ax.text(0.035, y, S[key], color=MUTED, fontsize=9, va="center")
            self.mon_val[key] = self._d(ax.text(0.27, y, "", color=INK, fontsize=9, va="center"))
        self.mon_state = self._d(ax.text(0.035, 0.115, "", color=COL["tkg"], fontsize=9.5, fontweight="bold", va="center",
                                         bbox=dict(boxstyle="round,pad=0.45", fc=BG, ec=COL["tkg"], lw=1.3)))
        # --- radio and event log / prevention analysis
        ax = self.ax_log = self.fig.add_axes([0.664, 0.20, 0.33, 0.534], facecolor=PANEL)
        self._bare(ax)
        self.log_title = ax.text(0.03, 0.972, "", color=INK, fontsize=9.5, fontweight="bold", va="center")
        self.log_artists: List = []

    def _build_timeline(self) -> None:
        """The timeline axes with its cursor, plus the note and the key help below it."""
        ax = self.ax_tl = self.fig.add_axes([0.006, 0.062, 0.988, 0.078], facecolor="#101923")
        self._bare(ax)
        ax.set_ylim(0, 1)
        self.tl_static: List = []
        self.tl_cursor = self._d(ax.axvline(self.t, color="#FFFFFF", lw=2, zorder=5))
        self.fig.text(0.006, 0.054, self._fit(self.S["note"], 250), color=MUTED,
                      fontsize=7, va="top", linespacing=1.4)
        self.fig.text(0.006, 0.006, self.S["keys"], color=COL["gnd"], fontsize=7, va="bottom", alpha=0.85)

    def _build_controls(self) -> None:
        """The clock and the row of buttons. Each button calls one state-changing method."""
        from matplotlib.widgets import Button
        S, f = self.S, self.fig
        fig_xy = dict(transform=f.transFigure, va="center", family="monospace")
        self.clock = self._d(self.ax_ov.text(0.006, 0.170, "", color=INK, fontsize=15, fontweight="bold", **fig_xy))
        self.clock_z = self._d(self.ax_ov.text(0.079, 0.166, "", color=MUTED, fontsize=7.5, **fig_xy))
        self.buttons: Dict[str, Button] = {}
        # (key, label, width, action); the None entries are gaps between groups of buttons
        spec = [("play", S["pause"], 0.040, self.toggle_play), ("speed", "", 0.056, self.cycle_speed),
                ("prev", S["prev_scene"], 0.044, lambda: self.jump_scene(-1)),
                ("next", S["next_scene"], 0.044, lambda: self.jump_scene(+1)), (None, None, 0.008, None),
                ("real", S["mode_real"], 0.066, lambda: self.set_mode("real")),
                ("whatif", S["mode_whatif"], 0.096, lambda: self.set_mode("whatif")), (None, None, 0.008, None),
                ("airport", S["view_airport"], 0.046, lambda: self.set_view("airport")),
                ("cross", S["view_cross"], 0.074, lambda: self.set_view("cross")),
                ("follow_aal", S["view_follow_aal"], 0.070, lambda: self.set_view("follow_aal")),
                ("follow_dal", S["view_follow_dal"], 0.074, lambda: self.set_view("follow_dal")), (None, None, 0.008, None),
                ("range", "", 0.070, self.toggle_range), ("tab", "", 0.092, self.toggle_tab)]
        x = 0.152
        for key, label, w, fn in spec:
            if key:
                bax = f.add_axes([x, 0.153, w, 0.036])
                try:
                    b = Button(bax, label, color="#101923", hovercolor="#1A2A3A", useblit=False)
                except TypeError:               # older matplotlib has no useblit argument
                    b = Button(bax, label, color="#101923", hovercolor="#1A2A3A")
                b.label.set_color(INK), b.label.set_fontsize(8.5)
                for sp in bax.spines.values():
                    sp.set_color(LINE)
                b.on_clicked(lambda _e, fn=fn: fn())
                self.buttons[key] = b
            x += w + 0.003
        self._refresh_buttons()

    @staticmethod
    def _bare(ax) -> None:
        """Strip an axes down to a plain bordered box with 0-1 coordinates."""
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_navigate(False)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        for sp in ax.spines.values():
            sp.set_color(LINE)

    @staticmethod
    def _fit(text: str, width: int) -> str:
        """Wrap text to a given number of characters per line."""
        return "\n".join(textwrap.wrap(text, width))

    # ================================================================ changing the state
    def seek(self, t: float) -> None:
        """Jump to time t (clamped to the recording) and redraw."""
        self.t = float(min(self.rp.t_end, max(0.0, t)))
        self.update()

    def set_playing(self, on: bool) -> None:
        """Start or stop playback."""
        self.playing = on
        self._last = time.perf_counter()
        self._refresh_buttons()

    def toggle_play(self) -> None:
        """Play / pause. Pressing play at the end starts again from the beginning."""
        if self.t >= self.rp.t_end:
            self.t = 0.0
        self.set_playing(not self.playing)
        self.update()

    def cycle_speed(self, step: int = 1) -> None:
        """Step to the next (or previous) playback speed in SPEEDS."""
        i = SPEEDS.index(self.speed) if self.speed in SPEEDS else 1
        self.speed = SPEEDS[(i + step) % len(SPEEDS)]
        self._refresh_buttons()
        self.update()

    def set_mode(self, mode: str, jump: bool = True) -> None:
        """Switch between the actual record and the what-if scenario.

        Switching to what-if jumps to 12 s before the alert and starts playing
        (jump=False keeps the current time).
        """
        self.sc.mode = mode
        self._log_key = None
        if mode == "whatif" and jump:
            self.range = "key"
            self.t = self.sc.t_alert - 12
            self.set_playing(True)
        self._draw_timeline()
        self._refresh_buttons()
        self.update()

    def set_view(self, view: str) -> None:
        """Choose a map view (airport, cross, follow_aal, follow_dal) and reset zoom and pan."""
        self.view, self.zoom, self.pan = view, 1.0, np.zeros(2)
        self._refresh_buttons()
        self.update()

    def toggle_range(self) -> None:
        """Timeline range: the critical 3 minutes or the full 24 minutes."""
        self.range = "all" if self.range == "key" else "key"
        self._draw_timeline()
        self._refresh_buttons()
        self.update()

    def toggle_tab(self) -> None:
        """Right-hand panel: radio and event log, or prevention analysis."""
        self.tab, self.an_scroll, self._log_key = ("analysis" if self.tab == "log" else "log"), 0, None
        self._refresh_buttons()
        self.update()

    def jump_scene(self, step: int) -> None:
        """Go to 3 s before the next (step > 0) or previous key scene and show its name."""
        times = [(self.sc.scene_time(k), k) for k in SCENES]
        if step > 0:
            cand = [x for x in times if x[0] - 3 > self.t + 0.5]
            pick = cand[0] if cand else times[-1]
        else:
            cand = [x for x in times if x[0] - 3 < self.t - 0.5]
            pick = cand[-1] if cand else times[0]
        self.range = "key" if KEY_RANGE[0] < pick[0] < KEY_RANGE[1] else "all"
        self.toast, self.toast_until = self.S["scenes"][pick[1]], time.perf_counter() + 3.0
        self._draw_timeline()
        self._refresh_buttons()
        self.seek(pick[0] - 3)

    def _refresh_buttons(self) -> None:
        """Update the button labels and highlight the active mode, view and play state."""
        S, b = self.S, getattr(self, "buttons", None)
        if not b:
            return
        self._full = True
        b["play"].label.set_text(S["pause"] if self.playing else S["play"])
        b["speed"].label.set_text(f"{S['speed']} {self.speed:g}×")
        b["range"].label.set_text(S["range_key"] if self.range == "key" else S["range_all"])
        b["tab"].label.set_text(S["tab_analysis"] if self.tab == "log" else S["tab_log"])
        active = {"real": self.sc.mode == "real", "whatif": self.sc.mode == "whatif", "play": self.playing,
                  **{v: self.view == v for v in VIEWS}}
        for key, on in active.items():
            c = ACTIVE if on else "#101923"
            b[key].color, b[key].hovercolor = c, "#27616B" if on else "#1A2A3A"
            b[key].ax.set_facecolor(c)
            b[key].label.set_color(COL["gnd"] if on else INK)

    # ================================================================ drawing one frame
    def _view_box(self, st) -> tuple:
        """Map extent for the current view: (centre x, centre y, half width, half height) in metres.

        The half width follows the aspect ratio of the axes, so the map is never stretched.
        """
        bb = self.ax.get_window_extent()
        ratio = bb.width / max(1.0, bb.height)
        if self.view == "airport":
            c, hh = np.array([-744.0, 273.0]), 2300.0
        elif self.view == "cross":                    # from the 4L threshold to the J crossing and the K junction
            c, hh = np.array([20.0, -1210.0]), 900.0
        else:
            s = st["AAL106" if self.view == "follow_aal" else "DAL1943"]
            c, hh = np.array([s.x, s.y]), 230.0
        hh *= self.zoom
        if not self.view.startswith("follow"):
            c = c + self.pan
        return c[0], c[1], hh * ratio, hh

    def update(self) -> None:
        """Draw one frame: push the state (self.t, mode, view) onto every screen element.

        Order of work:
            1. sample both aircraft at time t (Scenario.sample)
            2. set the map extent and choose which labels are visible
            3. aircraft outlines, name tags, trails
            4. separation line, runway entrance lights, radio beams and phrases
            5. alert rings and header chips
            6. TKG monitor panel (Scenario.monitor_status)
            7. clock, timeline cursor, log or analysis panel
            8. hand over to _paint()
        """
        sc, S, t = self.sc, self.S, self.t
        st = {cs: sc.sample(cs, t) for cs in AIRCRAFT}
        cx, cy, hw, hh = box = self._view_box(st)
        moved = box != self._box
        if moved:                                     # touch the axes and label visibility only when the extent changed
            self._box = box
            self.ax.set_xlim(cx - hw, cx + hw), self.ax.set_ylim(cy - hh, cy + hh)
            minor = 2 * hh < 2400
            for text, x, y, major in self.map_labels:
                text.set_visible((major or minor) and abs(x - cx) < hw and abs(y - cy) < hh)
            if not self.view.startswith("follow"):
                self._full = True                     # a fixed view keeps the map in the background, so redraw the background
        k = max(1.0, 0.035 * 2 * hw / 53.0)           # draw aircraft larger in wide views
        pt_per_m = self.ax.get_window_extent().height / (2 * hh) * 72 / self.fig.dpi
        self.scale_text.set_text(S["aircraft_scale"].format(k=k) if k > 1.05 else "")

        # --- aircraft, name tags, trails (last 120 s)
        for cs in AIRCRAFT:
            s, P = st[cs], self.planes[cs]
            hr = math.radians(s.heading)
            # heading is clockwise from north, so forward = (sin, cos) and right = (cos, -sin)
            fwd, right = np.array([math.sin(hr), math.cos(hr)]), np.array([math.cos(hr), -math.sin(hr)])
            for name, patch in P["patch"].items():
                sh = P["shape"][name]
                # rotate the outline to the heading, scale it by k and move it to the nose position
                patch.set_xy(np.array([s.x, s.y]) + k * (sh[:, :1] * right + sh[:, 1:] * fwd))
            # The tag hangs from the fuselage centre, far enough not to cover the aircraft (AAL above, DAL below)
            mid = np.array([s.x, s.y]) - fwd * 0.5 * SPEC[cs]["len"] * k
            rel_y = (mid[1] - (cy - hh)) / (2 * hh)                 # height within the map (0 bottom, 1 top)
            if rel_y < 0.18:                                        # near an edge: flip the tag inward,
                P["side"] = 1
            elif rel_y > 0.84:
                P["side"] = -1
            elif 0.26 < rel_y < 0.76:                               # well inside again: back to its usual side
                P["side"] = 1 if cs == "AAL106" else -1
            side = P["side"]
            off = (0.5 * max(SPEC[cs]["len"], SPEC[cs]["span"]) * k * pt_per_m + 10) * side
            for key in ("label", "say"):
                P[key].set_va("bottom" if side > 0 else "top")
            P["label"].xy, P["label"].xyann = tuple(mid), (0, off)
            P["label"].set_text(f"{cs}  {rnd(s.speed)} kt\n{sc.where(cs, t)}")
            P["say"].xy, P["say"].xyann = tuple(mid), (0, off + math.copysign(40, off))
            P["say"].set_visible(False)
            P["trail"].set_data(*sc.positions(cs, np.maximum(0.0, t - 120 + np.arange(121.0))).T)
            P["ring"].center = tuple(mid)
            P["ring"].set_radius(SPEC[cs]["len"] * 0.75 * k)

        # --- separation between the two aircraft
        a, d = st["AAL106"], st["DAL1943"]
        sep = math.hypot(a.x - d.x, a.y - d.y)
        show = 1225 < t < 1300
        self.sep_line.set_visible(show)
        self.sep_text.set_visible(show and sep * pt_per_m > 190)   # skip the label when they are close on screen (the header chip has it)
        if show:
            self.sep_line.set_data([a.x, d.x], [a.y, d.y])
            self.sep_text.set_position(((a.x + d.x) / 2, (a.y + d.y) / 2))
            self.sep_text.set_text(S["separation"].format(ft=fmt_ft(sep)))

        # --- runway entrance lights (actual record, 20:44:40 to 20:45:07)
        rel = sc.rel_on(t)
        self.rel_dots.set_color("#FF3B3B" if rel else "#3A1010")
        self.rel_halo.set_visible(rel)

        # --- radio calls in progress: a line from the tower to the aircraft and a short phrase
        for b in self.beams:
            b.set_visible(False)
        bi = 0
        for c in sc.comms:
            if t < c.t or t > c.t + c.dur:
                continue
            ac = c.frm if c.frm in AIRCRAFT else c.to if c.to in AIRCRAFT else None
            if ac is None or c.kind in ("event", "tkg", "alert"):
                continue
            s, fade = st[ac], 1 - (t - c.t) / c.dur
            if bi < len(self.beams) and c.kind != "company":
                b = self.beams[bi]
                bi += 1
                b.set_data([self.rp.tower[0], s.x], [self.rp.tower[1], s.y])
                b.set_color(COL[c.kind]), b.set_alpha(0.35 + 0.6 * fade), b.set_visible(True)
            if c.tag or c.kind == "company":
                say = self.planes[ac]["say"]
                say.set_text(c.tag or S["company_tag"]), say.set_color(COL[c.kind]), say.set_visible(True)

        # --- alert: flashing red rings around both aircraft, header status chip
        alert = sc.active_alert(t)
        flash = alert is not None and int((t - alert.t) * 3) % 2 == 0     # 1.5 flashes per second
        for cs in AIRCRAFT:
            self.planes[cs]["ring"].set_visible(flash)
        self.chip_sep.set_text(f"{S['sep']} {fmt_ft(sep)} ft")
        self.chip_dal.set_text(f"DAL1943 {rnd(d.speed)} kt")
        self.chip_aal.set_text(f"AAL106 {rnd(a.speed)} kt")
        status = (alert.chip or S["asde_alert"]) if alert else S["rel_on"] if rel else \
            S["whatif_chip"] if sc.mode == "whatif" else S["asde_normal"]
        self.chip_status.set_text(status)
        self.chip_status.set_color(COL["alert"] if alert else MUTED)
        self.chip_status.set_fontweight("bold" if alert else "normal")
        box = self.chip_status.get_bbox_patch()
        box.set_edgecolor(COL["alert"] if alert else LINE), box.set_facecolor("#3A1216" if alert else "#101923")

        # --- TKG monitor panel: valid instruction, readback, distance off route, verdict
        ms = sc.monitor_status(t, a)
        inst, rb = ms.instruction, ms.readback
        self.mon_val["mon_inst"].set_text(inst.attrs.get("label", inst.obj) if inst else S["none"])
        self.mon_val["mon_from"].set_text(f"{fmt_clock(inst.start)} –" if inst else "–")
        self.mon_val["mon_rb"].set_text(rb.attrs["label"] if rb else "–")
        self.mon_val["mon_off"].set_text(f"{rnd(ms.deviation_m)} m  {S['mon_limit'].format(m=rnd(sc.monitor.limit_m))}")
        state = {"ok": S["st_ok"], "warn": S["st_warn"],
                 "bad": S["st_bad_whatif"] if sc.mode == "whatif" else S["st_bad_real"]}[ms.level]
        self.mon_state.set_text(state), self.mon_state.set_color(STATE_COL[ms.level])
        self.mon_state.get_bbox_patch().set_edgecolor(STATE_COL[ms.level])

        # --- clock, timeline cursor, right-hand panel, toast message
        self.clock.set_text(fmt_clock(t))
        self.clock_z.set_text(f"EST · {fmt_zulu(t)}")
        self.tl_cursor.set_xdata([t, t])
        # index of the latest call at or before t; the panel is rebuilt only when it changes
        now = max((i for i, c in enumerate(sc.comms) if c.t <= t + 0.01), default=-1)
        key = (self.tab, sc.mode, now if self.tab == "log" else self.an_scroll)
        if key != self._log_key:
            self._log_key = key
            self._draw_log(now) if self.tab == "log" else self._draw_analysis()
        toast = time.perf_counter() < self.toast_until
        self.toast_text.set_visible(toast)
        if toast:
            self.toast_text.set_text(self.toast)
        self._paint()

    # ================================================================ right-hand panel
    def _clear_log(self, title: str) -> None:
        """Remove the panel's current rows and set its title."""
        for art in self.log_artists:
            art.remove()
        self.log_artists = []
        self.log_title.set_text(title)
        self._full = True

    def _draw_log(self, now: int) -> None:
        """Radio and event log.

        Shows the current row highlighted, the two rows before it, and the rows that
        follow (dimmed) until the panel is full.
        """
        from matplotlib.patches import Rectangle
        S, ax, comms = self.S, self.ax_log, self.sc.comms
        self._clear_log(S["tab_log"])
        lh, y = 0.0335, 0.925
        add = self.log_artists.append
        # start two rows before the current one and stop when the panel is full
        for i in range(max(0, now - 2), len(comms)):
            c = comms[i]
            body = textwrap.wrap(c.text, self.wrap)
            quote = textwrap.wrap("“" + c.quote + "”", self.wrap) if c.quote else []
            h = (1 + len(body) + len(quote)) * lh + 0.026
            if y - h < 0.0:
                break
            alpha = 0.42 if i > now else 1.0
            col = COL.get(c.kind, COL["event"])
            if i == now or c.prov == "CF":
                add(ax.add_patch(Rectangle((0.008, y - h + 0.006), 0.984, h - 0.004, lw=0, zorder=1,
                                           fc="#16283A" if i == now else "#0F2A22", alpha=1.0 if i == now else 0.7)))
            if i == now:
                add(ax.add_patch(Rectangle((0.008, y - h + 0.006), 0.008, h - 0.004, fc=col, lw=0, zorder=2)))
            add(ax.text(0.03, y - lh * 0.5, fmt_clock(c.t), color=MUTED, fontsize=8, family="monospace", va="center", alpha=alpha))
            if c.approx:
                add(ax.text(0.03, y - lh * 1.4, S["approx"], color=MUTED, fontsize=6.5, va="center", alpha=alpha))
            tag = ax.text(0.185, y - lh * 0.5, S["kind"][c.kind], color=col, fontsize=7, fontweight="bold", va="center",
                          family="monospace", alpha=alpha, bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=col, lw=0.8, alpha=alpha))
            add(tag)
            who, wcol = self._who(c)
            x_who = 0.215 + 0.0125 * len(S["kind"][c.kind])
            add(ax.text(x_who, y - lh * 0.5, who, color=wcol, fontsize=8, va="center", alpha=alpha))
            yy = y - lh * 1.5
            for line in body:
                add(ax.text(0.185, yy, line, color=INK, fontsize=8.3, va="center", alpha=alpha))
                yy -= lh
            for line in quote:
                add(ax.text(0.185, yy, line, color="#B9C7D9", fontsize=8.3, fontstyle="italic", va="center", alpha=alpha))
                yy -= lh
            src = S["prov"][c.prov] if c.prov in ("CF", "EST") else \
                f"{S['quote_src'] if c.quote else S['summary_src']} · {S['prov'][c.prov]}"
            add(ax.text(0.185, yy + lh * 0.18, src, color=MUTED, fontsize=6.5, va="center", alpha=alpha))
            y -= h

    def _who(self, c) -> tuple:
        """Sender and receiver text for a log row, with the colour of the aircraft involved."""
        S = self.S
        name = lambda p: S["party"].get(p, p)
        if c.kind == "event":
            return c.frm, COL["aal"] if c.frm == "AAL106" else COL["dal"]
        if c.kind == "tkg":
            return S["estimate"], INK
        ac = c.frm if c.frm in AIRCRAFT else c.to
        return f"{name(c.frm)} → {name(c.to)}", {"AAL106": COL["aal"], "DAL1943": COL["dal"]}.get(ac, INK)

    def _draw_analysis(self) -> None:
        """Prevention analysis: what-if figures, assumptions and limits. Scrolls with the mouse wheel."""
        S, ax, v = self.S, self.ax_log, self.sc.analysis_values()
        self._clear_log(S["tab_analysis"])
        w = self.wrap + 12
        lines: List[tuple] = []                       # (text, kind)
        head = lambda s: lines.extend([("", "p"), (s, "h")])
        para = lambda s: lines.extend((ln, "p") for ln in textwrap.wrap(s, w))
        bullets = lambda items: [lines.extend((("• " if j == 0 else "  ") + ln, "p")
                                              for j, ln in enumerate(textwrap.wrap(it.format(**v), w - 2))) for it in items]
        head(S["an_conclusion_h"]), para(S["an_conclusion"])
        head(S["an_voice_h"]), para(S["an_voice"])
        head(S["an_tracks_h"])
        for tm, actual, whatif in S["an_rows"]:
            lines.append((tm.format(**v), "t"))
            for label, cell in ((S["an_cols"][1], actual), (S["an_cols"][2], whatif)):
                if cell:
                    lines.extend(("    " + ln, "p") for ln in textwrap.wrap(f"{label}: {cell.format(**v)}", w - 4))
        lines.append(("", "p"))
        bullets(S["an_bullets"])
        head(S["an_assume_h"]), bullets(S["an_assume"])
        head(S["an_limits_h"]), bullets(S["an_limits"])
        lh, rows = 0.031, 29
        self.an_scroll = max(0, min(self.an_scroll, len(lines) - rows))
        style = {"h": dict(color=COL["gnd"], fontsize=8.8, fontweight="bold"),
                 "t": dict(color=COL["twr"], fontsize=8, family="monospace"), "p": dict(color=INK, fontsize=8)}
        for j, (text, kind) in enumerate(lines[self.an_scroll + 1:self.an_scroll + 1 + rows]):
            self.log_artists.append(ax.text(0.035, 0.925 - j * lh, text, va="center", **style[kind]))
        if len(lines) - 1 > rows:
            more = "▲▼" if 0 < self.an_scroll < len(lines) - rows else "▼" if self.an_scroll == 0 else "▲"
            self.log_artists.append(ax.text(0.97, 0.972, more, color=MUTED, fontsize=8, ha="right", va="center"))

    # ================================================================ timeline
    def _span(self) -> tuple:
        """Start and end time of the timeline range in use."""
        return KEY_RANGE if self.range == "key" else (0.0, self.rp.t_end)

    def _draw_timeline(self) -> None:
        """Rebuild the timeline: time grid, coloured bands and one tick per radio call or event."""
        from matplotlib.patches import Rectangle
        if not hasattr(self, "ax_tl"):
            return
        ax, sc = self.ax_tl, self.sc
        for art in self.tl_static:
            art.remove()
        self.tl_static = []
        self._full = True
        add = self.tl_static.append
        a, b = self._span()
        ax.set_xlim(a, b)
        step = 30 if self.range == "key" else 120
        for tt in np.arange(math.ceil(a / step) * step, b + 1, step):
            add(ax.axvline(tt, color=LINE, lw=1, zorder=1))
            add(ax.text(tt + (b - a) * 0.002, 0.09, fmt_clock(tt)[:8 if self.range == "key" else 5], color=MUTED,
                        fontsize=7.5, family="monospace", va="center", clip_on=True))
        band = lambda t0, t1, col, y, h, al: add(ax.add_patch(Rectangle((t0, y), t1 - t0, h, fc=col, alpha=al, lw=0, zorder=2)))
        if sc.mode == "real":
            band(1230, 1283, COL["dal"], 0.83, 0.12, 0.35)     # DAL1943 takeoff roll to stop
            band(1240, 1262, COL["aal"], 0.67, 0.12, 0.45)     # AAL106 hold line to clear of runway
        else:
            band(sc.t_alert, sc.whatif.all_stopped_t(), COL["tkg"], 0.67, 0.28, 0.40)
        for c in sc.comms:
            if a <= c.t <= b:
                big = c.kind in ("alert", "tkg") or c.key
                add(ax.vlines(c.t, 0.22, 0.60 if big else 0.47, color=COL.get(c.kind, COL["event"]), lw=2.4 if big else 1.4, zorder=3))

    # ================================================================ input
    def _on_key(self, e) -> None:
        """Keyboard shortcuts (the list is printed at the bottom of the window)."""
        k = e.key or ""
        if k == " ":
            self.toggle_play()
        elif k in ("right", "left", "shift+right", "shift+left"):
            self.seek(self.t + (1 if "shift" in k else 5) * (1 if "right" in k else -1))
        elif k in ("1", "2", "3", "4"):
            self.set_view(VIEWS[int(k) - 1])
        elif k == "m":
            self.set_mode("whatif" if self.sc.mode == "real" else "real")
        elif k == "r":
            self.toggle_range()
        elif k == "a":
            self.toggle_tab()
        elif k in (".", ">"):
            self.jump_scene(+1)
        elif k in (",", "<"):
            self.jump_scene(-1)
        elif k in ("+", "="):
            self.cycle_speed(+1)
        elif k in ("-", "_"):
            self.cycle_speed(-1)

    def _on_scroll(self, e) -> None:
        """Mouse wheel: zoom the map, or scroll the analysis panel."""
        if e.inaxes is self.ax:                       # map: zoom in or out
            self.zoom = float(min(4.0, max(0.15, self.zoom * (0.85 if e.button == "up" else 1 / 0.85))))
            self.update()
        elif e.inaxes is self.ax_log and self.tab == "analysis":
            self.an_scroll = max(0, self.an_scroll + (-3 if e.button == "up" else 3))
            self.update()

    def _on_press(self, e) -> None:
        """Mouse press: seek on the timeline, or start dragging the map."""
        if e.inaxes is self.ax_tl and e.xdata is not None:
            self._drag = ("tl",)
            self.seek(e.xdata)
        elif e.inaxes is self.ax and not self.view.startswith("follow"):
            self._drag = ("map", e.x, e.y, self.pan.copy())

    def _on_motion(self, e) -> None:
        """Mouse drag: keep seeking on the timeline, or pan the map."""
        if not self._drag:
            return
        if self._drag[0] == "tl":
            if e.inaxes is self.ax_tl and e.xdata is not None:
                self.seek(e.xdata)
        elif e.x is not None:                         # dragging the map: screen pixels to metres
            _, x0, y0, pan0 = self._drag
            bb = self.ax.get_window_extent()
            lo, hi = self.ax.get_ylim()
            m_per_px = (hi - lo) / max(1.0, bb.height)
            self.pan = pan0 - np.array([e.x - x0, e.y - y0]) * m_per_px
            self.update()

    def _on_release(self, _e) -> None:
        """Mouse release: end the drag."""
        self._drag = None

    # ================================================================ playback loop
    def _tick(self) -> None:
        """Timer callback, about 30 times a second.

        Advances the clock by real elapsed time multiplied by the speed, then redraws.
        """
        now = time.perf_counter()
        # real time since the last tick, capped so that a stall does not make the replay jump
        dt, self._last = min(0.5, now - self._last), now
        if not self.playing:
            if self.toast_text.get_visible() and now >= self.toast_until:
                self.update()
            return
        self.t += dt * self.speed
        if self.t >= self.rp.t_end:
            self.t = self.rp.t_end
            self.set_playing(False)
        self.update()

    def _paint(self) -> None:
        """Put the frame on screen.

        When possible it restores the saved background and redraws only the moving
        elements; otherwise it asks for a full redraw.
        """
        if not self.interactive:
            return                                    # when saving to a file, savefig draws everything
        c = self._canvas
        if self._full or self._bg is None or not c.supports_blit:
            if not self._draw_pending:                # ask only once so redraw requests do not pile up
                self._draw_pending = True
                c.draw_idle()
            return
        # fast path: saved background + moving elements, then copy the result to the screen
        r = c.get_renderer()
        c.restore_region(self._bg)
        if self.view.startswith("follow"):            # in a follow view the map itself moves, so redraw the map too
            self.ax.draw(r)
        for art in self._dyn:
            art.draw(r)
        c.blit(self.fig.bbox)
        c.flush_events()

    def _on_draw(self, e) -> None:
        """Runs right after a full redraw: save the result as the background, then draw the moving elements on top."""
        if e.canvas is not self._canvas:
            return
        self._bg = e.canvas.copy_from_bbox(self.fig.bbox)
        self._full = self._draw_pending = False
        for art in self._dyn:
            art.draw(e.renderer)

    def _on_resize(self, _e) -> None:
        """Window resized: drop the saved background and redraw."""
        self._bg, self._full = None, True
        self.update()

    def close(self) -> None:
        """Stop the timer and close the window."""
        if self.interactive:
            self.timer.stop()
        plt.close(self.fig)

    # ================================================================ saving to files
    def snapshot(self, t: float, path: str, dpi: int = 130) -> None:
        """Save the frame at time t as an image."""
        self.t = float(t)
        self.update()
        self.fig.savefig(path, dpi=dpi, facecolor=self.fig.get_facecolor())

    def export(self, path: str, t0: float, t1: float, fps: int = 10, speed: float = 1.0, dpi: int = 80) -> int:
        """Save the span t0 to t1 as a GIF (.gif) or a video (.mp4, needs ffmpeg).

        Returns the number of frames written.
        """
        from matplotlib import animation
        if path.lower().endswith(".gif"):
            writer = animation.PillowWriter(fps=fps)
        elif animation.writers.is_available("ffmpeg"):
            writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
        else:
            raise SystemExit("ffmpeg is not installed: use a .gif file name, or install ffmpeg for .mp4")
        n = 0
        with writer.saving(self.fig, path, dpi):
            # one frame every speed / fps seconds of replay time
            for t in np.arange(t0, t1 + 1e-9, speed / fps):
                self.t = float(t)
                self.update()
                writer.grab_frame(facecolor=self.fig.get_facecolor())
                n += 1
        return n


# ==================================================================== start-up
def fit_scale(fig) -> float:
    """Factor (0 to 1) by which to shrink the window so it fits the screen; 1 if the screen size is unknown."""
    try:
        win = getattr(fig.canvas.manager, "window", None)
        if hasattr(win, "winfo_screenwidth"):                     # Tk window
            sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
            fw, fh = fig.canvas.get_width_height(physical=True)
        elif hasattr(win, "screen"):                              # Qt window
            g = win.screen().availableGeometry()
            sw, sh = g.width(), g.height()
            fw, fh = fig.canvas.get_width_height()
        elif sys.platform == "darwin":                            # native macOS window
            import ctypes
            import ctypes.util
            cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            for fn in (cg.CGDisplayPixelsWide, cg.CGDisplayPixelsHigh):
                fn.argtypes, fn.restype = [ctypes.c_uint32], ctypes.c_size_t
            d = cg.CGMainDisplayID()
            sw, sh = cg.CGDisplayPixelsWide(d), cg.CGDisplayPixelsHigh(d)
            fw, fh = fig.canvas.get_width_height()
        else:
            return 1.0
        return float(min(1.0, 0.96 * sw / fw, 0.86 * sh / fh))    # leave room for the title bar and the taskbar
    except Exception:
        return 1.0


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description="KJFK runway incursion replay (13 Jan 2023), Python version")
    p.add_argument("--mode", choices=("real", "whatif"), default="real", help="actual record or what-if scenario")
    p.add_argument("--view", choices=VIEWS, default="cross", help="map view")
    p.add_argument("--at", metavar="HH:MM:SS", help="start time, e.g. 20:44:10")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (default: 1)")
    p.add_argument("--scale", type=float, default=None, metavar="K",
                   help="window size factor, e.g. 0.8 (default: fit the screen automatically)")
    p.add_argument("--no-fix", action="store_true", help="use the HTML demo's data exactly, without the two corrections")
    p.add_argument("--report", action="store_true", help="print the TKG analysis and facts, then exit")
    p.add_argument("--snapshot", nargs=2, metavar=("HH:MM:SS", "PNG"), help="save one frame to an image and exit")
    p.add_argument("--export", metavar="FILE", help="save a clip (.gif, or .mp4 with ffmpeg) and exit")
    p.add_argument("--from", dest="t_from", default="20:44:05", metavar="HH:MM:SS", help="clip start (default 20:44:05)")
    p.add_argument("--to", dest="t_to", default="20:45:30", metavar="HH:MM:SS", help="clip end (default 20:45:30)")
    p.add_argument("--fps", type=int, default=10, help="clip frames per second (default: 10)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Entry point.

    1. load the data and build the Scenario (TKG, monitor, what-if)
    2. --report: print and exit
    3. choose the matplotlib backend and the fonts
    4. build the window, scaled to fit the screen, and apply the options
    5. show the window, or save a snapshot or a clip
    """
    global plt
    args = parse_args(argv)
    # data -> Replay -> Scenario (builds the TKG, finds the alert time, prepares the what-if)
    scenario = Scenario(Replay.load(apply_fixes=not args.no_fix))
    if args.report:
        print(scenario.report())
        return 0

    headless = bool(args.snapshot or args.export)
    if headless:
        matplotlib.use("Agg")                         # no window, files only
    import matplotlib.pyplot as plt_
    plt = plt_
    plt.rcParams["toolbar"] = "None"
    plt.rcParams["font.family"] = ["DejaVu Sans"]     # bundled with matplotlib, so it looks the same on every computer
    plt.rcParams["font.monospace"] = ["DejaVu Sans Mono"]
    for key in list(plt.rcParams):                    # clear matplotlib's default shortcuts (s = save, arrows, ...) so ours do not clash
        if key.startswith("keymap.") and key not in ("keymap.quit", "keymap.fullscreen"):
            plt.rcParams[key] = []

    app = ReplayApp(scenario, interactive=not headless, dpi=round(100 * (args.scale or 1.0)))
    if not headless and args.scale is None:           # if the window is larger than the screen, rebuild it scaled down
        k = fit_scale(app.fig)
        if k < 0.97:
            app.close()
            app = ReplayApp(scenario, interactive=True, dpi=round(100 * k))
    app.speed = args.speed if args.speed > 0 else 1.0
    app.view = args.view
    if args.mode == "whatif":
        app.set_mode("whatif", jump=not (args.at or headless))
    if args.at:
        app.t = parse_clock(args.at)
    app._refresh_buttons()

    if args.snapshot:
        app.snapshot(parse_clock(args.snapshot[0]), args.snapshot[1])
        print("saved", args.snapshot[1])
    elif args.export:
        n = app.export(args.export, parse_clock(args.t_from), parse_clock(args.t_to), fps=args.fps, speed=app.speed)
        print(f"saved {args.export} ({n} frames)")
    else:
        app.update()
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
