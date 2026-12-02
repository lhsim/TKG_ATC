# -*- coding: utf-8 -*-
"""
replay_core.py - replay data and time arithmetic (no screen code)

MODULE ROLE
    The data layer. It loads the JSON file, keeps it in typed structures and
    answers "where was this aircraft at time t?". It knows nothing about the
    TKG and nothing about drawing.

    Incident: JFK runway incursion, 13 January 2023, AAL106 (B777) and
    DAL1943 (B737), NTSB DCA23LA125.

WHAT IS IN THIS FILE
    FT, KT, T0_SECONDS, KEY_RANGE, AIRCRAFT, SPEC      constants
    fmt_clock, fmt_zulu, parse_clock, fmt_ft           time and unit formatting
    State      aircraft state at one instant (x, y, heading, speed)
    Comm       one radio call or event
    Replay     the whole dataset
        load()             read data/replay.json
        sample_raw()       interpolate a track at time t
        positions_raw()    many positions at once (for trails)
        where_raw()        place name at time t
        comm_by_key()      find a call by its scene key
        _fix_*()           two corrections applied on load

USED BY
    tkg_monitor.py   builds the TKG and the what-if on top of Replay
    kjfk_replay.py   uses the constants and the formatting functions

CONVENTIONS
    coordinates   x = metres east of the airport reference point, y = metres north
    heading       degrees clockwise from north
    time t        seconds since 20:24:00 EST (t = 1242 is 20:44:42)
    tracks        rows of [t, x, y, heading, speed_kt], one every 0.5 s

    The tracks are not raw ADS-B. They are reconstructed from the times,
    distances and speeds in the NTSB performance study, laid onto a 2017
    X-Plane taxiway network.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

FT = 0.3048                       # 1 ft = 0.3048 m
KT = 0.514444                     # 1 kt = 0.514444 m/s
T0_SECONDS = 20 * 3600 + 24 * 60  # t = 0 is 20:24:00 EST
KEY_RANGE = (1170.0, 1350.0)      # the critical 3 minutes: 20:43:30 to 20:46:30
AIRCRAFT = ("AAL106", "DAL1943")
DATA_DIR = Path(__file__).resolve().parent / "data"

# aircraft data (used for the drawing size and for labels)
SPEC = {
    "AAL106": {"type": "Boeing 777-200 (N754AN)", "len": 63.7, "span": 60.9, "color": "#F28C28",
               "route": "JFK → London Heathrow"},
    "DAL1943": {"type": "Boeing 737-900ER (N914DU)", "len": 42.1, "span": 35.8, "color": "#4DA3FF",
                "route": "JFK → Santo Domingo"},
}


# ---------------------------------------------------------------- time formatting
def fmt_clock(t: float) -> str:
    """Replay time t (seconds) -> 'HH:MM:SS' in EST."""
    s = max(0, int(round(t))) + T0_SECONDS
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_zulu(t: float) -> str:
    """Replay time t (seconds) -> 'HH:MM:SSZ' (UTC = EST + 5 h)."""
    s = max(0, int(round(t))) + T0_SECONDS + 5 * 3600
    return f"{s // 3600 % 24:02d}:{s % 3600 // 60:02d}:{s % 60:02d}Z"


def parse_clock(text: str) -> float:
    """'20:44:42' or '20:44' -> replay time t (seconds). A bare number is taken as t."""
    text = text.strip()
    if ":" not in text:
        return float(text)
    parts = [float(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2] - T0_SECONDS


def fmt_ft(metres: float) -> str:
    """Metres -> feet as text with thousands separators, e.g. '1,038'."""
    return f"{int(round(metres / FT)):,}"


# ---------------------------------------------------------------- data structures
@dataclass
class State:
    """Aircraft state at one instant."""
    x: float
    y: float
    heading: float   # degrees, clockwise from north
    speed: float     # kt


@dataclass
class Comm:
    """One radio call or event."""
    t: float
    kind: str                 # gnd | twr | pilot | company | alert | event | tkg
    frm: str
    to: Optional[str]
    text: str                 # summary sentence
    quote: Optional[str]      # wording quoted by the NTSB (None if not quoted)
    prov: str                 # source code: AIR | ATC | PERF | CF (what-if) | EST (estimate)
    approx: bool              # True if the time is approximate
    dur: float                # seconds it stays active on screen
    key: Optional[str] = None  # name used for scene jumps
    tag: Optional[str] = None  # short phrase shown above the aircraft
    chip: Optional[str] = None  # header status chip text when this is an alert


@dataclass
class Replay:
    """The whole replay dataset. Build it with Replay.load()."""
    dt: float
    t_end: float
    meta: dict
    runways: List[dict]
    taxi_segments: np.ndarray           # (N, 4) = x1, y1, x2, y2
    taxi_names: List[str]               # taxiway name of each segment
    labels: List[Tuple[str, float, float]]
    gates: np.ndarray
    tower: Tuple[float, float]          # symbolic position
    hold: List[dict]                    # hold lines: {'p': [x, y], 'h': heading}
    rels: np.ndarray                    # runway entrance light (REL) positions
    rel_on: float
    rel_off: float
    routes: Dict[str, np.ndarray]       # 'aalAssigned' (cleared route), 'aalActual' (actual route)
    tracks: Dict[str, np.ndarray]       # callsign -> (M, 5) track table
    where_tbl: Dict[str, List[Tuple[float, str]]]
    comms: List[Comm]
    fixes: List[str] = field(default_factory=list)   # descriptions of the corrections applied

    # ------------------------------------------------------------ loading
    @classmethod
    def load(cls, apply_fixes: bool = True, path: Optional[Path] = None) -> "Replay":
        """Read data/replay.json into a Replay.

        apply_fixes  apply the two data corrections below (default True)
        path         read this file instead
        """
        path = Path(path) if path else DATA_DIR / "replay.json"
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        segs = np.asarray(d["seg"], dtype=float).reshape(-1, 5)
        rp = cls(
            dt=float(d["meta"]["dt"]),
            t_end=float(d["meta"]["tEnd"]),
            meta=d["meta"],
            runways=d["runways"],
            taxi_segments=segs[:, :4],
            taxi_names=[d["names"][int(i)] for i in segs[:, 4]],
            labels=[(n, float(x), float(y)) for n, x, y in d["labels"]],
            gates=np.asarray(d["gates"], dtype=float),
            tower=(float(d["tower"][0]), float(d["tower"][1])),
            hold=d["hold"],
            rels=np.asarray(d["rels"], dtype=float),
            rel_on=float(d["relOn"]),
            rel_off=float(d["relOff"]),
            routes={k: np.asarray(v, dtype=float) for k, v in d["routes"].items()},
            tracks={cs: np.asarray(v, dtype=float) for cs, v in d["tracks"].items()},
            where_tbl={cs: [(float(t), s) for t, s in v] for cs, v in d["where"].items()},
            comms=[Comm(t=float(c["t"]), kind=c["kind"], frm=c["frm"], to=c.get("to"), text=c["text"],
                        quote=c.get("q"), prov=c["prov"], approx=bool(c.get("approx")), dur=float(c["dur"]),
                        key=c.get("key"), tag=c.get("tag")) for c in d["comms"]],
        )
        if apply_fixes:
            rp._fix_hold_line_label()
            rp._fix_dal_after_stop()
        return rp

    # ------------------------------------------------------------ interpolation
    def sample_raw(self, cs: str, t: float) -> State:
        """State at time t, linearly interpolated from the recorded track (heading takes the shorter way round)."""
        tr = self.tracks[cs]
        # row just before t; f is how far t lies between that row and the next (0 to 1)
        k = min(len(tr) - 2, max(0, int(t // self.dt)))
        a, b = tr[k], tr[k + 1]
        f = min(1.0, max(0.0, (t - a[0]) / self.dt))
        dh = b[3] - a[3]
        if dh > 180:
            dh -= 360
        if dh < -180:
            dh += 360
        return State(x=float(a[1] + (b[1] - a[1]) * f), y=float(a[2] + (b[2] - a[2]) * f),
                     heading=float((a[3] + dh * f + 360) % 360), speed=float(a[4] + (b[4] - a[4]) * f))

    def positions_raw(self, cs: str, ts: np.ndarray) -> np.ndarray:
        """Positions at many times at once -> array of shape (len(ts), 2). Used to draw trails."""
        tr = self.tracks[cs]
        ts = np.clip(ts, tr[0, 0], tr[-1, 0])
        return np.column_stack([np.interp(ts, tr[:, 0], tr[:, 1]), np.interp(ts, tr[:, 0], tr[:, 2])])

    def where_raw(self, cs: str, t: float) -> str:
        """Name of the place the aircraft is at time t, e.g. 'J (before 4L hold line)'."""
        cur = self.where_tbl[cs][0][1]
        for t0, label in self.where_tbl[cs]:
            if t0 <= t:
                cur = label
            else:
                break
        return cur

    def comm_by_key(self, key: str) -> Optional[Comm]:
        """The radio call or event with this scene key (e.g. 'alert'), or None."""
        return next((c for c in self.comms if c.key == key), None)

    # ------------------------------------------------------------ corrections
    # Two inaccuracies found in the HTML demo's data are corrected on load.
    # Turn them off with Replay.load(apply_fixes=False) or the --no-fix option.
    def _fix_hold_line_label(self) -> None:
        """AAL106 place name: tell passing the hold line (20:44:40) from entering the runway (20:44:50).

        The original data says 'on runway 4L' from the moment the hold line is passed,
        but the NTSB record has the nose entering the runway 10 s later, at 20:44:50.
        """
        names = ("J (past the 4L hold line)", "J (on runway 4L)")
        tbl = [(t, s) for t, s in self.where_tbl["AAL106"] if not 1240.0 <= t < 1262.0]
        tbl += [(1240.0, names[0]), (1250.0, names[1])]
        self.where_tbl["AAL106"] = sorted(tbl)
        self.fixes.append("AAL106 label: hold line passed at 20:44:40, on runway 4L from 20:44:50")

    def _fix_dal_after_stop(self) -> None:
        """DAL1943: repair the original track, which reaches 33 kt one second after the stop at 20:45:23.

        The NTSB record is exact only up to the stop; it gives no times for the movement
        after it. Here the aircraft waits until the tower's 'can you clear the runway'
        exchange (about 20:45:35, some 6 s) is over, takes 30 s to roll to the J
        intersection, then follows the original taxi along J. These times are assumed.
        Only the part after the stop changes, so no analysis figure is affected.
        """
        tr = self.tracks["DAL1943"]
        dt = self.dt
        t_stop, t_orig_j = 1283.0, 1300.0      # in the original: time of the stop, time it reaches the J intersection
        t_go, roll_s, ease = 1301.0, 30.0, 4.0  # time it moves again, seconds to reach J, seconds to speed up again at J
        i0, i1 = int(round(t_stop / dt)), int(round(t_orig_j / dt))
        old = tr.copy()                        # keep the original; tr is edited in place
        path = old[i0:i1 + 1, 1:3]             # path from the stop point to the J intersection
        dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))]
        h0 = old[i0, 3]                        # runway heading
        for k in range(i0, len(tr)):
            t = old[k, 0]
            if t <= t_go:                       # stopped, waiting
                tr[k, 1:] = (path[0, 0], path[0, 1], h0, 0.0)
            elif t <= t_go + roll_s:            # ease out and come to rest at the J intersection
                u = (t - t_go) / roll_s
                # smoothstep: the distance grows slowly, then fast, then slowly; v is its rate of change in kt
                s = dist[-1] * (3 * u * u - 2 * u ** 3)
                v = dist[-1] * 6 * u * (1 - u) / roll_s / KT
                tr[k, 1:] = (np.interp(s, dist, path[:, 0]), np.interp(s, dist, path[:, 1]), h0, v)
            else:                               # then the original taxi along J (speeding up over the first `ease` seconds)
                x = t - (t_go + roll_s)
                src = t_orig_j + (x * x / (2 * ease) if x < ease else x - ease / 2)
                j = min(len(old) - 1, int(round(src / dt)))
                f = min(1.0, x / ease)
                dh = (old[j, 3] - h0 + 180) % 360 - 180
                tr[k, 1:] = (np.interp(src, old[:, 0], old[:, 1]), np.interp(src, old[:, 0], old[:, 2]),
                             (h0 + dh * f) % 360 if x < ease else old[j, 3],
                             np.interp(src, old[:, 0], old[:, 4]) * f)
        stopped = "4L (stopped 500 ft short of J)"
        tbl = []
        for t, s in self.where_tbl["DAL1943"]:
            if t < t_stop:
                tbl.append((t, s))
            elif t < t_orig_j:                  # '4L → J'
                tbl += [(t_stop, stopped), (t_go, s)]
            else:                               # 'J → B (toward HB)'
                tbl.append((t_go + roll_s + 0.5, s))
        self.where_tbl["DAL1943"] = tbl
        self.fixes.append("DAL1943 track after the 20:45:23 stop: holds until 20:45:41, then rolls to J (assumed timing)")
