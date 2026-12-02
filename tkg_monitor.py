# -*- coding: utf-8 -*-
"""
tkg_monitor.py - temporal knowledge graph (TKG), conformance monitor and what-if scenario

MODULE ROLE
    The logic layer. It turns radio calls into time-stamped facts, checks at
    every instant whether an aircraft is doing what its valid instruction says,
    and works out what would have happened had an alert been raised.
    It does not depend on the screen code (matplotlib).

THE IDEA IN THREE STEPS
    1. Store each instruction and readback as a fact with a validity interval:
           (AAL106, TAXI_CLEARANCE, CROSS_31L_AT_KILO)  [20:40:13 - ...]
    2. At every time t, query the instruction that is valid now and measure the
       distance between its expected route and the aircraft's actual position.
    3. When the distance exceeds the limit (20 m), add an EXECUTION_MISMATCH
       fact and raise an alert.

WHY IT IS NEEDED
    AAL106 read back "cross 31L at Kilo" correctly. A TKG that only checks
    readbacks sees a MATCH and stays silent. The words were right; the action
    was wrong.

WHAT IS IN THIS FILE
    rnd()                    round half up, like JavaScript's Math.round
    Fact, TemporalKG         the graph: add / valid / query / dump
    INSTRUCTION_RULES, READBACK_RESULT, slug(), build_kg()
                             radio calls -> facts
    MonitorStatus, ConformanceMonitor
                             valid instruction vs. track position -> ok / warn / bad
    WhatIf, Outcome          the assumed reaction chain and its results
    Scenario                 the single object the screen code talks to

USES
    replay_core.py (data and interpolation), strings.py (text)
USED BY
    kjfk_replay.py (through Scenario), test_replay.py
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from replay_core import AIRCRAFT, Comm, Replay, State, fmt_clock, fmt_ft
from strings import STR


def rnd(x: float) -> int:
    """Round half up, to match Math.round in the HTML demo (Python's round() rounds half to even)."""
    return int(math.floor(x + 0.5))


# ============================================================ temporal knowledge graph
@dataclass
class Fact:
    """A temporal quadruple: (subject, predicate, object, validity interval). end=None means still valid."""
    subject: str
    predicate: str
    obj: str
    start: float
    end: Optional[float] = None
    attrs: dict = field(default_factory=dict)

    def valid_at(self, t: float) -> bool:
        """True if the fact holds at time t (start inclusive, end exclusive)."""
        return self.start <= t and (self.end is None or t < self.end)

    def __str__(self) -> str:
        """One line for the report: (subject, predicate, object)  [start - end]."""
        end = fmt_clock(self.end) if self.end is not None else "   …    "
        return f"({self.subject}, {self.predicate}, {self.obj})  [{fmt_clock(self.start)} – {end}]"


class TemporalKG:
    """A very small temporal knowledge graph: a list of facts queried by valid time.

    It has only three operations (add, valid, query) so that the TKG from
    Term Project 1 (ontology-guided readback checking) can be swapped in.
    """

    def __init__(self) -> None:
        """Start with no facts."""
        self.facts: List[Fact] = []

    def add(self, subject: str, predicate: str, obj: str, start: float, end: Optional[float] = None,
            supersede: bool = True, **attrs) -> Fact:
        """Add a fact. With supersede=True, the open fact with the same (subject, predicate) is closed at `start`.

        This encodes the rule that a new instruction replaces the previous one from that moment.
        """
        if supersede:
            cur = self.valid(subject, predicate, start)
            if cur is not None and cur.obj == obj and cur.end is None:
                return cur                      # a repeat of the same content (e.g. the cancellation sent twice) is not a new fact
            for f in self.facts:
                if f.subject == subject and f.predicate == predicate and f.end is None and f.start <= start:
                    f.end = start
        fact = Fact(subject, predicate, obj, start, end, attrs)
        self.facts.append(fact)
        return fact

    def valid(self, subject: str, predicate: str, t: float) -> Optional[Fact]:
        """The most recent fact for (subject, predicate) that is valid at time t, or None."""
        hits = [f for f in self.facts if f.subject == subject and f.predicate == predicate and f.valid_at(t)]
        return max(hits, key=lambda f: f.start) if hits else None

    def query(self, subject: Optional[str] = None, predicate: Optional[str] = None,
              t: Optional[float] = None) -> List[Fact]:
        """All facts matching the given parts (None matches anything)."""
        return [f for f in self.facts
                if (subject is None or f.subject == subject)
                and (predicate is None or f.predicate == predicate)
                and (t is None or f.valid_at(t))]

    def dump(self) -> str:
        """All facts as text, one per line, in time order."""
        return "\n".join(str(f) for f in sorted(self.facts, key=lambda f: (f.start, f.subject)))


# Rules that map a call's short phrase (tag) to a predicate. They cover only the instructions in this incident.
#   (words found in the tag, predicate, object; None = use the tag itself, turned into an identifier)
INSTRUCTION_RULES: List[Tuple[str, str, Optional[str]]] = [
    ("HOLD POSITION", "HOLD_INSTRUCTION", "HOLD_POSITION"),
    ("CANCEL TAKEOFF", "RUNWAY_CLEARANCE", "TAKEOFF_CANCELLED"),
    ("CLEARED FOR TAKEOFF", "RUNWAY_CLEARANCE", None),
    ("LINE UP AND WAIT", "RUNWAY_CLEARANCE", None),
    ("", "TAXI_CLEARANCE", None),               # everything else is a taxi clearance
]

# Readback verdicts, entered here as the NTSB report (AIR-24-01) describes them.
# In a real system the readback checker (Term Project 1) would produce these values.
READBACK_RESULT = {"taxi": "PARTIAL", "cross": "MATCH"}


def slug(tag: str) -> str:
    """'CROSS 31L AT KILO' -> 'CROSS_31L_AT_KILO'."""
    return re.sub(r"[^A-Z0-9]+", "_", tag.upper()).strip("_")


def build_kg(replay: Replay, comms: List[Comm]) -> TemporalKG:
    """Extract instruction and readback facts from a list of radio calls and return the TKG."""
    S = STR
    kg = TemporalKG()
    for i, c in enumerate(comms):
        if c.kind not in ("gnd", "twr") or c.to not in AIRCRAFT or not c.tag:
            continue
        # the first rule whose words appear in the tag decides the predicate
        pred, obj = next((p, o) for needle, p, o in INSTRUCTION_RULES if needle in c.tag)
        attrs = {"tag": c.tag, "source": c.frm, "text": c.text}
        if c.to == "AAL106" and pred == "TAXI_CLEARANCE":
            # the name shown on screen, and the route this instruction implies (a line on the taxiway graph)
            attrs["label"] = {"taxi": S["inst_taxi"], "cross": S["inst_cross"]}.get(c.key, c.tag)
            attrs["expected_route"] = replay.routes["aalAssigned"]
        fact = kg.add(c.to, pred, obj or slug(c.tag), c.t, **attrs)
        # link the pilot's next reply to the instruction as its readback
        if c.key in READBACK_RESULT:
            rb = next((x for x in comms[i + 1:] if x.kind == "pilot" and x.frm == c.to), None)
            if rb is not None:
                result = READBACK_RESULT[c.key]
                kg.add(c.to, "READBACK", result, rb.t, of=fact.obj, quote=rb.quote,
                       label=S["rb_match"] if result == "MATCH" else S["rb_partial"])
    return kg


# ============================================================ conformance monitor
@dataclass
class MonitorStatus:
    """The monitor's verdict at one instant, as shown in the monitor panel."""
    instruction: Optional[Fact]
    readback: Optional[Fact]
    deviation_m: float
    level: str            # 'ok' | 'warn' | 'bad'


class ConformanceMonitor:
    """Compares the expected route of the valid instruction with the actual position."""

    def __init__(self, replay: Replay, aircraft: str = "AAL106", limit_m: float = 20.0, warn_m: float = 8.0):
        """limit_m is the alert threshold and warn_m the 'possible deviation' threshold, both in metres."""
        self.replay = replay
        self.aircraft = aircraft
        self.limit_m = limit_m      # alert threshold: about the ADS-B position accuracy
        self.warn_m = warn_m        # 'possible deviation' threshold

    @staticmethod
    def deviation(x: float, y: float, route: np.ndarray) -> float:
        """Shortest distance (m) from the point (x, y) to the polyline `route`."""
        # project the point onto every segment at once, clamp to the segment, keep the nearest
        a, b = route[:-1], route[1:]
        v = b - a
        len2 = np.maximum((v ** 2).sum(axis=1), 1e-9)
        f = np.clip(((x - a[:, 0]) * v[:, 0] + (y - a[:, 1]) * v[:, 1]) / len2, 0.0, 1.0)
        return float(np.hypot(x - a[:, 0] - f * v[:, 0], y - a[:, 1] - f * v[:, 1]).min())

    def evaluate(self, kg: TemporalKG, t: float, state: State) -> MonitorStatus:
        """Verdict at time t.

        Query the valid instruction, measure the distance from its expected route,
        and grade it: ok, warn (over warn_m) or bad (over limit_m).
        """
        inst = kg.valid(self.aircraft, "TAXI_CLEARANCE", t)
        rb = kg.valid(self.aircraft, "READBACK", t)
        route = inst.attrs.get("expected_route") if inst else None
        if route is None:           # no instruction yet: just report the distance from the whole cleared route
            route = self.replay.routes["aalAssigned"]
        dev = self.deviation(state.x, state.y, route)
        if inst is None:
            level = "ok"
        elif dev > self.limit_m:
            level = "bad"
        elif dev > self.warn_m:
            level = "warn"
        else:
            level = "ok"
        return MonitorStatus(inst, rb, dev, level)

    def first_alert_time(self, kg: TemporalKG, step: float = 0.5) -> Optional[float]:
        """Scan the recorded track from the start and return the first time the limit is exceeded."""
        t = 0.0
        while t <= self.replay.t_end:
            if self.evaluate(kg, t, self.replay.sample_raw(self.aircraft, t)).level == "bad":
                return t
            t += step
        return None


# ============================================================ what-if scenario
@dataclass
class WhatIf:
    """The assumed chain: alert -> controller reaction -> crew reaction -> braking to a stop.

    No new trajectory is built. Instead, the 'time' that runs along the recorded
    track is slowed down. If speed falls linearly to zero over stop_s seconds
    after braking starts (brake_t), the time on the recorded track advances only
    to tb + x - x^2 / (2 * stop_s), where x is the time since braking began.
    """
    t_alert: float
    react_atc: float = 6.0      # controller reaction: the time from the ASDE-X alert to the cancellation in the actual event
    react_crew: float = 2.0     # crew reaction
    stop_s: Dict[str, float] = field(default_factory=lambda: {"AAL106": 4.0, "DAL1943": 5.0})

    @property
    def brake_t(self) -> float:
        """Time braking starts: alert + controller reaction + crew reaction."""
        return self.t_alert + self.react_atc + self.react_crew

    def warp(self, cs: str, t: float) -> Tuple[float, float]:
        """Map replay time t to (time on the recorded track, speed factor from 0 to 1)."""
        tb, ts = self.brake_t, self.stop_s[cs]
        if t <= tb:
            return t, 1.0
        # x = seconds since braking began (at most ts); the track time is the integral of the falling speed
        x = min(t - tb, ts)
        return tb + x - x * x / (2 * ts), 1.0 - x / ts

    def warp_many(self, cs: str, ts_: np.ndarray) -> np.ndarray:
        """The same warp for an array of times (track times only)."""
        tb, ts = self.brake_t, self.stop_s[cs]
        x = np.clip(ts_ - tb, 0.0, ts)
        return np.where(ts_ <= tb, ts_, tb + x - x * x / (2 * ts))

    def all_stopped_t(self) -> float:
        """Time by which both aircraft have stopped."""
        return self.brake_t + max(self.stop_s.values())


@dataclass
class Outcome:
    """Results of the what-if scenario (estimates computed on reconstructed tracks)."""
    t_alert: float
    lead_s: int             # how much earlier than the actual ASDE-X alert
    hold_margin_m: int      # from where AAL106 stops to the 4L hold line
    dal_peak_kt: int        # DAL1943 peak speed
    min_sep_m: float        # minimum separation between the two aircraft


# ============================================================ the scenario facade
class Scenario:
    """The single object the screen code talks to.

    It serves tracks, calls, alerts and monitor verdicts for the current mode,
    'real' (actual record) or 'whatif'.
    """

    def __init__(self, replay: Replay):
        """Build everything once: the TKGs, the alert time, the what-if and its outcome."""
        self.replay = replay
        self.S = STR
        self.mode = "real"
        self.monitor = ConformanceMonitor(replay)

        # 1) build the TKG from the actual record and find the first time the limit is exceeded
        kg_real = build_kg(replay, replay.comms)
        t_alert = self.monitor.first_alert_time(kg_real)
        if t_alert is None:
            raise RuntimeError("no deviation found in the recorded track")
        self.t_alert = t_alert
        self.t_asde = replay.comm_by_key("alert").t          # the actual ASDE-X alert (20:44:42)
        self.whatif = WhatIf(t_alert)
        self.outcome = self._compute_outcome()

        # 2) the list of calls and the TKG for each mode
        self._comms = {"real": self._real_comms(), "whatif": self._whatif_comms()}
        self.kgs = {"real": kg_real, "whatif": build_kg(replay, self._comms["whatif"])}
        for kg in self.kgs.values():                         # the fact derived by the monitor
            inst = kg.valid("AAL106", "TAXI_CLEARANCE", t_alert)
            kg.add("AAL106", "EXECUTION_MISMATCH", inst.obj, t_alert, limit_m=self.monitor.limit_m,
                   deviation_m=self.monitor.evaluate(kg, t_alert, replay.sample_raw("AAL106", t_alert)).deviation_m)

    # ------------------------------------------------------------ tracks
    def sample(self, cs: str, t: float) -> State:
        """Aircraft state at time t in the current mode."""
        if self.mode != "whatif":
            return self.replay.sample_raw(cs, t)
        tu, rate = self.whatif.warp(cs, t)
        s = self.replay.sample_raw(cs, tu)
        s.speed *= rate
        return s

    def positions(self, cs: str, ts: np.ndarray) -> np.ndarray:
        """Positions at many times in the current mode (for trails)."""
        if self.mode == "whatif":
            ts = self.whatif.warp_many(cs, ts)
        return self.replay.positions_raw(cs, ts)

    def where(self, cs: str, t: float) -> str:
        """Place name at time t in the current mode."""
        if self.mode == "whatif":
            tu, rate = self.whatif.warp(cs, t)
            if rate == 0:
                return self.S["stopped"][cs]
            return self.replay.where_raw(cs, tu)
        return self.replay.where_raw(cs, t)

    # ------------------------------------------------------------ calls and alerts
    @property
    def comms(self) -> List[Comm]:
        """Radio calls and events of the current mode, in time order."""
        return self._comms[self.mode]

    @property
    def kg(self) -> TemporalKG:
        """The TKG of the current mode."""
        return self.kgs[self.mode]

    def rel_on(self, t: float) -> bool:
        """Are the runway entrance lights (REL) lit? Only in the actual record."""
        return self.mode == "real" and self.replay.rel_on <= t < self.replay.rel_off

    def active_alert(self, t: float) -> Optional[Comm]:
        """The alert being shown at time t, or None."""
        return next((c for c in self.comms if c.kind == "alert" and c.t <= t <= c.t + c.dur), None)

    def monitor_status(self, t: float, state: Optional[State] = None) -> MonitorStatus:
        """The monitor's verdict for AAL106 at time t."""
        return self.monitor.evaluate(self.kg, t, state or self.sample("AAL106", t))

    def scene_time(self, key: str) -> Optional[float]:
        """Time of a key scene ('tkg' is the possible TKG alert), or None."""
        if key == "tkg":
            return self.t_alert
        c = self.replay.comm_by_key(key)
        return c.t if c else None

    # ------------------------------------------------------------ internals
    def _sample_whatif(self, cs: str, t: float) -> State:
        """Aircraft state at time t in the what-if, whatever the current mode."""
        tu, rate = self.whatif.warp(cs, t)
        s = self.replay.sample_raw(cs, tu)
        s.speed *= rate
        return s

    def _compute_outcome(self) -> Outcome:
        """Run the what-if once and measure the hold-line margin, DAL1943's peak speed and the minimum separation."""
        hold = self.replay.hold[0]["p"]
        stop = self._sample_whatif("AAL106", 1e6)
        dal_peak, min_sep = 0.0, float("inf")
        for t in np.arange(1200.0, 1320.0, 0.5):
            a, d = self._sample_whatif("AAL106", t), self._sample_whatif("DAL1943", t)
            dal_peak = max(dal_peak, d.speed)
            min_sep = min(min_sep, math.hypot(a.x - d.x, a.y - d.y))
        return Outcome(t_alert=self.t_alert, lead_s=rnd(self.t_asde - self.t_alert),
                       hold_margin_m=rnd(math.hypot(stop.x - hold[0], stop.y - hold[1])),
                       dal_peak_kt=rnd(dal_peak), min_sep_m=min_sep)

    def _real_comms(self) -> List[Comm]:
        """The actual record plus one note at the time a TKG alert would have been possible."""
        note = Comm(t=self.t_alert, kind="tkg", frm="TKG", to=None, quote=None, prov="EST", approx=False, dur=4,
                    key="tkg", text=self.S["tkg_note"].format(lead=self.outcome.lead_s))
        return sorted(self.replay.comms + [note], key=lambda c: c.t)

    def _whatif_comms(self) -> List[Comm]:
        """The actual record up to the alert, then the assumed alert, cancellation, hold instruction and stops."""
        S, w, o = self.S, self.whatif, self.outcome
        ta = self.t_alert
        mk = lambda t, kind, frm, to, dur, text, tag=None, chip=None: Comm(
            t=t, kind=kind, frm=frm, to=to, text=text, quote=None, prov="CF", approx=False, dur=dur, tag=tag, chip=chip)
        return [c for c in self.replay.comms if c.t < ta] + [
            mk(ta, "alert", "TKG", "TWR", 6, S["cf_alert"].format(limit=rnd(self.monitor.limit_m)),
               chip=S["tkg_alert_chip"]),
            mk(ta + w.react_atc, "twr", "TWR", "DAL1943", 3, S["cf_cancel"].format(atc=w.react_atc),
               tag="CANCEL TAKEOFF CLEARANCE"),
            mk(ta + w.react_atc + 0.5, "gnd", "GND", "AAL106", 3, S["cf_hold"], tag="HOLD POSITION"),
            mk(w.brake_t + w.stop_s["AAL106"], "event", "AAL106", None, 4, S["cf_aal_stop"].format(m=o.hold_margin_m)),
            mk(w.brake_t + w.stop_s["DAL1943"], "event", "DAL1943", None, 4, S["cf_dal_stop"].format(kt=o.dal_peak_kt)),
        ]

    # ------------------------------------------------------------ report
    def analysis_values(self) -> dict:
        """The numbers that fill the analysis text and the report."""
        w, o = self.whatif, self.outcome
        return dict(t_alert=fmt_clock(self.t_alert), t_cancel=fmt_clock(self.t_alert + w.react_atc),
                    t_stop=fmt_clock(w.brake_t + w.stop_s["AAL106"]), limit=rnd(self.monitor.limit_m),
                    hold_m=o.hold_margin_m, lead=o.lead_s, dal_kt=o.dal_peak_kt, sep_ft=fmt_ft(o.min_sep_m),
                    atc=w.react_atc, crew=w.react_crew)

    def report(self) -> str:
        """Text report for the console: the analysis, the TKG facts and the corrections applied."""
        S, v = self.S, self.analysis_values()
        out = [S["title"], S["subtitle"], ""]
        out += [f"[{S['an_conclusion_h']}]", S["an_conclusion"], "", f"[{S['an_voice_h']}]", S["an_voice"], ""]
        out.append(f"[{S['an_tracks_h']}]")
        rows = [S["an_cols"]] + [tuple(cell.format(**v) for cell in r) for r in S["an_rows"]]
        w0, w1 = max(len(r[0]) for r in rows), max(len(r[1]) for r in rows)
        out += [f"  {r[0]:<{w0}}  {r[1]:<{w1}}  {r[2]}" for r in rows]
        out += ["  - " + b.format(**v) for b in S["an_bullets"]] + [""]
        out += [f"[{S['an_assume_h']}]"] + ["  - " + b.format(**v) for b in S["an_assume"]] + [""]
        out += [f"[{S['an_limits_h']}]"] + ["  - " + b for b in S["an_limits"]] + [""]
        # ask the TKG whether any aircraft holds a takeoff clearance at the alert time
        for cs in AIRCRAFT:
            rc = self.kgs["real"].valid(cs, "RUNWAY_CLEARANCE", self.t_alert)
            if rc and rc.obj.startswith("CLEARED_FOR_TAKEOFF"):
                out.append(f"TKG query at {fmt_clock(self.t_alert)}: {cs} holds {rc.obj} since {fmt_clock(rc.start)}")
        out += ["", "[TKG facts · actual record]", self.kgs["real"].dump(), "",
                "[TKG facts · what-if]", self.kgs["whatif"].dump()]
        if self.replay.fixes:
            out += ["", "[data corrections applied on load]"] + ["  - " + f for f in self.replay.fixes]
        return "\n".join(out)
