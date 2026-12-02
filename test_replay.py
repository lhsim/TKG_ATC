# -*- coding: utf-8 -*-
"""
test_replay.py - checks that the Python port computes what the HTML demo shows

MODULE ROLE
    The verification layer. Six tests on the data and logic modules
    (replay_core.py and tkg_monitor.py). The screen code is not used.

RUN
    python test_replay.py        (or: pytest test_replay.py)
"""
import numpy as np

from replay_core import Replay, fmt_clock, fmt_ft, fmt_zulu, parse_clock
from tkg_monitor import Scenario


def scenario(fixes=True):
    """Build a Scenario, with or without the data corrections."""
    return Scenario(Replay.load(apply_fixes=fixes))


def test_clock():
    """Time formatting and parsing agree with each other."""
    assert fmt_clock(1242) == "20:44:42" and fmt_zulu(1242) == "01:44:42Z"
    assert parse_clock("20:44:42") == 1242 and parse_clock("20:24") == 0


def test_numbers_match_html_demo():
    """The figures in the HTML demo's analysis tab: alert 20:44:26, 16 s lead, 39 m, 19 kt, 4,152 ft."""
    for fixes in (True, False):
        o = scenario(fixes).outcome
        assert fmt_clock(o.t_alert) == "20:44:26"
        assert (o.lead_s, o.hold_margin_m, o.dal_peak_kt, fmt_ft(o.min_sep_m)) == (16, 39, 19, "4,152")


def test_monitor_levels():
    """Monitor panel: conforming until 20:44:20, possible deviation from 20:44:21, non-conformance from 20:44:26."""
    sc = scenario()
    level = lambda clock: sc.monitor_status(parse_clock(clock)).level
    assert [level(c) for c in ("20:40:00", "20:44:15", "20:44:20")] == ["ok", "ok", "ok"]
    assert [level(c) for c in ("20:44:21", "20:44:25")] == ["warn", "warn"]
    assert [level(c) for c in ("20:44:26", "20:44:42", "20:45:30")] == ["bad", "bad", "bad"]
    # the alert time is the first time the limit is exceeded in the whole record (before 20:44:15 the track stays within 0.5 m of the route)
    tr = sc.replay.tracks["AAL106"]
    dev = [sc.monitor.deviation(x, y, sc.replay.routes["aalAssigned"]) for _, x, y, _, _ in tr[tr[:, 0] < 1215]]
    assert max(dev) < 0.5


def test_tkg_facts():
    """The TKG records that the readback was a MATCH and the action was not."""
    sc = scenario()
    kg, ta = sc.kgs["real"], sc.t_alert
    assert kg.valid("AAL106", "TAXI_CLEARANCE", parse_clock("20:35:00")).obj == "RWY_4L_LEFT_B_HOLD_SHORT_K"
    assert kg.valid("AAL106", "READBACK", parse_clock("20:35:00")).obj == "PARTIAL"
    assert kg.valid("AAL106", "TAXI_CLEARANCE", ta).obj == "CROSS_31L_AT_KILO"
    assert kg.valid("AAL106", "READBACK", ta).obj == "MATCH"
    assert kg.valid("AAL106", "EXECUTION_MISMATCH", ta - 0.5) is None
    assert kg.valid("AAL106", "EXECUTION_MISMATCH", ta).obj == "CROSS_31L_AT_KILO"
    # at the alert time DAL1943 holds a takeoff clearance for 4L (20:44:17 to 20:44:48)
    rc = kg.valid("DAL1943", "RUNWAY_CLEARANCE", ta)
    assert rc.obj == "CLEARED_FOR_TAKEOFF_4L" and fmt_clock(rc.start) == "20:44:17" and fmt_clock(rc.end) == "20:44:48"
    # in the what-if it is cancelled 6 s after the alert, and AAL106 is told to hold
    kg2 = sc.kgs["whatif"]
    assert kg2.valid("DAL1943", "RUNWAY_CLEARANCE", ta + 6).obj == "TAKEOFF_CANCELLED"
    assert kg2.valid("AAL106", "HOLD_INSTRUCTION", ta + 7).obj == "HOLD_POSITION"


def test_whatif_stops_before_hold_line():
    """In the what-if both aircraft stop, AAL106 short of the hold line, and the red warnings change accordingly."""
    sc = scenario()
    sc.mode = "whatif"
    hold = np.array(sc.replay.hold[0]["p"])
    for t in np.arange(1226.0, 1400.0, 1.0):
        a = sc.sample("AAL106", t)
        # off its cleared route, it stops 39 m short of the hold line and never gets closer
        assert np.hypot(a.x - hold[0], a.y - hold[1]) >= 38.5
    assert sc.sample("AAL106", 1300).speed == 0 and sc.sample("DAL1943", 1300).speed == 0
    assert sc.where("AAL106", 1300) == "J (stopped before the 4L hold line)"
    assert not sc.rel_on(1245) and sc.active_alert(1228).chip == "TKG non-conformance alert"
    sc.mode = "real"
    assert sc.rel_on(1245) and sc.active_alert(1244).frm == "ASDE-X" and sc.active_alert(1228) is None


def test_data_corrections():
    """The corrections change only DAL1943's track after its stop and two place names."""
    fixed, raw = Replay.load(), Replay.load(apply_fixes=False)
    assert np.array_equal(fixed.tracks["AAL106"], raw.tracks["AAL106"])
    before = raw.tracks["DAL1943"][:, 0] <= 1283.0
    assert np.array_equal(fixed.tracks["DAL1943"][before], raw.tracks["DAL1943"][before])
    assert raw.sample_raw("DAL1943", 1284).speed > 30          # original data: 33 kt one second after the stop
    assert all(fixed.sample_raw("DAL1943", t).speed == 0 for t in (1284, 1290, 1300))
    assert raw.where_raw("AAL106", 1245) == "J (on runway 4L)"
    assert fixed.where_raw("AAL106", 1245) == "J (past the 4L hold line)"
    assert fixed.where_raw("AAL106", 1251) == "J (on runway 4L)"
    assert fixed.comms == raw.comms and not raw.fixes and len(fixed.fixes) == 2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok  ", fn.__name__)
    print(f"{len(tests)} tests passed")
