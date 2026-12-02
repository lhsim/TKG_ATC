# -*- coding: utf-8 -*-
"""
strings.py - screen and report text

MODULE ROLE
    The text layer. One dictionary, STR, holding every label and sentence the
    program shows. The wording is carried over from the HTML demo. Nothing here
    computes anything: the other modules look up STR[key] and fill in the
    numbers with str.format().

USED BY
    tkg_monitor.py   generated what-if sentences, analysis text, report
    kjfk_replay.py   every label on the screen
"""

STR = {
    "title": "KJFK Runway Incursion Replay",
    "subtitle": "Friday night, 13 Jan 2023 (EST) · AAL106 B777 ↔ DAL1943 B737 · reconstructed from NTSB DCA23LA125",
    # header chips
    "sep": "Sep.", "asde_normal": "ASDE-X normal", "rel_on": "Runway entrance lights (REL) on",
    "whatif_chip": "What-if: TKG monitor", "asde_alert": "ASDE-X runway occupied alert",
    "tkg_alert_chip": "TKG non-conformance alert",
    # buttons
    "play": "Play", "pause": "Pause", "speed": "Speed", "prev_scene": "◀ Scene", "next_scene": "Scene ▶",
    "mode_real": "Actual record", "mode_whatif": "What-if: TKG monitor",
    "view_airport": "Airport", "view_cross": "J × 4L crossing", "view_follow_aal": "Follow AAL106",
    "view_follow_dal": "Follow DAL1943", "range_key": "Critical 3 min", "range_all": "Full 24 min",
    "tab_log": "Radio and event log", "tab_analysis": "Prevention analysis",
    # map
    "tower": "Tower GND·TWR (symbolic position)", "hold_line": "4L hold line",
    "cleared_route": "Cleared route: right on K → cross 31L → 4L",
    "separation": "Separation {ft} ft (reconstructed)",
    "legend": ["AAL106 actual route", "AAL106 cleared route (right on K)", "DAL1943", "Ground (GND) radio",
               "Tower (TWR) radio", "Pilot reply", "Company · ACARS", "Alert (ASDE-X · TKG what-if)"],
    "stopped": {"AAL106": "J (stopped before the 4L hold line)", "DAL1943": "4L (stopped after cancellation)"},
    # TKG monitor panel
    "mon_title": "TKG monitor example · AAL106", "mon_inst": "Valid instr.", "mon_from": "Valid from",
    "mon_rb": "Readback", "mon_off": "Off route", "mon_limit": "(limit {m} m)", "none": "None",
    "inst_taxi": "To 4L via B, hold short K", "inst_cross": "Cross 31L at K → 4L",
    "rb_partial": "Partial (runway omitted)", "rb_match": "MATCH",
    "st_ok": "Conforming to clearance", "st_warn": "Possible deviation",
    "st_bad_real": "Non-conformance (no such monitor existed)", "st_bad_whatif": "Non-conformance alert",
    # log
    "party": {"GND": "Ground", "TWR": "Tower", "ACARS": "ACARS", "COMPANY": "Company radio",
              "ASDE-X": "ASDE-X", "TKG": "TKG monitor"},
    "kind": {"gnd": "GND", "twr": "TWR", "pilot": "Pilot", "company": "Company", "alert": "Alert",
             "event": "Event", "tkg": "TKG"},
    "estimate": "estimate", "approx": "approx.", "quote_src": "NTSB quote", "summary_src": "NTSB summary",
    "prov": {"AIR": "NTSB final report AIR-24-01", "ATC": "NTSB ATC group factual report",
             "PERF": "NTSB aircraft performance study", "CF": "What-if scenario · not an actual record",
             "EST": "Estimate from reconstructed tracks"},
    "company_tag": "Company · ACARS",
    # scene jumps
    "scenes": {"taxi": "AAL106 taxi clearance (20:33)", "cross": "Cross 31L instruction (20:40:13)",
               "missK": "Passes K (20:44:15)", "takeoff": "DAL1943 takeoff clearance (20:44:17)",
               "tkg": "Possible TKG alert (estimate)", "incursion": "Passes hold line (20:44:40)",
               "alert": "ASDE-X alert (20:44:42)", "cancel": "Takeoff cancelled (20:44:48)",
               "clear": "Clear of 4L (20:45:02)", "stop": "DAL1943 stops (20:45:23)"},
    # sentences generated in the what-if scenario
    "cf_alert": ('TKG monitor alert: AAL106 non-conformance. The valid instruction is "cross 31L at Kilo", '
                 "but the aircraft passed K and continues on B (more than {limit} m off the cleared route). "
                 "Runway 4L, cleared for takeoff, lies ahead"),
    "cf_cancel": "Takeoff clearance cancelled (assumed: the {atc:g} s controller reaction observed in the actual event)",
    "cf_hold": "Hold position (assumed)",
    "cf_aal_stop": "Stops on taxiway J about {m} m before the 4L hold line (assumed). No runway incursion",
    "cf_dal_stop": "Stops just after starting the roll (assumed). Peak about {kt} kt; 105 kt in the actual event",
    "tkg_note": ("With TKG + track monitoring, a non-conformance alert would be possible here, "
                 "about {lead} s before the actual ASDE-X alert (20:44:42)"),
    # analysis panel
    "an_conclusion_h": "Conclusion",
    "an_conclusion": ("Today's voice-only TKG would not have prevented this. Joining it with tracks to monitor "
                      "whether instructions are executed makes prevention likely. The figures are estimates "
                      "computed on reconstructed tracks."),
    "an_voice_h": "Why voice alone is not enough",
    "an_voice": ('AAL106 read back "cross 31L at Kilo" correctly. A readback rule sees a MATCH and raises no '
                 "alert. What was wrong was the action, not the words."),
    "an_tracks_h": "With tracks added",
    "an_cols": ("Time", "Actual", "TKG + track monitor (what-if)"),
    "an_rows": [("20:44:15", "Passes K", "Deviation begins, not yet detectable"),
                ("{t_alert}", "", "More than {limit} m off route, alert"),
                ("{t_cancel}", "20:44:30 takeoff roll begins", "Takeoff cancelled, hold position"),
                ("{t_stop}", "20:44:40 passes hold line", "AAL106 stops {hold_m} m before the hold line"),
                ("20:44:42", "ASDE-X alert", ""),
                ("20:44:48", "Takeoff cancelled (about 85 kt)", "")],
    "an_bullets": ["The alert comes about {lead} s earlier than it actually did.",
                   "DAL1943 peak speed: 105 kt actual, about {dal_kt} kt in the what-if",
                   "Minimum separation: 1,038 ft actual (ASDE-X), about {sep_ft} ft in the what-if"],
    "an_assume_h": "Assumptions",
    "an_assume": ["Deviation threshold {limit} m (about the ADS-B position accuracy)",
                  "Controller reaction {atc:g} s (ASDE-X alert to cancellation in the actual event)",
                  "Crew reaction {crew:g} s, then 4–5 s to stop"],
    "an_limits_h": "Limits",
    "an_limits": ["AAL106 positions between 20:44:15 and 20:44:30 are interpolated between two NTSB times, "
                  "so the alert time could shift by a few seconds.",
                  "Deriving the expected path from an instruction needs a taxiway graph and correct "
                  "callsign attribution.",
                  "A lower threshold raises false alerts in normal taxiing. This has to be measured on real tracks.",
                  "Before the deviation (before 20:44:15) everything is normal, so nothing can be known in advance.",
                  "The NTSB recommended flight-deck traffic alerting after this event (A-24-4 to A-24-6). "
                  "Tower monitoring would be a second layer alongside it."],
    "note": ("Tracks are not raw ADS-B: they are reconstructed from the times, distances and speeds in the NTSB "
             "performance study on a 2017 X-Plane taxiway network. No original audio; only NTSB-quoted sentences "
             "are in quotation marks. Tower position is symbolic. Timeline bands: blue = DAL1943 takeoff roll to "
             "stop, orange = AAL106 hold line to clear of runway, green = what-if alert to both stopped."),
    "keys": "Space play/pause · ←/→ 5 s (Shift 1 s) · 1–4 view · M mode · R range · A analysis · , . scene · +/− speed · scroll zoom · drag pan",
    "aircraft_scale": "aircraft drawn ×{k:.1f}",
}
