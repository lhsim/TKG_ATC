# KJFK Runway Incursion Replay — Python version

A Python port of the HTML demo that replays the JFK runway incursion of 13 January 2023
(AAL106, Boeing 777, and DAL1943, Boeing 737; NTSB DCA23LA125). It uses the same data and
the same TKG monitoring logic as the HTML demo and draws the screen with matplotlib.
The map is a 2D top-down view.

![Screen example](docs/screenshot.png)

## Install and run

Python 3.8 or later.

```bash
pip install -r requirements.txt      # numpy, matplotlib
python kjfk_replay.py                # open the window
```

The window shrinks automatically if it is larger than the screen. If it still does not fit,
set the size yourself, for example `--scale 0.8`.

| Command | What it does |
|---|---|
| `python kjfk_replay.py --mode whatif` | Start in the what-if scenario (TKG monitor) |
| `python kjfk_replay.py --at 20:44:10 --view follow_aal` | Choose the start time and the view |
| `python kjfk_replay.py --report` | Print the analysis figures and the TKG facts (no window) |
| `python kjfk_replay.py --snapshot 20:44:42 shot.png` | Save one frame as an image |
| `python kjfk_replay.py --export clip.gif --from 20:44:05 --to 20:45:30` | Save a span as a GIF (`.mp4` needs ffmpeg) |
| `python test_replay.py` | Check that the results match the HTML demo |

Where no window can open (Colab, a remote server), use `--snapshot`, `--export` or `--report`.
On Linux, if the window does not open, you may need `sudo apt install python3-tk` or `pip install PyQt5`.

## Controls

| Input | Action |
|---|---|
| Space | Play / pause |
| ← → | Move 5 s (1 s with Shift) |
| 1 2 3 4 | View: airport / J × 4L crossing / follow AAL106 / follow DAL1943 |
| M | Actual record ↔ what-if scenario |
| R | Timeline range: critical 3 minutes ↔ full 24 minutes |
| A | Right panel: radio and event log ↔ prevention analysis (scroll the analysis with the mouse wheel) |
| , . | Previous / next key scene |
| + − | Playback speed |
| Mouse wheel, drag | Zoom and pan the map |
| Click or drag on the timeline | Jump to that time |

The buttons at the bottom of the window do the same things.

## What to look at

1. Press `3` for the "Follow AAL106" view, then `.` to jump to the scene "Passes K (20:44:15)".
2. The dashed light-blue line is the route the controller cleared. The orange line is the route
   actually taken. They part at taxiway K.
3. In the TKG monitor panel (top right), "Off route" grows and the status turns red at 20:44:26.
   "Readback" stays MATCH throughout: the words were right, the action was wrong.
4. At 20:44:40 the red lights on taxiway J come on (REL). At 20:44:42 the header chip turns red
   and red rings flash around both aircraft (ASDE-X alert).
5. Press `M` to watch the what-if scenario: the alert sounds at 20:44:26 and both aircraft stop.

## Files

| File | Contents |
|---|---|
| `kjfk_replay.py` | The window and the controls (matplotlib). The file you run |
| `tkg_monitor.py` | Temporal knowledge graph (TKG), conformance monitor, what-if scenario |
| `replay_core.py` | Loading the data, interpolating tracks, formatting times |
| `strings.py` | Screen and report text |
| `test_replay.py` | Six tests |
| `data/replay.json` | The HTML demo's data: tracks, taxiway network, 35 radio calls and events |

Each module starts with a header comment that states its role, what it contains and how it
relates to the other modules.

## What the TKG monitor does (`tkg_monitor.py`)

Instructions and readbacks from the radio calls are stored as facts with a validity interval.

```
(AAL106, TAXI_CLEARANCE, CROSS_31L_AT_KILO)         [20:40:13 – …]
(AAL106, READBACK, MATCH)                           [20:40:18 – …]
(DAL1943, RUNWAY_CLEARANCE, CLEARED_FOR_TAKEOFF_4L) [20:44:17 – 20:44:48]
(AAL106, EXECUTION_MISMATCH, CROSS_31L_AT_KILO)     [20:44:26 – …]   ← derived by the monitor
```

At every instant the monitor queries the instruction that is valid now (`TemporalKG.valid`) and
measures the distance between its expected route and the actual position
(`ConformanceMonitor.evaluate`). Over 8 m is a possible deviation; over 20 m is non-conformance.

The what-if scenario (`WhatIf`) assumes a 6 s controller reaction, a 2 s crew reaction and 4 to 5 s
of braking after the alert. It stops both aircraft by slowing the time that runs along the
recorded tracks.

`TemporalKG` is a small implementation with only `add / valid / query`. To plug in the TKG from
Term Project 1, match those three operations. The readback verdicts (PARTIAL, MATCH) are entered
from the NTSB record as a table; they are not computed (`READBACK_RESULT`).

## Differences from the HTML demo

- A 2D plan view, not 3D. The cockpit views and the aircraft information card are not ported.
- In wide views the aircraft are drawn larger than life. The factor is shown at the bottom left of the map.
- Two inaccuracies in the data are corrected on load. `--no-fix` uses exactly the HTML demo's data.
  1. AAL106 place name: passing the hold line (20:44:40) and entering the runway (20:44:50) are
     told apart. The original says "on runway 4L" from 20:44:40.
  2. DAL1943 track: the original reaches 33 kt one second after the stop (20:45:23). Here the
     aircraft stays stopped until 20:45:41 and then rolls to the J intersection. The times in
     this part are assumed.
- The analysis figures (alert at 20:44:26, 16 s earlier, stop 39 m before the hold line,
  DAL1943 peak 19 kt, minimum separation 4,152 ft) are the same as in the HTML demo.
  `test_replay.py` checks this.

## Limits

- The tracks are not raw ADS-B. They are reconstructed from the times, distances and speeds in the
  NTSB performance study, laid onto a 2017 X-Plane taxiway network. No public ADS-B record for the
  day of the incident was obtained.
- There is no audio. Only sentences quoted by the NTSB appear in quotation marks. The tower
  position is symbolic.
- The what-if figures are estimates. AAL106's positions between 20:44:15 and 20:44:30 are
  interpolated, so the alert time could shift by a few seconds, and the margin to the hold line
  is only about 39 m.

## Tested on

Linux, Python 3.13, matplotlib 3.11, numpy 2.5. The window mode was run with the Qt backend on a
virtual display: playback, key input and view switching. It has not been run on Windows or macOS,
or with the Tk backend.
