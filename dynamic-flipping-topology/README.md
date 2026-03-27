# Dynamic Flipping Topology Generator

This tool implements **Algorithm 1** from the paper **"Three Links Are Not a Grid: From Static Grids to Dynamic Flipping"** to generate **time-varying ISL topologies** for Starlink-class LEO satellite constellations.

## Background

Each Starlink satellite is equipped with **3 laser terminals** (not 4), making the traditional four-neighbor grid topology physically unrealizable. This tool reads real orbital data (TLE), propagates satellite positions and velocities using SGP4 at each time step, and dynamically computes inter-satellite links based on three key observations:

| Observation | Description |
|-------------|-------------|
| **Observation #1** — Stable inter-orbit rings | Inter-orbit links organize satellites into long-lived closed-loop ring structures |
| **Observation #2** — High-latitude angular dynamics | Near latitude extrema, relative LOS angular velocity exceeds the tracking threshold, requiring link re-acquisition |
| **Observation #3** — Neighbor-order reversal | After crossing latitude extrema, the left-right ordering of neighboring satellites reverses, causing the inter-orbit peer to switch |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Only `numpy` and `sgp4` are required.

### 2. Generate topology (quick test: 5-minute window)

```bash
python generate.py \
    --tle   data/starlink_shell1.tle \
    --start "2025-10-09 12:00:00" \
    --end   "2025-10-09 12:05:00" \
    --step  15 \
    --output output/topology_test.json
```

### 3. Generate topology (full run: 90-minute window)

```bash
python generate.py \
    --tle   data/starlink_shell1.tle \
    --start "2025-10-09 12:00:00" \
    --end   "2025-10-09 13:30:00" \
    --step  15 \
    --output output/topology_90min.json
```

### Expected output

```
[1/5] Reading TLE: data/starlink_shell1.tle
      1170 satellites loaded
[2/5] Computing orbit partition (72 planes) ...
      72 populated planes, 1170 satellites assigned
[3/5] Building inter-orbit rings ...
      1055/1170 satellites have ring neighbors
      25 major rings (>=10 sats), 179 small fragments
[4/5] Generating 21 frames ...
      [100.0%] frame 21/21 | intra=1170, inter=232 | 1.4s
[5/5] Writing output/topology_test.json ...
============================================================
 Done  (1.8s)
============================================================
```

## Command-Line Arguments

| Argument | Required | Default | Description |
|----------|:--------:|---------|-------------|
| `--tle` | Yes | — | Path to TLE file (standard 3-line format) |
| `--start` | Yes | — | Start time (UTC), format `"YYYY-MM-DD HH:MM:SS"` |
| `--end` | Yes | — | End time (UTC), format `"YYYY-MM-DD HH:MM:SS"` |
| `--step` | No | 15.0 | Time step in seconds. 15s matches Starlink's reconfiguration interval |
| `--output` | No | `output/topology.json` | Output JSON file path |
| `--n-planes` | No | 72 | Number of orbital planes |
| `--omega-max` | No | 0.0012 | Angular velocity tracking threshold (rad/s), see paper Eq. 7 |
| `--d-max` | No | 5016.0 | Maximum ISL distance (km) |

## Output Format

The output is a single JSON file containing time-varying topology frames. It has three main sections:

### `metadata`

```json
{
  "metadata": {
    "description": "Dynamic Flipping Topology (Algorithm 1)",
    "start_time": "2025-10-09 12:00:00",
    "end_time": "2025-10-09 12:05:00",
    "time_step_s": 15.0,
    "total_frames": 21,
    "num_satellites": 1170,
    "num_orbits": 72,
    "num_rings": 204,
    "omega_max_rad_s": 0.0012,
    "d_max_km": 5016.0,
    "satellite_names": ["SAT-1008", "SAT-1009", ...]
  }
}
```

- `satellite_names[i]` corresponds to satellite index `i` (all link IDs reference this index)

### `orbit_partition`

```json
{
  "orbit_partition": {
    "0": [933, 646, 100, 229, ...],
    "1": [840, 594, 1120, ...],
    ...
  }
}
```

- key = orbital plane ID (0–71)
- value = list of satellite indices in that plane (sorted by along-track position)

### `rings`

```json
{
  "rings": [
    {"ring_id": 0, "satellite_count": 72, "satellite_indices": [...]},
    ...
  ]
}
```

### `frames` (time-varying topology)

**Each frame represents a topology snapshot** at a given time, containing all active links:

```json
{
  "frames": [
    {
      "time": "2025-10-09 12:00:00",
      "timestamp_s": 0.0,
      "intra_orbit_links": [[933, 646], [646, 100], ...],
      "inter_orbit_links": [[0, 901], [1, 10], ...],
      "intra_count": 1170,
      "inter_count": 231,
      "re_acquisition_count": 242,
      "total_links": 1401
    },
    {
      "time": "2025-10-09 12:00:15",
      "timestamp_s": 15.0,
      "...": "..."
    }
  ]
}
```

- **`intra_orbit_links`**: Intra-orbit links (2 laser terminals connecting to along-track neighbors)
- **`inter_orbit_links`**: Inter-orbit links (1 lateral laser terminal, subject to dynamic flipping)
- **`re_acquisition_count`**: Number of satellites currently in re-acquisition state

> **Important:** `inter_orbit_links` may differ across frames — this is the core characteristic of Dynamic Flipping. As satellites traverse high-latitude regions, inter-orbit links break and reconnect to different neighbors.

## File Structure

```
dynamic-flipping-topology/
├── README.md              ← This file
├── requirements.txt       ← Python dependencies
├── generate.py            ← Main entry point
├── topology/
│   ├── __init__.py
│   ├── tle_utils.py       ← TLE reading + SGP4 propagation
│   ├── partitions.py      ← Orbit partition + ring detection
│   └── flipping.py        ← Algorithm 1 core (per-frame computation)
├── data/
│   └── starlink_shell1.tle ← Starlink Shell-1 TLE data
└── output/                ← Generated topology files
```

## Algorithm Overview (Algorithm 1)

```
For each time step t:
│
├─ 1. SGP4 propagation → obtain positions[N,3], velocities[N,3]
│
├─ 2. Build intra-orbit links (fixed)
│     Each satellite connects to its two along-track neighbors (2 lasers)
│
├─ 3. For each satellite, evaluate inter-orbit link candidates
│     ├─ Candidates = ring neighbors in prev/next orbit (at most 2)
│     ├─ Distance check:  d ≤ d_max ?
│     ├─ Angular velocity check:  ω ≤ ω_max ?        ← Observation #2
│     └─ If both feasible, select the lateral-laser side  ← Observation #3
│
├─ 4. Mutual confirmation
│     A link is established only when A selects B AND B selects A
│
└─ 5. Output intra_links + inter_links + re_acquisition
```

## Reading the Output for Analysis

```python
import json

with open("output/topology.json") as f:
    data = json.load(f)

sat_names = data["metadata"]["satellite_names"]
print(f"Satellites: {data['metadata']['num_satellites']}")
print(f"Frames:     {data['metadata']['total_frames']}")

for frame in data["frames"]:
    t = frame["time"]
    n_intra = frame["intra_count"]
    n_inter = frame["inter_count"]
    n_reacq = frame["re_acquisition_count"]
    print(f"[{t}] intra={n_intra}, inter={n_inter}, reacq={n_reacq}")

    # Build adjacency list for this frame
    neighbors = {}
    for a, b in frame["intra_orbit_links"] + frame["inter_orbit_links"]:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
```

## TLE Data Source

- The bundled `data/starlink_shell1.tle` contains Starlink Shell-1 satellites (53° inclination, ~550 km altitude)
- Updated TLE data can be obtained from [Space-Track](https://www.space-track.org/) or [CelesTrak](https://celestrak.org/)
- To use a different TLE file, simply change the `--tle` path

## Paper Reference

```
Three Links Are Not a Grid: From Static Grids to Dynamic Flipping
(Conference paper, 2026)
```
