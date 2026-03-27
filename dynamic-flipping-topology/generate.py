#!/usr/bin/env python3
"""
Dynamic Flipping Topology Generator
====================================
Generates time-varying ISL topology for LEO satellite constellations,
implementing Algorithm 1 from the paper:

    "Three Links Are Not a Grid: From Static Grids to Dynamic Flipping"

Pipeline
--------
1. Read TLE  →  parse satellite orbital elements
2. SGP4 propagate  →  compute positions / velocities at reference time
3. Orbit partition  →  assign satellites to 72 orbital planes (RAAN)
4. Ring construction  →  detect inter-orbit rings (nearest-neighbor matching)
5. Per-frame computation  →  for each timestep, compute intra + inter-orbit links
6. Output  →  write JSON with metadata + time-varying frames

Usage
-----
    python generate.py --tle data/starlink_shell1.tle \\
                       --start "2025-10-09 12:00:00" \\
                       --end   "2025-10-09 13:30:00" \\
                       --step  15 \\
                       --output output/topology.json
"""

import argparse
import json
import math
import os
import sys
import time as _time
from datetime import datetime, timedelta

import numpy as np

from topology.tle_utils import read_tle, propagate_all
from topology.partitions import assign_orbits, sort_within_orbit, build_rings
from topology.flipping import compute_frame, OMEGA_MAX, D_MAX


def _orbit_raan(positions, velocities, sat_indices):
    """Average RAAN of a set of satellites (from angular-momentum vector)."""
    raans = []
    for s in sat_indices:
        h = np.cross(positions[s], velocities[s])
        raans.append(math.degrees(math.atan2(h[0], -h[1])) % 360)
    return float(np.mean(raans))


def main():
    parser = argparse.ArgumentParser(
        description="Generate Dynamic Flipping Topology (Algorithm 1)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # 90-minute window, 15-second steps (matches Starlink reconfig interval)
  python generate.py --tle data/starlink_shell1.tle \\
                     --start "2025-10-09 12:00:00" \\
                     --end   "2025-10-09 13:30:00" \\
                     --step  15 \\
                     --output output/topology.json

  # Quick 5-minute test run
  python generate.py --tle data/starlink_shell1.tle \\
                     --start "2025-10-09 12:00:00" \\
                     --end   "2025-10-09 12:05:00" \\
                     --step  15 \\
                     --output output/topology_test.json
        """,
    )
    parser.add_argument("--tle", required=True,
                        help="Path to TLE file (3-line format)")
    parser.add_argument("--start", required=True,
                        help="Start time  (YYYY-MM-DD HH:MM:SS, UTC)")
    parser.add_argument("--end", required=True,
                        help="End time    (YYYY-MM-DD HH:MM:SS, UTC)")
    parser.add_argument("--step", type=float, default=15.0,
                        help="Time step in seconds (default: 15)")
    parser.add_argument("--output", default="output/topology.json",
                        help="Output JSON path")
    parser.add_argument("--n-planes", type=int, default=72,
                        help="Number of orbital planes (default: 72)")
    parser.add_argument("--omega-max", type=float, default=OMEGA_MAX,
                        help=f"Angular-velocity threshold, rad/s "
                             f"(default: {OMEGA_MAX})")
    parser.add_argument("--d-max", type=float, default=D_MAX,
                        help=f"Max ISL distance, km (default: {D_MAX})")
    args = parser.parse_args()

    # ---- validate inputs ----
    try:
        start_time = datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
        end_time   = datetime.strptime(args.end,   "%Y-%m-%d %H:%M:%S")
    except ValueError:
        print("Error: time format must be 'YYYY-MM-DD HH:MM:SS'")
        sys.exit(1)
    if start_time >= end_time:
        print("Error: start must be before end")
        sys.exit(1)
    if args.step <= 0:
        print("Error: step must be > 0")
        sys.exit(1)
    if not os.path.isfile(args.tle):
        print(f"Error: TLE file not found: {args.tle}")
        sys.exit(1)

    wall_t0 = _time.time()

    # ==================================================================
    # Step 1: Read TLE
    # ==================================================================
    print(f"[1/5] Reading TLE: {args.tle}")
    entries = read_tle(args.tle)
    if not entries:
        print("Error: no valid TLE entries")
        sys.exit(1)
    print(f"      {len(entries)} satellites loaded")

    # ==================================================================
    # Step 2: Orbit partition (at reference time = start_time)
    # ==================================================================
    print(f"[2/5] Computing orbit partition ({args.n_planes} planes) ...")
    pos_ref, vel_ref, valid_ref = propagate_all(entries, start_time)
    orbit_partition, sat_to_orbit = assign_orbits(
        entries, n_planes=args.n_planes,
        positions=pos_ref, velocities=vel_ref,
    )

    orbit_raans = {oid: _orbit_raan(pos_ref, vel_ref, sats)
                   for oid, sats in orbit_partition.items() if sats}
    orbit_order = sorted(orbit_raans, key=lambda o: orbit_raans[o])

    for oid in orbit_order:
        orbit_partition[oid] = sort_within_orbit(
            orbit_partition[oid], pos_ref, vel_ref)

    populated = len(orbit_order)
    assigned  = sum(len(s) for s in orbit_partition.values())
    print(f"      {populated} populated planes, {assigned} satellites assigned")

    # ==================================================================
    # Step 3: Build inter-orbit rings
    # ==================================================================
    print("[3/5] Building inter-orbit rings ...")
    ring_neighbors, rings = build_rings(pos_ref, orbit_partition, orbit_order,
                                        velocities=vel_ref)
    large_rings = [r for r in rings if len(r) >= 10]
    small_frags = [r for r in rings if len(r) < 10]
    sats_in_rings = sum(len(r) for r in rings)
    print(f"      {sats_in_rings}/{assigned} satellites have ring neighbors")
    print(f"      {len(large_rings)} major rings (>=10 sats), "
          f"{len(small_frags)} small fragments")
    for i, ring in enumerate(large_rings):
        print(f"        ring {i}: {len(ring)} satellites")
    if small_frags:
        frag_sizes = [len(r) for r in small_frags]
        print(f"        + {len(small_frags)} fragments "
              f"(sizes {min(frag_sizes)}-{max(frag_sizes)}, "
              f"total {sum(frag_sizes)} sats)")

    # ==================================================================
    # Step 4: Generate frames
    # ==================================================================
    total_seconds = (end_time - start_time).total_seconds()
    n_frames = int(total_seconds / args.step) + 1
    print(f"[4/5] Generating {n_frames} frames "
          f"({start_time} → {end_time}, step={args.step}s) ...")

    frames = []
    gen_t0 = _time.time()

    for fi in range(n_frames):
        cur_time = start_time + timedelta(seconds=fi * args.step)
        pos, vel, _ = propagate_all(entries, cur_time)

        intra, inter, reacq = compute_frame(
            pos, vel, orbit_partition, orbit_order, ring_neighbors,
            omega_max=args.omega_max, d_max=args.d_max,
        )

        frames.append({
            "time": cur_time.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_s": fi * args.step,
            "intra_orbit_links": [[int(a), int(b)] for a, b in intra],
            "inter_orbit_links": [[int(a), int(b)] for a, b in inter],
            "intra_count": len(intra),
            "inter_count": len(inter),
            "re_acquisition_count": len(reacq),
            "total_links": len(intra) + len(inter),
        })

        if (fi + 1) % max(1, n_frames // 10) == 0:
            pct = 100 * (fi + 1) / n_frames
            elapsed = _time.time() - gen_t0
            print(f"      [{pct:5.1f}%] frame {fi+1}/{n_frames} | "
                  f"intra={len(intra)}, inter={len(inter)}, "
                  f"reacq={len(reacq)} | {elapsed:.1f}s")

    # ==================================================================
    # Step 5: Save
    # ==================================================================
    print(f"[5/5] Writing {args.output} ...")
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    orbit_info = {str(oid): [int(s) for s in orbit_partition[oid]]
                  for oid in orbit_order}
    ring_info  = [{"ring_id": i,
                   "satellite_count": len(r),
                   "satellite_indices": [int(s) for s in r]}
                  for i, r in enumerate(rings)]

    output = {
        "metadata": {
            "description": "Dynamic Flipping Topology (Algorithm 1)",
            "paper": "Three Links Are Not a Grid: "
                     "From Static Grids to Dynamic Flipping",
            "start_time":    start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time":      end_time.strftime("%Y-%m-%d %H:%M:%S"),
            "time_step_s":   args.step,
            "total_frames":  len(frames),
            "num_satellites": len(entries),
            "num_orbits":    populated,
            "num_rings":     len(rings),
            "omega_max_rad_s": args.omega_max,
            "d_max_km":      args.d_max,
            "satellite_names": [e['name'] for e in entries],
        },
        "orbit_partition": orbit_info,
        "rings": ring_info,
        "frames": frames,
    }

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    fsize = os.path.getsize(args.output)
    wall = _time.time() - wall_t0

    avg_intra = np.mean([f["intra_count"] for f in frames])
    avg_inter = np.mean([f["inter_count"] for f in frames])
    avg_reacq = np.mean([f["re_acquisition_count"] for f in frames])

    print(f"\n{'=' * 60}")
    print(f" Done  ({wall:.1f}s)")
    print(f"{'=' * 60}")
    print(f"  Frames:            {len(frames)}")
    print(f"  Satellites:        {len(entries)}")
    print(f"  Orbits:            {populated}")
    print(f"  Rings:             {len(rings)}")
    print(f"  Avg intra links:   {avg_intra:.0f}")
    print(f"  Avg inter links:   {avg_inter:.0f}")
    print(f"  Avg re-acquisition:{avg_reacq:.0f}")
    print(f"  Output:            {args.output} ({fsize/1024:.1f} KB)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
