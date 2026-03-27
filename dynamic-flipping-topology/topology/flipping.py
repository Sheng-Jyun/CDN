"""
Dynamic Flipping Topology — per-frame computation.

Implements Algorithm 1 from:
  "Three Links Are Not a Grid: From Static Grids to Dynamic Flipping"

Each satellite has 3 optical laser terminals:
  - 2 longitudinal → intra-orbit ISLs (always active)
  - 1 lateral      → inter-orbit ISL  (subject to flipping)

Key behaviours modelled per frame:
  1. Intra-orbit links are built from the orbit partition (Eq. 9).
  2. For inter-orbit links, each satellite checks its two ring neighbours
     for feasibility:
       a. Distance ≤ d_max
       b. LOS angular velocity ≤ ω_max   (Observation #2)
  3. Among feasible candidates the satellite selects the neighbour on
     the designated lateral side  (Observation #3 — left-right ordering).
  4. A link is established only when both endpoints mutually select each
     other (Eq. 13).
"""

import numpy as np

# ---------- Paper parameters (Table 1 / Eq. 7) ----------
OMEGA_MAX = 1.2e-3   # rad/s — steady-state tracking bound
D_MAX = 5016.0       # km    — conservative ISL distance limit


def compute_los_angular_velocity(r1, r2, v1, v2):
    """
    LOS angular velocity between two satellites.

        ω = ‖d̂ × Δv‖ / ‖Δr‖

    where Δr = r2 − r1,  Δv = v2 − v1,  d̂ = Δr/‖Δr‖.
    """
    dr = r2 - r1
    dv = v2 - v1
    dist = np.linalg.norm(dr)
    if dist < 1e-6:
        return float('inf')
    dr_hat = dr / dist
    dv_perp = dv - np.dot(dv, dr_hat) * dr_hat
    return np.linalg.norm(dv_perp) / dist


def _lateral_side(pos, vel, pos_neighbor):
    """
    Return +1 if *pos_neighbor* is on the satellite's right side,
           -1 if on the left side.

    The cross-track (lateral) direction is  v̂ × r̂ ,
    where r̂ is the radial direction and v̂ is along-track.
    """
    r_norm = np.linalg.norm(pos)
    v_norm = np.linalg.norm(vel)
    if r_norm < 1e-6 or v_norm < 1e-6:
        return 0
    r_hat = pos / r_norm
    v_hat = vel / v_norm
    lateral = np.cross(v_hat, r_hat)
    lat_norm = np.linalg.norm(lateral)
    if lat_norm < 1e-10:
        return 0
    lateral /= lat_norm
    return 1 if np.dot(pos_neighbor - pos, lateral) > 0 else -1


def compute_frame(positions, velocities, orbit_partition, orbit_order,
                  ring_neighbors, *, omega_max=OMEGA_MAX, d_max=D_MAX):
    """
    Compute one topology frame (Algorithm 1).

    Args:
        positions:       [N, 3]  ECI positions  (km)
        velocities:      [N, 3]  ECI velocities (km/s)
        orbit_partition:  {orbit_id: [sorted sat indices]}
        orbit_order:      sorted list of orbit ids
        ring_neighbors:   {sat_idx: [prev_neighbor, next_neighbor]}
        omega_max:        tracking-feasibility bound  (rad/s)
        d_max:            max ISL distance (km)

    Returns:
        intra_links:     [(sat_i, sat_j), ...]   intra-orbit ISLs
        inter_links:     [(sat_i, sat_j), ...]   inter-orbit ISLs
        re_acquisition:  set of sat indices that are in re-acquisition
    """
    # ---- Step 1: intra-orbit edges (Eq. 9) ----
    intra_links = []
    for oid in orbit_order:
        sats = orbit_partition.get(oid, [])
        n = len(sats)
        for k in range(n):
            intra_links.append((sats[k], sats[(k + 1) % n]))

    # ---- Step 2: inter-orbit edge selection (Eqs. 10-12) ----
    selected_peer = {}
    re_acquisition = set()

    for sat_idx, (prev_n, next_n) in ring_neighbors.items():
        candidates = [c for c in (prev_n, next_n) if c is not None]

        feasible = []
        for cand in candidates:
            d = np.linalg.norm(positions[cand] - positions[sat_idx])
            if d > d_max:
                continue
            omega = compute_los_angular_velocity(
                positions[sat_idx], positions[cand],
                velocities[sat_idx], velocities[cand])
            if omega > omega_max:
                re_acquisition.add(sat_idx)
                continue
            feasible.append(cand)

        if not feasible:
            selected_peer[sat_idx] = None
            continue

        if len(feasible) == 1:
            selected_peer[sat_idx] = feasible[0]
        else:
            # Observation #3: select the neighbour on the lateral-laser side.
            side_0 = _lateral_side(positions[sat_idx], velocities[sat_idx],
                                   positions[feasible[0]])
            side_1 = _lateral_side(positions[sat_idx], velocities[sat_idx],
                                   positions[feasible[1]])
            if side_0 == -1:
                selected_peer[sat_idx] = feasible[0]
            elif side_1 == -1:
                selected_peer[sat_idx] = feasible[1]
            else:
                d0 = np.linalg.norm(positions[feasible[0]] - positions[sat_idx])
                d1 = np.linalg.norm(positions[feasible[1]] - positions[sat_idx])
                selected_peer[sat_idx] = feasible[0] if d0 < d1 else feasible[1]

    # ---- Step 3: mutual confirmation (Eq. 13) ----
    inter_links = []
    seen = set()
    for sat_idx, peer in selected_peer.items():
        if peer is not None and selected_peer.get(peer) == sat_idx:
            pair = (min(sat_idx, peer), max(sat_idx, peer))
            if pair not in seen:
                inter_links.append(pair)
                seen.add(pair)

    return intra_links, inter_links, re_acquisition
