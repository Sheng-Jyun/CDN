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


def _reconstruct_loops(ring_neighbors):
    """Trace the rings by following the forward ring-neighbour.

    ring_neighbors[s] = [backward, forward] fully determines the structure.
    Returns (nodes, closed) per ring: closed=True is a true cycle (the last
    node's forward points back to the start), closed=False is an open chain
    (e.g. surplus satellites in an over-populated plane) whose endpoints have
    only one ring edge. Each ring is anchored at its lowest satellite id, so
    the traversal is deterministic.
    """
    visited = set()
    loops = []
    for start in sorted(ring_neighbors.keys()):
        if start in visited:
            continue
        nodes = []
        cur = start
        while cur is not None and cur not in visited:
            nodes.append(cur)
            visited.add(cur)
            nbr = ring_neighbors.get(cur)
            cur = nbr[1] if nbr is not None else None
        closed = cur == start and len(nodes) > 2
        loops.append((nodes, closed))
    return loops


def _edge_feasible(s, q, positions, velocities, omega_max, d_max):
    """A ring edge (s, q) is feasible iff distance <= d_max AND ω <= ω_max."""
    if s is None or q is None:
        return False
    if np.linalg.norm(positions[s] - positions[q]) > d_max:
        return False
    omega = compute_los_angular_velocity(
        positions[s], positions[q], velocities[s], velocities[q])
    return omega <= omega_max


def _match_ring(nodes, closed, positions, velocities, omega_max, d_max):
    """One-laser maximum matching over one ring (Eq. 12).

    Edge i connects nodes[i] to its forward neighbour; feasible[i] is its
    feasibility. A closed ring of n nodes has n edges (the last wraps to
    nodes[0]); an open chain has n-1 edges and never wraps. Each satellite has
    a single lateral laser, so no two active edges may share a satellite: we
    take a maximum matching of the feasible edges. Infeasible edges cut the
    ring into open runs; within each run we take alternating edges. For a fully
    feasible closed ring we take every other edge from index 0, leaving the
    wrap edge free so nodes[0] is used only once.

    This is the edge-level "facing" pairing of Observation #3: an inter-orbit
    link is a mutual relationship between two ring neighbours, not a per-node
    side preference (which cannot form ring links — both endpoints point away).

    Returns (matched_pairs, feasible) so the caller can score re-acquisition.
    """
    n = len(nodes)
    if n < 2:
        return [], []
    n_edges = n if closed else n - 1
    feasible = [
        _edge_feasible(nodes[i], nodes[(i + 1) % n], positions, velocities,
                       omega_max, d_max)
        for i in range(n_edges)
    ]

    matched = []
    if closed and all(feasible):
        for i in range(0, n - (n % 2), 2):
            matched.append((nodes[i], nodes[(i + 1) % n]))
        return matched, feasible

    # Walk the edges, taking alternating feasible edges and resetting at every
    # infeasible edge. For a closed ring, start just after the first infeasible
    # edge so no run wraps the boundary; for an open chain, walk left to right.
    order = range(n_edges)
    if closed:
        start = feasible.index(False)
        order = ((start + k) % n_edges for k in range(n_edges))
    last_taken = False
    for idx in order:
        if not feasible[idx]:
            last_taken = False
            continue
        if last_taken:
            last_taken = False
        else:
            matched.append((nodes[idx], nodes[(idx + 1) % n]))
            last_taken = True
    return matched, feasible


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

    # ---- Step 2: inter-orbit edges as a one-laser matching per ring ----
    # The rings are persistent (Observation #1). Within each closed loop we
    # keep the active inter-orbit links as a maximum matching of the feasible
    # ring edges, so every satellite drives at most one lateral laser (Eq. 12)
    # and each link is a mutual facing pair (Observation #3 / Eq. 13). A
    # per-node "pick the left candidate" rule cannot do this: both endpoints of
    # a ring edge would point away from each other and the link never confirms.
    loops = _reconstruct_loops(ring_neighbors)
    inter_links = []
    re_acquisition = set()
    for nodes, closed in loops:
        n = len(nodes)
        matched, feasible = _match_ring(nodes, closed, positions, velocities,
                                        omega_max, d_max)
        for u, v in matched:
            inter_links.append((min(u, v), max(u, v)))
        # Re-acquisition: a satellite with at least one ring edge but no
        # feasible one this frame has lost its inter-orbit peer (distance/ω_max).
        for i in range(n):
            incident = []
            if closed:
                incident = [feasible[(i - 1) % n], feasible[i]]
            else:
                if i > 0:
                    incident.append(feasible[i - 1])
                if i < n - 1:
                    incident.append(feasible[i])
            if incident and not any(incident):
                re_acquisition.add(nodes[i])

    return intra_links, inter_links, re_acquisition
