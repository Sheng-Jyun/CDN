"""
Orbit Partition and Inter-orbit Ring Construction.

- assign_orbits:      RAAN-based satellite-to-orbit assignment (72 planes)
- sort_within_orbit:  along-track angular sorting within each orbit
- build_rings:        nearest-neighbor ring detection across adjacent orbits
"""

import math
import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------------------
# Orbit Partition  (Paper Section 3.1, orbit partition O)
# ---------------------------------------------------------------------------

def assign_orbits(entries, n_planes=72, positions=None, velocities=None):
    """
    Assign satellites to orbital planes using RAAN grid alignment.

    If positions/velocities are supplied the RAAN is derived from the
    angular-momentum vector (more robust); otherwise the TLE RAAN field
    is used directly.

    Returns:
        orbit_partition: dict {orbit_id: [sat_index, ...]}
        sat_to_orbit:    dict {sat_index: orbit_id}
    """
    raans = []
    valid_indices = []

    if positions is not None and velocities is not None:
        for i in range(len(entries)):
            r, v = positions[i], velocities[i]
            if np.linalg.norm(r) < 1.0:
                continue
            h = np.cross(r, v)
            raan = math.degrees(math.atan2(h[0], -h[1])) % 360
            raans.append(raan)
            valid_indices.append(i)
    else:
        for i, e in enumerate(entries):
            if math.isnan(e['raan']):
                continue
            raans.append(e['raan'])
            valid_indices.append(i)

    if not valid_indices:
        return {}, {}

    step = 360.0 / n_planes
    raans_np = np.array(raans)
    remainders = raans_np % step
    counts, edges = np.histogram(remainders, bins=50, range=(0, step))
    peak_idx = np.argmax(counts)
    offset = (edges[peak_idx] + edges[peak_idx + 1]) / 2.0

    orbit_partition = defaultdict(list)
    sat_to_orbit = {}

    for j, idx in enumerate(valid_indices):
        norm_r = (raans[j] - offset) % 360.0
        plane_idx = int(round(norm_r / step)) % n_planes
        orbit_partition[plane_idx].append(idx)
        sat_to_orbit[idx] = plane_idx

    return dict(orbit_partition), sat_to_orbit


# ---------------------------------------------------------------------------
# Intra-orbit sorting
# ---------------------------------------------------------------------------

def sort_within_orbit(orbit_sats, positions, velocities):
    """
    Sort satellites within an orbital plane by along-track angular position.

    Projects each satellite position onto the orbital plane and computes
    the angle from the ascending-node direction.
    """
    if len(orbit_sats) < 2:
        return list(orbit_sats)

    h_vectors = [np.cross(positions[s], velocities[s]) for s in orbit_sats]
    h_avg = np.mean(h_vectors, axis=0)
    h_norm = np.linalg.norm(h_avg)
    if h_norm < 1e-10:
        return list(orbit_sats)
    h_hat = h_avg / h_norm

    z_hat = np.array([0.0, 0.0, 1.0])
    n = np.cross(z_hat, h_hat)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-10:
        n = np.array([1.0, 0.0, 0.0])
    else:
        n = n / n_norm
    m = np.cross(h_hat, n)

    def angle_key(s):
        r = positions[s]
        return math.atan2(np.dot(r, m), np.dot(r, n))

    return sorted(orbit_sats, key=angle_key)


# ---------------------------------------------------------------------------
# Inter-orbit Ring Construction  (Paper Section 2.2, Observation #1)
#
# Rank-preserving 1-to-1 matching between adjacent orbits. Satellites in each
# plane are already sorted along-track (sort_within_orbit), so rank r in plane
# j and rank r in plane j+1 sit at (nearly) the same argument of latitude.
# Matching by rank therefore threads a consistent forward link across every
# plane, producing the paper's long-lived closed-loop rings (Observation #1).
#
# Greedy *geometric* nearest-neighbour matching does NOT preserve rank: the
# closest satellite in the next plane can be at a different along-track phase,
# so the forward chain drifts and the rings shatter into many short fragments.
# The 1-to-1 constraint is kept (each satellite gets at most one forward and
# one backward candidate) for the mutual-confirmation step in Algorithm 1.
# ---------------------------------------------------------------------------

def _match_adjacent_orbits(positions, sats_curr, sats_next):
    """
    Rank-preserving 1-to-1 matching between two adjacent orbits.

    sats_curr / sats_next are along-track-sorted satellite indices. Rank r in
    one plane is matched to rank r in the next, aligning the rings by phase so
    forward links thread the whole constellation. When plane sizes differ, the
    surplus high-rank satellites in the larger plane are left unmatched (they
    fall to re-acquisition that frame), rather than being force-matched to a
    geometrically distant peer.
    """
    forward, backward = {}, {}
    m = min(len(sats_curr), len(sats_next))
    for r in range(m):
        s, q = sats_curr[r], sats_next[r]
        forward[s] = q
        backward[q] = s
    return forward, backward


def build_rings(positions, orbit_partition, orbit_order, velocities=None):
    """
    Build the inter-orbit ring partition R by rank-preserving matching across
    adjacent orbital planes, then keep only the closed loops.

    Per the paper (§2.2/§3.1) the ring partition organizes a *subset* of
    satellites into a small number of long-lived closed-loop rings; the
    candidate set of an on-ring satellite is its two ring neighbours (Eq. 10).
    Rank-preserving matching threads a forward link through every plane, so the
    satellites present in all planes close into full-length rings. Satellites in
    over-populated planes that have no rank-consistent partner form open chains
    and are simply off-ring (no inter-orbit candidates) — they are excluded from
    ring_neighbors rather than force-paired to a distant satellite.

    Args:
        positions:       [N, 3] satellite ECI positions at reference time
        orbit_partition:  {orbit_id: [sorted sat indices]}
        orbit_order:      list of orbit_ids sorted by ascending RAAN
        velocities:      [N, 3] (accepted for API compat, not used here)

    Returns:
        ring_neighbors: {sat_idx: [prev_orbit_neighbor, next_orbit_neighbor]}
                        for on-ring satellites only
        rings:          list of closed rings, sorted largest-first
    """
    n_orbits = len(orbit_order)
    forward_all = {}
    backward_all = {}

    for j in range(n_orbits):
        oid_curr = orbit_order[j]
        oid_next = orbit_order[(j + 1) % n_orbits]
        sats_curr = orbit_partition.get(oid_curr, [])
        sats_next = orbit_partition.get(oid_next, [])
        if not sats_curr or not sats_next:
            continue
        fwd, bwd = _match_adjacent_orbits(positions, sats_curr, sats_next)
        forward_all.update(fwd)
        backward_all.update(bwd)

    # Trace forward links and keep only the closed loops (true rings). An open
    # chain ends at a satellite with no forward link, or re-enters an earlier
    # loop; its satellites are off-ring.
    visited = set()
    rings = []
    for start in sorted(forward_all.keys()):
        if start in visited:
            continue
        ring = [start]
        visited.add(start)
        cur = forward_all.get(start)
        while cur is not None and cur != start and cur not in visited:
            ring.append(cur)
            visited.add(cur)
            cur = forward_all.get(cur)
        if cur == start and len(ring) > 2:   # closed loop
            rings.append(ring)

    rings.sort(key=len, reverse=True)

    # Ring neighbours are defined only for on-ring satellites (C_s = N_s^R).
    ring_neighbors = {}
    for ring in rings:
        m = len(ring)
        for i, s in enumerate(ring):
            ring_neighbors[s] = [ring[(i - 1) % m], ring[(i + 1) % m]]

    return ring_neighbors, rings
