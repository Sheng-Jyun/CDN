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
# Uses greedy 1-to-1 nearest-neighbour matching between each pair of
# adjacent orbits.  The 1-to-1 constraint ensures that each satellite
# has at most one forward and one backward inter-orbit candidate, which
# is critical for the mutual-confirmation step in Algorithm 1.
# ---------------------------------------------------------------------------

def _match_adjacent_orbits(positions, sats_curr, sats_next):
    """
    Greedy 1-to-1 nearest-neighbour matching between two adjacent orbits.
    Sorts all cross-orbit pairs by distance and assigns greedily so that
    each satellite is matched at most once.
    """
    pairs = []
    for s in sats_curr:
        for q in sats_next:
            d = np.linalg.norm(positions[s] - positions[q])
            pairs.append((d, s, q))
    pairs.sort()

    matched_curr, matched_next = set(), set()
    forward, backward = {}, {}

    for _, s, q in pairs:
        if s in matched_curr or q in matched_next:
            continue
        forward[s] = q
        backward[q] = s
        matched_curr.add(s)
        matched_next.add(q)

    return forward, backward


def build_rings(positions, orbit_partition, orbit_order, velocities=None):
    """
    Build inter-orbit rings by 1-to-1 nearest-neighbour matching across
    adjacent orbital planes.

    Args:
        positions:       [N, 3] satellite ECI positions at reference time
        orbit_partition:  {orbit_id: [sorted sat indices]}
        orbit_order:      list of orbit_ids sorted by ascending RAAN
        velocities:      [N, 3] (accepted for API compat, not used here)

    Returns:
        ring_neighbors: {sat_idx: [prev_orbit_neighbor, next_orbit_neighbor]}
        rings:          list of rings, sorted largest-first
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

    ring_neighbors = {}
    all_sats = set(forward_all.keys()) | set(backward_all.keys())
    for s in all_sats:
        ring_neighbors[s] = [backward_all.get(s), forward_all.get(s)]

    # Trace rings by following forward links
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
        if len(ring) > 1:
            rings.append(ring)

    rings.sort(key=len, reverse=True)
    return ring_neighbors, rings
