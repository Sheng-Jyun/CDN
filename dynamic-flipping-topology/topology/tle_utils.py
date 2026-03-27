"""
TLE file reading and SGP4 propagation utilities.

Reads standard 3-line TLE files, parses orbital elements,
and propagates satellite positions/velocities using SGP4.
"""

import math
import numpy as np
from datetime import datetime, timedelta
from sgp4.api import Satrec, jday


EARTH_RADIUS_KM = 6378.137


def read_tle(filepath):
    """
    Read a standard 3-line TLE file.

    Args:
        filepath: Path to TLE file (3-line format: name, line1, line2)

    Returns:
        List of dicts, each containing:
            name, l1, l2, epoch_dt, raan, mean_anomaly, satrec
    """
    entries = []

    with open(filepath, 'r') as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    i = 0
    while i + 2 < len(lines):
        name = lines[i]
        l1 = lines[i + 1]
        l2 = lines[i + 2]

        if not (l1.startswith('1') and l2.startswith('2')):
            i += 1
            continue

        year = int(l1[18:20])
        year = year + (1900 if year >= 57 else 2000)
        doy = float(l1[20:32])
        day_int = int(doy)
        frac = doy - day_int
        epoch_dt = (datetime(year, 1, 1)
                    + timedelta(days=day_int - 1)
                    + timedelta(seconds=frac * 86400))

        try:
            raan = float(l2[17:25].strip()) % 360
        except ValueError:
            raan = float('nan')

        try:
            mean_anomaly = float(l2[43:51].strip())
        except ValueError:
            mean_anomaly = 0.0

        try:
            satrec = Satrec.twoline2rv(l1, l2)
            entries.append({
                'name': name,
                'l1': l1,
                'l2': l2,
                'epoch_dt': epoch_dt,
                'raan': raan,
                'mean_anomaly': mean_anomaly,
                'satrec': satrec,
            })
        except Exception as e:
            print(f"  Warning: skipping {name}: {e}")

        i += 3

    return entries


def propagate_all(entries, dt):
    """
    Propagate all satellites to a given datetime using SGP4.

    Args:
        entries: List of satellite dicts (from read_tle)
        dt: Target datetime (UTC)

    Returns:
        positions:  [N, 3] ECI positions in km
        velocities: [N, 3] ECI velocities in km/s
        valid:      [N] boolean mask (False if propagation failed)
    """
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                  dt.second + dt.microsecond / 1e6)

    n = len(entries)
    positions = np.zeros((n, 3))
    velocities = np.zeros((n, 3))
    valid = np.ones(n, dtype=bool)

    for i, entry in enumerate(entries):
        e, r, v = entry['satrec'].sgp4(jd, fr)
        if e == 0:
            positions[i] = r
            velocities[i] = v
        else:
            valid[i] = False

    return positions, velocities, valid


def eci_to_lla(pos_eci):
    """
    Convert ECI position [x, y, z] (km) to geodetic (lat_deg, lon_deg, alt_km).
    Simplified spherical model (no oblateness).
    """
    x, y, z = pos_eci
    r = math.sqrt(x ** 2 + y ** 2 + z ** 2)
    lat = math.degrees(math.asin(z / r))
    lon = math.degrees(math.atan2(y, x))
    alt = r - EARTH_RADIUS_KM
    return lat, lon, alt
