"""Endpoint-only seed for addition to a rotating adsorbate on a slab."""

from pathlib import Path
import argparse
import numpy as np
from ase.io import read, write
from ase.mep import NEB
from scipy.spatial.transform import Rotation

from ogkmc.sites.stability import BandSettings


def _unit(v):
    n = np.linalg.norm(v)
    if n < 1.0e-7:
        raise ValueError("Undefined orientation")
    return v / n


def addition_guide(start, end, axis_start=-3, axis_end=-2, incoming=-1, images=3):
    """Approach the near side of a diatomic, then turn the product about its axis.

    The slab surface is parallel to the first two cell vectors. Use the
    azimuth of the incoming atom and the final bond angle and length.
    All geometry adjustments are confined to the initial guesses.
    """
    if type(images) is not int or images < 1:
        raise ValueError("A positive interior image count is required")
    normal = _unit(np.cross(start.cell[0], start.cell[1]))
    axis = _unit(end.get_distance(axis_start, axis_end, vector=True, mic=True))
    v = end.get_distance(axis_end, incoming, vector=True, mic=True)
    along = np.dot(v, axis) * axis
    radius = np.linalg.norm(v - along)
    arrival = start.get_distance(axis_end, incoming, vector=True, mic=True)
    arrival -= np.dot(arrival, normal) * normal
    near = _unit(arrival - np.dot(arrival, axis) * axis)
    far = _unit(v - along)
    angle = float(np.arctan2(axis @ np.cross(near, far), near @ far))
    # Pick the lower excursion toward the slab when the two arcs are similar.
    if abs(angle) > np.pi * 0.8:

        def height(a):
            return normal @ Rotation.from_rotvec(a * 0.5 * axis).apply(near)

        alt = angle - np.copysign(2 * np.pi, angle)
        if height(alt) > height(angle):
            angle = alt

    def rotated(t):
        trial = end.copy()
        trial.positions[incoming] += along + radius * Rotation.from_rotvec(t * axis).apply(near) - v
        return trial

    n = max(1, int(np.ceil(abs(angle) * radius / 0.76)))
    band = [start.copy() for _ in range(images + 1)] + [rotated(0)]
    NEB(band, method="improvedtangent").interpolate(method="idpp", mic=True)
    lengths = [m.get_distance(axis_start, axis_end, mic=True) for m in (start, end)]
    for m, length in zip(band[1:-1], np.linspace(*lengths, images + 2)[1:-1]):
        m.set_distance(axis_start, axis_end, length, fix=0.5, mic=True)
    return band + [rotated(t) for t in np.linspace(0, angle, n + 1)[1:-1]] + [end.copy()]


def approach_variant(near, *, lateral=0.0, precursor=0.0):
    """Pd(111) ablations based on the four-interval near-side approach.

    The last three atoms are O,O,H. Either bow the incoming H trajectory
    toward the O₂ axis or seed a possible precursor H site on that axis.
    """
    if len(near) < 6 or bool(lateral) == bool(precursor):
        raise ValueError("Choose a single guide variant with a near-side band")
    band = [frame.copy() for frame in near]
    start = band[0]
    normal = _unit(np.cross(start.cell[0], start.cell[1]))
    axis = start.get_distance(-3, -2, mic=True, vector=True)
    if lateral:
        arrival = start.get_distance(-2, -1, mic=True, vector=True)
        side = _unit(np.cross(normal, arrival))
        if side @ axis < 0:
            side = -side
        for i, frame in enumerate(band[1:4], 1):
            frame.positions[-1] += lateral * np.sin(i * np.pi / 4) * side
        return band
    if precursor <= 0:
        raise ValueError("Use a positive precursor displacement")
    pose = start.copy()
    axis = _unit(axis - normal * (axis @ normal))
    site = start.positions[-3] + precursor * axis
    pose.positions[-1] = site + normal * ((start.positions[-1] - site) @ normal)
    count = int(np.ceil(precursor / 0.8))
    route = [start.copy() for _ in range(count)] + [pose]
    NEB(route, method="improvedtangent").interpolate(method="idpp", mic=True)
    approach = [pose.copy() for _ in range(4)] + [band[4]]
    NEB(approach, method="improvedtangent").interpolate(method="idpp", mic=True)
    lengths = [m.get_distance(-3, -2, mic=True) for m in (start, band[4])]
    for im, length in zip(approach[1:-1], np.linspace(*lengths, 5)[1:-1]):
        im.set_distance(-3, -2, length, fix=0.5, mic=True)
    return route + approach[1:] + band[5:]


def prepare(path, *, start_climbing=False):
    """Select controls and, if necessary, seed a near-side OOH intermediate.

    Keep supplied interior frames. Only guide a pair of endpoints with one
    unambiguous O–H addition to an intact O₂ and opposed lateral directions.
    """
    if len(path) < 2:
        raise ValueError("Two endpoints are required")
    a, b = path[0], path[-1]
    if not np.array_equal(a.numbers, b.numbers):
        raise ValueError("Atom mapping changed")
    oxygens = np.flatnonzero(a.numbers == 8)
    pairs = [(o, h) for h in np.flatnonzero(a.numbers == 1) for o in oxygens]
    bonds = [
        {(o, h) for o, h in pairs if frame.get_distance(o, h, mic=True) < 1.20} for frame in (a, b)
    ]
    # On independent displaced hop paths, the conservative switch with
    # absolute pausing was more reliable than either relative cutoff.
    if len(path) > 2 and not any(bonds) and not start_climbing:
        return path, BandSettings(steps=45, retry=True, verify_mesh=True)
    settings = BandSettings.fast(stiff_bonds=any(bonds), start_climbing=start_climbing)
    if len(path) > 2 or len(bonds[1] ^ bonds[0]) != 1 or start_climbing:
        return path, settings
    reverse = bool(bonds[0] - bonds[1])
    if reverse:
        a, b = b, a
    [(o, h)] = bonds[0] ^ bonds[1]
    others = [
        i
        for i in oxygens
        if i != o and all(frame.get_distance(i, o, mic=True) < 1.65 for frame in (a, b))
    ]
    if len(others) != 1 or a.get_distance(o, h, mic=True) < 1.6:
        return path, settings
    if any(idx in c.get_indices() for c in a.constraints for idx in [others[0], o, h]):
        return path, settings
    normal = _unit(np.cross(a.cell[0], a.cell[1]))

    def lateral(frame):
        v = frame.get_distance(o, h, mic=True, vector=True)
        return v - normal * (normal @ v)

    u, v = lateral(a), lateral(b)
    # Require an azimuth change greater than 120 degrees.
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 0.1 or _unit(u) @ _unit(v) >= -0.5:
        return path, settings
    band = addition_guide(a, b, others[0], o, h)
    return (band[::-1] if reverse else band), settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = read(Path(__file__).parent / "inputs" / (args.case + ".extxyz"), ":")
    if args.output.exists():
        raise FileExistsError(args.output)
    band, settings = prepare(path)
    write(args.output, band, write_results=False)
    print(settings)
