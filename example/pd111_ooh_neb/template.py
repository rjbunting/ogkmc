"""Transfer a clean reaction to the nearest matching site in the same Pd(111) cell."""

from pathlib import Path
import argparse
import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from ase.mep import NEB
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation, Slerp


def mic(delta, a):
    return find_mic(delta.reshape(-1, 3), a.cell, a.pbc)[0].reshape(delta.shape)


def rigid_tail(band, index, intervals=5):
    """Reorient OOH without collapsing its bonds during interpolation."""
    if intervals < 2 or not 0 <= index < len(band) - 1:
        raise ValueError("Choose two distinct poses and at least two intervals")
    left, right = band[index], band[-1]

    def orientation(frame):
        v = frame.get_distance(-2, -3, mic=True, vector=True)
        w = frame.get_distance(-2, -1, mic=True, vector=True)
        if not (
            1.1 < np.linalg.norm(v) < 1.8
            and 0.8 < np.linalg.norm(w) < 1.2
            and np.linalg.norm(np.cross(v, w)) > 1.0e-6
        ):
            raise ValueError("Expected bent OOH at both ends of the rotation")
        x = v / np.linalg.norm(v)
        z = np.cross(x, w)
        z /= np.linalg.norm(z)
        axes = np.stack([x, np.cross(z, x), z], axis=1)
        return axes, np.stack([v, w]) @ axes

    f0, v0 = orientation(left)
    f1, v1 = orientation(right)
    rot = Slerp([0, 1], Rotation.from_matrix([f0, f1]))
    result = band[: index + 1]
    for t in np.linspace(0, 1, intervals + 1)[1:-1]:
        pose = left.copy()
        positions = left.positions + t * mic(right.positions - left.positions, left)
        positions[[-3, -1]] = positions[-2] + ((1 - t) * v0 + t * v1) @ rot(t).as_matrix().T
        pose.set_positions(positions)
        result.append(pose)
    return result + [right.copy()]


def transfer(a, b, clean, *, slab=100, repeats=(5, 5), landing=4, entry=2):
    """Preserve the clean approach and join it to the supplied endpoints.

    The clean and target slabs must have the same orientation and structure.
    Place a translated clean band by matching initial and final H sites,
    then register the slab atoms. Each target frame keeps its spectators.
    """
    if (
        not 0 <= landing < len(clean) - 1
        or entry < 1
        or len(repeats) != 2
        or min(repeats) < 1
        or slab < 1
    ):
        raise ValueError("Invalid template dimensions")
    first, last = clean[0], clean[-1]
    if not (
        len(first) == slab + 3
        and len(a) >= len(first)
        and len(a) == len(b)
        and np.array_equal(a.numbers, b.numbers)
        and all(np.array_equal(m.numbers, first.numbers) for m in clean)
        and all(
            m.get_chemical_symbols()[-3:] == ["O", "O", "H"]
            and np.array_equal(m.numbers[:slab], a.numbers[:slab])
            and np.allclose(m.cell, a.cell, rtol=0, atol=1.0e-7)
            and np.array_equal(m.pbc, a.pbc)
            for m in [a, b, *clean]
        )
    ):
        raise ValueError("Incompatible template layout")
    translations = np.array(
        [
            i * a.cell[0] / repeats[0] + j * a.cell[1] / repeats[1]
            for i in range(repeats[0])
            for j in range(repeats[1])
        ]
    )

    def offsets(source, target):
        return np.linalg.norm(
            mic(source.positions[-1] + translations - target.positions[-1], a), axis=1
        )

    error = np.maximum(offsets(first, a), offsets(last, b))
    if error.min() > 0.6:
        raise ValueError("No matching translation for this OOH reaction")
    shift = translations[error.argmin()]
    delta = mic(first.positions[:slab][None, :, :] + shift - a.positions[:slab, None, :], a)
    row, col = linear_sum_assignment(np.linalg.norm(delta, axis=-1))
    if np.max(np.linalg.norm(delta[row, col], axis=-1)) > 0.65:
        raise ValueError("Slab does not match a periodic translation")
    idx = np.r_[row, -3, -2, -1]

    def mapped(frame):
        xyz = np.vstack([frame.positions[col], frame.positions[-3:]]) + shift
        return a.positions[idx] + mic(xyz - a.positions[idx], a)

    translated = []
    for i, frame in enumerate(clean[: landing + 1]):
        trial = a.copy()
        pos = a.positions + mic(b.positions - a.positions, a) * (
            (i + entry) / (len(clean) - 1 + entry)
        )
        pos[idx] = mapped(frame)
        trial.set_positions(pos)
        translated.append(trial)
    initial = [a.copy() for _ in range(entry)] + [translated[0]]
    NEB(initial, method="improvedtangent").interpolate(method="idpp", mic=True)
    band = initial[:-1] + translated + [b.copy()]
    return rigid_tail(band, entry + landing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = Path(__file__).parent / "inputs"
    if args.output.exists():
        raise FileExistsError(args.output)
    a, b = read(d / "ooh_other.extxyz", ":")
    write(args.output, transfer(a, b, read(d / "bare_seed.extxyz", ":")), write_results=False)
