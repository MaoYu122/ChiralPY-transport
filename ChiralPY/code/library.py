"""High-symmetry paths, phonon angular momentum and pseudo-angular momentum."""

from pathlib import Path

import numpy as np

nk_p = 40
path_dir = Path(__file__).resolve().parents[1] / 'kpath_band_phonon'


def rec_latt(a):
    volume = np.dot(a[0], np.cross(a[1], a[2]))
    return 2 * np.pi * np.cross(a[[1, 2, 0]], a[[2, 0, 1]]) / volume


def hsym_path(sg_no, bvec):
    """Interpolate each path separately, retaining both endpoints."""
    lines = (path_dir / f'KPOINTS_{sg_no}.txt').read_text().splitlines()[4:]
    points = [line.split() for line in lines if line.strip()]
    qpts, lenk, kpath, symbol = [], [], [], []
    for start, end in zip(points[::2], points[1::2]):
        q1, q2 = np.array([start[:3], end[:3]], dtype=float)
        labels = [r'$\Gamma$' if 'Gamma' in p[-1] else f'${p[-1]}$' for p in (start, end)]
        left, right = labels
        if not symbol:
            symbol.append(left)
        elif symbol[-1] != left:
            symbol[-1] += '|' + left
        symbol.append(right)
        kpath.append(left + '-' + right)
        step = np.linalg.norm(((q2 - q1) / (nk_p - 1)) @ bvec)
        lenk.extend((lenk[-1] if lenk else 0.) + np.arange(nk_p) * step)
        qpts.extend(q1 + np.arange(nk_p)[:, None] * (q2 - q1) / (nk_p - 1))
    return np.array(qpts), np.array(lenk), kpath, symbol


def little_group(q, rotations):
    """Return operations taking q to q and to -q modulo reciprocal vectors."""
    rq = q @ np.linalg.inv(rotations)
    return [np.flatnonzero(np.all(abs(d - np.rint(d)) < 1e-5, axis=1))
            for d in (rq - q, rq + q)]


def pam_rotation(group, cart):
    for order, trace in ((3, 0), (4, 1)):
        for i in group:
            r = cart[i]
            if np.linalg.det(r) > 0 and np.isclose(np.trace(r), trace, atol=1e-6):
                axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
                return i, order, axis / np.linalg.norm(axis)


def cal_sp(q, rotations, cart):
    """Select AM, helicity and PAM from the little group of a path."""
    group, reversed_group = little_group(q, rotations)
    det = np.rint(np.linalg.det(cart))
    axial = det[:, None, None] * cart
    projector = axial[group].sum(axis=0) - axial[reversed_group].sum(axis=0)
    allowed = np.linalg.norm(projector, axis=1) > 1e-6
    helicity = np.all(det[group] > 0)
    pam = pam_rotation(group, cart) if helicity else None
    if pam and not np.any(abs(allowed * pam[2]) > 1e-6):
        pam = None
    return allowed, helicity, pam


def compute_AM(eigs):
    """Right minus left circular polarization, in x, y, z order per atom."""
    return np.cross(eigs.conj(), eigs).imag


def compute_PAM(qpoint, eigs, operation, symmetry, cart, positions):
    i, order, _ = operation
    rotation = symmetry.symmetry_operations['rotations'][i]
    translation = symmetry.symmetry_operations['translations'][i]
    target = symmetry.atomic_permutations[i]
    pos = positions[target]
    phase = ((pos - translation) @ np.linalg.inv(rotation).T - pos) @ qpoint
    matrix = np.zeros((len(pos), len(pos)), dtype=complex)
    matrix[target, np.arange(len(pos))] = np.exp(2j * np.pi * phase)
    operators = (np.kron(np.eye(len(pos)), cart[i]), np.kron(matrix, np.eye(3)),
                 np.kron(matrix, cart[i]))
    pam = np.array([np.angle(np.diag(eigs.conj().T @ op @ eigs)) for op in operators])
    pam *= -order / (2 * np.pi)
    pam[2] %= order
    pam[2, abs(pam[2] - order) < 1e-5] = 0.
    return pam.T
