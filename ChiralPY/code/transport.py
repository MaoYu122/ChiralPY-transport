"""Thermal conductivity, phonon angular momentum and magnetization in the RTA."""

from pathlib import Path

import numpy as np

from library import compute_AM

H_BAR = 1.05457266e-34
KB = 1.38e-23
MEV_J = 1.602e-22
E_CHARGE = 1.602176634e-19
U_TO_KG = 1.66053906892e-27
TEMPERATURES = np.arange(1, 51)
LENGTHS = {'bulk': np.inf, '1mm': 1e-3, '10um': 1e-5, '1um': 1e-6, '100nm': 1e-7}


def read_modes(prefix, cell):
    """Match ALAMODE velocities and polarization vectors by full q index."""
    nmodes = 3 * len(cell)
    velocity_file = Path(prefix + '.phvel_all')
    modes = np.loadtxt(velocity_file).reshape(-1, nmodes, 8)
    nq = len(modes)
    index = modes[:, 0, 1].astype(int) - 1
    labels = modes[:, 0, 0].astype(int) - 1
    if (not np.array_equal(np.sort(index), np.arange(nq))
            or not np.all(modes[:, :, 2] == np.arange(1, nmodes + 1))
            or not np.all(modes[:, :, :2] == modes[:, :1, :2])):
        raise ValueError('Inconsistent q or branch indices in .phvel_all')
    with velocity_file.open() as f:
        q = np.array([line.split('=')[1].split() for line in f if line.startswith('## xk')], float)

    with open(prefix + '.mesh.evec') as f:
        next(f)
        lattice = np.loadtxt(f, max_rows=3) * .529177210903
        for line in f:
            if line.startswith('# Atomic masses'):
                masses = np.fromstring(line.split(':')[1], sep=' ')
                break
        else:
            raise ValueError('Missing atomic masses in .mesh.evec')
        points, branches = [], []

        def components():
            for line in f:
                if line.startswith('## kpoint'):
                    points.append(line.split(':')[1].split())
                elif line.startswith('### mode'):
                    branches.append(int(line.split(':')[0].split()[-1]))
                elif line.strip() and not line.startswith('#'):
                    yield line

        data = np.loadtxt(components())
    if not np.allclose(lattice, cell.cell, atol=1e-5, rtol=0):
        raise ValueError('The transport mesh and POSCAR-unitcell use different lattices')
    if (branches != list(range(1, nmodes + 1)) * nq or len(points) != nq
            or not np.allclose(np.array(points, float)[index], q, atol=1e-6, rtol=0)):
        raise ValueError('The q points or branches in .mesh.evec and .phvel_all differ')
    eigs = (data[:, 0] + 1j * data[:, 1]).reshape(nq, nmodes, len(cell), 3)[index]
    if not np.allclose(np.sum(abs(eigs)**2, axis=(2, 3)), 1., rtol=5e-6):
        raise ValueError('Invalid polarization vectors')
    mass = dict(zip(dict.fromkeys(cell.symbols), masses, strict=True))
    mass = np.array([mass[s] for s in cell.symbols])
    if not np.allclose(mass, cell.masses, rtol=.01):
        raise ValueError('Atomic masses in .mesh.evec do not match POSCAR-unitcell')
    return modes[:, :, 3], modes[:, :, 5:], compute_AM(eigs), labels, q, mass


def read_lifetimes(prefix, frequency, labels, q):
    """Combine three-phonon and isotope linewidths at the irreducible q points."""
    text = Path(prefix + '.result').read_text()
    grid = text.split('#KPOINT\n')[1].split('#END KPOINT')[0].splitlines()
    points = np.array([line.split()[1:4] for line in grid[2:]], float)
    irreducible, first = np.unique(labels, return_index=True)
    if (not np.array_equal(irreducible, np.arange(len(points)))
            or not np.allclose(points - q[first], np.rint(points - q[first]), atol=1e-6, rtol=0)):
        raise ValueError('Inconsistent irreducible q points in .result')
    if list(map(float, text.split('#TEMPERATURE\n')[1].splitlines()[0].split())) != [1, 50, 1]:
        raise ValueError('The RTA temperature grid must be 1 to 50 K in steps of 1 K')

    nirr, nmodes = len(points), frequency.shape[1]
    table = text.split('##Phonon Frequency\n')[1].split('##END Phonon Frequency')[0]
    modes = np.loadtxt(table.splitlines())
    isotope = np.loadtxt(prefix + '.self_isotope')
    omega = modes[:, 2].reshape(nirr, nmodes)
    if (not np.all(modes[:, 0].reshape(nirr, nmodes) == np.arange(1, nirr + 1)[:, None])
            or not np.all(modes[:, 1].reshape(nirr, nmodes) == np.arange(1, nmodes + 1))
            or not np.array_equal(modes[:, :2], isotope[:, :2])
            or not np.allclose(modes[:, 2], isotope[:, 2], atol=.001, rtol=0)
            or not np.allclose(omega, frequency[first], atol=.006, rtol=0)):
        raise ValueError('Inconsistent mode frequencies in the transport files')

    gamma = np.empty((nirr, nmodes, len(TEMPERATURES)))
    blocks = text.split('#GAMMA_EACH\n')[1:]
    for block, mode in zip(blocks, modes, strict=True):
        rates, end, _ = block.partition('#END GAMMA_EACH')
        if not end:
            raise ValueError('Incomplete linewidth block in .result')
        lines = rates.splitlines()
        i, j = map(int, lines[0].split())
        if (i, j) != tuple(mode[:2]):
            raise ValueError('Inconsistent linewidth indices in .result')
        gamma[i - 1, j - 1] = np.array(lines[2 + int(lines[1]):], float).reshape(len(TEMPERATURES))
    gamma += isotope[:, 3].reshape(nirr, nmodes, 1)
    for i, row in enumerate(omega):
        start = 0
        for stop in range(1, nmodes + 1):
            if stop == nmodes or abs(row[stop] - row[start]) >= 1e-3:
                if stop - start > 1:
                    gamma[i, start:stop] = gamma[i, start:stop].mean(axis=0)
                start = stop
    active = (omega[:, :, None] >= 1e-6) & np.isfinite(gamma) & (gamma > 0)
    tau = np.divide(1e12 / (4 * np.pi * 2.99792458e10), gamma,
                    out=np.zeros_like(gamma), where=active)
    # Keep the lifetime precision of ALAMODE's analyze_phonons tables (ps).
    return np.char.mod('%.6g', tau).astype(float)


def calculate_transport(prefix, phonon):
    cell = phonon.primitive
    frequency, velocity, atomic, labels, q, mass = read_modes(prefix, cell)
    tau = read_lifetimes(prefix, frequency, labels, q)
    energy = np.maximum(np.round(frequency * .12398, 6), .001) * MEV_J
    speed = np.linalg.norm(velocity, axis=2)
    boundary = 1e-12 * speed[None, :, :] / np.array(list(LENGTHS.values()))[:, None, None]
    volume = abs(np.linalg.det(cell.cell)) * 1e-30
    prefactor = 1e-12 / (len(q) * volume)

    response = {'kappa': energy[:, :, None] * velocity,
                'alpha': -H_BAR * np.round(atomic.sum(axis=2), 6)}
    if phonon.nac_params is not None:
        born = phonon.nac_params['born']
        gamma = E_CHARGE * born.swapaxes(1, 2) / (2 * mass[:, None, None] * U_TO_KG)
        response['chi'] = -H_BAR * np.einsum('aik,qbak->qbi', gamma, atomic)

    tensors = {name: np.empty((len(LENGTHS), len(TEMPERATURES), 3, 3)) for name in response}
    for it, temperature in enumerate(TEMPERATURES):
        intrinsic = tau[labels, :, it]
        effective = intrinsic / (1. + boundary * intrinsic)
        x = energy / (KB * temperature)
        derivative = x / temperature * np.exp(-x) / np.expm1(-x)**2
        weights = effective * derivative
        thermal = weights * (x < 50.)
        for name, values in response.items():
            tensors[name][:, it] = prefactor * np.einsum(
                'sqb,qbi,qbj->sij', weights if name == 'chi' else thermal, values, velocity, optimize=True)
    return tensors
