"""Phonon dispersion, angular momenta, helicity and cycloidicity."""

import json

import numpy as np

from library import cal_sp, compute_AM, compute_PAM, hsym_path, little_group, nk_p, pam_rotation, rec_latt
from plot import plot_band, plot_vector

factor = 64.6541380
H_BAR = 1.0545718e-34
E_CHARGE = 1.60217662e-19
U_TO_KG = 1.66053906660e-27
MU_NUCLEAR = 5.0507837e-27


def write_modes(filename, header, columns, fmt):
    with filename.open('w', encoding='utf-8') as f:
        f.write(header + '\n')
        for branch in np.dstack(columns):
            np.savetxt(f, branch, fmt=fmt)
            f.write('\n\n')


def calculate_band(phonon, output):
    cell = phonon.primitive
    symmetry = phonon.primitive_symmetry
    rotation = symmetry.symmetry_operations['rotations']
    cart = cell.cell.T @ rotation @ np.linalg.inv(cell.cell.T)
    bvec = rec_latt(cell.cell)
    qpts, lenk, kpath, symbol = hsym_path(symmetry.dataset.number, bvec)
    kpts = qpts @ bvec
    direction = np.zeros_like(kpts)
    length = np.linalg.norm(kpts, axis=1, keepdims=True)
    np.divide(kpts, length, out=direction, where=length > 1e-12)

    nmodes = 3 * len(cell)
    energy = np.empty((nmodes, len(qpts)))
    velocity = np.empty((*energy.shape, 3))
    am = np.empty_like(velocity)
    pam = np.zeros_like(velocity)
    helicity = np.zeros_like(energy)
    paths = {'Jx': [], 'Jy': [], 'Jz': [], 'PAM': []}
    pam_info = []
    magnetic = phonon.nac_params is not None
    if magnetic:
        born = phonon.nac_params['born']
        gamma = born.diagonal(axis1=1, axis2=2) * E_CHARGE / (2 * cell.masses[:, None] * U_TO_KG)
        moment = np.empty_like(velocity)

    for ipath, label in enumerate(kpath):
        start = ipath * nk_p
        segment = slice(start, start + nk_p)
        q1, q2 = qpts[start], qpts[start + nk_p - 1]
        allowed, helical, operation = cal_sp(q1 + .61 * (q2 - q1), rotation, cart)
        for name, active in zip(('Jx', 'Jy', 'Jz'), allowed):
            if active:
                paths[name].append(label)
        if operation:
            paths['PAM'].append(label)
            axis = ','.join(str(int(x)) for x in np.rint(operation[2]))
            pam_info.append(f'{label}({ipath + 1}) C{operation[1]} [{axis}]')

        for ik, qpoint in enumerate(qpts[segment], start):
            dmat = phonon.get_dynamical_matrix_at_q(qpoint)
            velocity[:, ik] = phonon.get_group_velocity_at_q(qpoint)
            values, eigs = np.linalg.eigh(dmat)
            energy[:, ik] = np.sign(values) * np.sqrt(abs(values)) * factor
            atomic = compute_AM(eigs.T.reshape(nmodes, len(cell), 3))
            endpoint = ik in (start, start + nk_p - 1)
            am[:, ik] = np.where(allowed | endpoint, atomic.sum(axis=1), 0.)
            if magnetic:
                magnetic_am = (atomic * gamma).sum(axis=1)
                moment[:, ik] = np.where(allowed, magnetic_am * H_BAR / MU_NUCLEAR, 0.)
            op = operation
            if endpoint:
                group, _ = little_group(qpoint, rotation)
                invariant = np.allclose(2 * qpoint, np.rint(2 * qpoint), rtol=0, atol=1e-5)
                op = None if invariant else pam_rotation(group, cart)
            if op:
                pam[:, ik] = compute_PAM(qpoint, eigs, op, symmetry, cart, cell.scaled_positions)

        gaps = np.mean(abs(np.diff(energy[:, segment], axis=0)), axis=1)
        inner = slice(start + 1, start + nk_p - 1)
        for j in np.flatnonzero(gaps < 1e-3):
            pair = slice(j, j + 2)
            am[pair, inner] = am[pair, inner].mean(axis=0)
            if operation:
                pam[pair, inner, 2] = pam[pair, inner, 2].mean(axis=0)
            if magnetic:
                moment[pair, segment] = moment[pair, segment].mean(axis=0)
        if helical:
            helicity[:, segment] = np.sum(direction[segment] * am[:, segment], axis=2)

    cycloidicity = np.cross(direction, am)
    distance = np.broadcast_to(lenk, energy.shape)
    header = '# PAM:' + (' ' + ', '.join(pam_info) if pam_info else '')
    header += '\n#   lenk          enk(meV)      l_s        l_o       l_ph            v_x             v_y             v_z             J_x             J_y             J_z           Helicity'
    write_modes(output / 'band.dat', header, (distance, energy, pam, velocity, am, helicity),
                '%10.7f %15.7f' + ' %10.5f' * 3 + ' %15.7f' * 7)
    np.savetxt(output / 'kpoints.dat', np.column_stack((qpts, kpts)), fmt='%15.7f' * 6,
               header='#(k1,k2,k3) and (kx,ky,kz) represent direct and Cartesian coordinates of k points.\n'
                      '#         k1             k2             k3             kx             ky             kz', comments='')
    for key in ('Jx', 'Jy', 'Jz'):
        paths[key] = paths[key] or ['']
    with (output / 'kpaths_nonzero_AM_PAM.json').open('w') as f:
        json.dump(paths, f, indent=4)
    plot_band(output / 'band.png', lenk, symbol, energy, am, helicity, pam[:, :, 2] if pam_info else None)
    write_modes(output / 'Cycloidicity.dat',
                '# P:phonon cycloidicity vector\n#   lenk           enk(meV)        P_x           P_y           P_z           |P|',
                (distance, energy, cycloidicity, np.linalg.norm(cycloidicity, axis=2)),
                ' %10.7f %15.7f' + ' %13.7f' * 4)
    plot_vector(output / 'Cycloidicity.png', lenk, symbol, energy, cycloidicity, 'P')
    if magnetic:
        write_modes(output / 'MagBand.dat',
                    '# M:phonon magnetic moment\n#   lenk          enk(meV)        M_x(μₙ)          M_y             M_z             M_abs',
                    (distance, energy, moment, np.linalg.norm(moment, axis=2)),
                    '%10.7f %15.7f' + ' %15.9f' * 4)
        plot_vector(output / 'MAGBAND.png', lenk, symbol, energy, moment, 'M')
