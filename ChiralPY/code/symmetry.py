"""Symmetry-allowed transport components in the primitive Cartesian frame."""

import json

import numpy as np
import spglib

from transport import LENGTHS, TEMPERATURES

COMPONENTS = [i + j for i in 'xyz' for j in 'xyz']
FILES = {'kappa': 'Kappadat', 'alpha': 'Alphadat', 'chi': 'chidat'}
UNITS = {'kappa': '; kappa_unit=W/(m*K)', 'alpha': '', 'chi': r'; \chi_unit=A/K'}
SIZE_LABELS = ['bulk (L=inf)', 'L=1 mm', 'L=10 um', 'L=1 um', 'L=100 nm']


def tensor_basis(cell, rotations, axial):
    """Group average for J_i v_j and m_i v_j, or the symmetric v_i v_j."""
    r = np.unique(rotations, axis=0)
    sign = np.rint(np.linalg.det(r)).astype(int) if axial else np.ones(len(r), int)
    projector = np.einsum('n,nia,njb->ijab', sign, r, r)
    if not axial:
        projector = projector + projector.swapaxes(0, 1)
    frame = np.kron(cell.T, cell.T)
    basis = frame @ projector.reshape(9, 9)
    return basis / (np.linalg.norm(frame) * max(np.linalg.norm(projector), 1.))


def component_relations(name, basis):
    independent, relations = [], []
    allowed = np.linalg.norm(basis, axis=1) > 5e-12
    for i in np.flatnonzero(allowed):
        if np.linalg.matrix_rank(basis[independent + [i]], tol=5e-12) > len(independent):
            independent.append(i)
            continue
        coefficients = np.linalg.lstsq(basis[independent].T, basis[i], rcond=None)[0]
        rhs, terms = {}, []
        for index, value in zip(independent, coefficients):
            if abs(value) < 5e-12:
                continue
            value = round(value) if abs(value - round(value)) < 5e-12 else float(value)
            key = COMPONENTS[index]
            rhs[key] = value
            sign = '-' if value < 0 else ('+' if terms else '')
            factor = '' if abs(value) == 1 else f'{abs(value):.12g}'
            terms.append(rf'{sign}{factor}\{name}_{{{key}}}')
        lhs = COMPONENTS[i]
        latex = rf"$\{name}_{{{lhs}}} = {''.join(terms)}$"
        relations.append(dict(lhs=lhs, rhs=rhs, latex=latex))
    return allowed, [COMPONENTS[i] for i in independent], relations


def compare_components(values, allowed, relations):
    data = dict(zip(COMPONENTS, values.T))
    residual = 0.
    for relation in relations:
        expected = sum(c * data[key] for key, c in relation['rhs'].items())
        residual = max(residual, float(abs(data[relation['lhs']] - expected).max()))
    scale = float(abs(values).max())
    present = np.any(values != 0, axis=0)
    return dict(max_abs_relation_residual=residual,
                relative_to_block_max=residual / scale if scale else 0.,
                zero_despite_allowed_in_native_frame=list(np.array(COMPONENTS)[allowed & ~present]),
                nonzero_despite_forbidden_in_native_frame=list(np.array(COMPONENTS)[~allowed & present]))


def write_tensor(path, name, values, allowed, relations):
    symbol = r'\chi' if name == 'chi' else name
    header = ' '.join(f'{symbol}_{ij}' for ij in COMPONENTS)
    comparison = {}
    with path.open('w') as f:
        f.write('# T_K ' + header + UNITS[name] + '\n')
        for size, label, block in zip(LENGTHS, SIZE_LABELS, values, strict=True):
            if size != 'bulk' and name != 'kappa':
                f.write('\n\n')
            f.write('# ' + label + '\n')
            printed = []
            for t, row in zip(TEMPERATURES, block.reshape(len(TEMPERATURES), 9)):
                fields = [f'{value:.12e}' if active else '0' for value, active in zip(row, allowed)]
                f.write((str(t) if name == 'kappa' else f'{t:6d}') + ' ' + ' '.join(fields) + '\n')
                printed.append(fields)
            comparison[size] = compare_components(np.array(printed, float), allowed, relations)
    return comparison


def write_transport(prefix, phonon, tensors, output):
    dataset = phonon.primitive_symmetry.dataset
    rotations = dataset.rotations
    group = spglib.get_pointgroup(rotations)[0]
    info, results = {}, {}
    polar, axial = [tensor_basis(phonon.primitive.cell, rotations, flag) for flag in (False, True)]
    for name, suffix in FILES.items():
        basis = polar if name == 'kappa' else axial
        allowed, independent, relations = component_relations(name, basis)
        symbol = rf'$\{name}$'
        info[symbol] = [rf'$\{name}_{{{ij}}}$' for ij, ok in zip(COMPONENTS, allowed) if ok] or ['']
        common = dict(space_group=int(dataset.number), point_group=dataset.pointgroup,
                      native_operation_point_group=group,
                      full_group_independently_confirmed=group == dataset.pointgroup,
                      independent_components=independent,
                      symmetry_forbidden_components=[ij for ij, ok in zip(COMPONENTS, allowed) if not ok],
                      relations=relations)
        comparison = None
        if name in tensors:
            comparison = write_tensor(output / f'{prefix}.{suffix}', name, tensors[name], allowed, relations)
        results[symbol] = dict(basis_evidence='archived tensor frame' if name in tensors else 'alpha frame as symmetry reference',
                               data_available=name in tensors, constraints={'common': common},
                               comparison_by_size=comparison)
    info['_component_relations'] = dict(
        schema_version=1,
        basis='native Cartesian coordinates of the archived transport run for each tensor and size',
        status_note='Relations are constraints on the symmetry-ideal tensor, not equalities enforced by rewriting the saved numeric data.',
        data_component_order=COMPONENTS, comparison_relative_threshold=1e-4, tensors=results)
    with (output / f'{prefix}.alphajson').open('w') as f:
        json.dump(info, f, indent=4, allow_nan=False)
        f.write('\n')
