"""ChiralPY: phonon angular momentum, pseudo-angular momentum and transport.

Python 3.12.2, Phonopy 2.38.2
Input: POSCAR-unitcell, phonopy.yaml, FORCE_CONSTANTS, BORN (optional),
       ALAMODE mesh eigenvectors, velocities and scattering rates.
"""

# Original ChiralPY developers: Yue Yang, Yu Mao, Zhanghuan Li, and Yuanfeng Xu
# Reference: Yue Yang et al., Catalogue of Chiral Phonon Materials.

import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import phonopy
from phonopy.interface.phonopy_yaml import PhonopyYaml
from phonopy.interface.vasp import read_vasp

from band import calculate_band
from transport import calculate_transport
from symmetry import write_transport


def load_phonon():
    cell = read_vasp('POSCAR-unitcell')
    settings = PhonopyYaml()
    settings.read('phonopy.yaml')
    if (cell.symbols != settings.unitcell.symbols or not np.allclose(cell.cell, settings.unitcell.cell)
            or not np.allclose(cell.scaled_positions, settings.unitcell.scaled_positions)):
        raise ValueError('POSCAR-unitcell and phonopy.yaml must describe the same primitive cell')
    phonon = phonopy.load(unitcell=cell, supercell_matrix=settings.supercell_matrix,
                          primitive_matrix=np.eye(3), is_nac=Path('BORN').is_file(),
                          symmetrize_fc=False)
    if phonon.nac_params is None and Path('BORNINFO').is_file():
        data = np.loadtxt('BORNINFO').reshape(len(cell) + 1, 3, 3)
        phonon.nac_params = {'dielectric': data[0], 'born': data[1:], 'factor': 14.39965172592227}
    if phonon.force_constants is None:
        raise ValueError('Missing phonon force constants')
    return phonon


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    os.chdir(root / 'input')
    output = Path('/root/capsule/results') if root == Path('/root/capsule/code/ChiralPY') else root / 'output'
    output.mkdir(exist_ok=True)
    mesh_file, = Path('.').glob('*.phvel_all')
    prefix = mesh_file.stem
    phonon = load_phonon()
    dataset = phonon.primitive_symmetry.dataset
    print(f'Space group: {dataset.international} ({dataset.number})')
    tensors = calculate_transport(prefix, phonon)
    calculate_band(phonon, output)
    write_transport(prefix, phonon, tensors, output)
    if phonon.nac_params is None:
        for filename in ('MagBand.dat', 'MAGBAND.png', prefix + '.chidat'):
            (output / filename).unlink(missing_ok=True)
    print(f'Calculation completed. Output files in {output}')
