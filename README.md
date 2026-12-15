# ChiralPY

ChiralPY calculates phonon angular momentum, pseudo-angular momentum, helicity, cycloidicity and magnetic moments along high-symmetry paths. It also evaluates thermal conductivity (κ), the phonon angular momentum response (α) and the magnetic response (χ) on a uniform mesh.

## Run the ZnSe example

The example uses Python 3.12.2. From the repository root, install the tested dependencies in your Python environment and run the calculation.

```bash
python3 -m pip install phonopy==2.38.2 numpy==2.3.5 spglib==2.7.0 matplotlib==3.10.8
./run
```

You can also run `python3 ChiralPY/code/ChiralPY.py`. The calculation writes to [ChiralPY/output](ChiralPY/output). The [user guide](ChiralPY/README.pdf) describes the band plots, column order and units.

## Inputs

[ChiralPY/input](ChiralPY/input) contains the eight files for ZnSe (mp-380, calculation record mp-380-2). The example runs directly from these files.

| Files | Use |
| --- | --- |
| `POSCAR-unitcell`, `phonopy.yaml`, `FORCE_CONSTANTS` | Primitive structure and harmonic force constants for the band path |
| `BORN` | Dielectric and Born tensors for the nonanalytical correction on the path, magnetic moments and χ |
| `mp-380.mesh.evec`, `mp-380.phvel_all` | Polarizations, masses, frequencies and velocities on the 18 × 18 × 11 mesh |
| `mp-380.result`, `mp-380.self_isotope` | Three-phonon and isotope linewidths for the lifetime calculation |

The four mesh files retain the original ALAMODE data with the filename prefix shortened to `mp-380`. The [original inputs](ChiralPY/input/alamode) include `FC2.xml` for the 4 × 4 × 2 harmonic supercell and `FC3_lasso.xml`, `BORNINFO`, `vel.in` and `rta.in` for the ALAMODE calculation. The Python run requires no ALAMODE installation.

For a run without magnetic data, omit `BORN` and `BORNINFO` from the top level of `ChiralPY/input`. The archived files in `input/alamode` are separate. The supplied transport mesh retains its original nonanalytical correction.

## Transport results

Each table covers 1–50 K in 1 K steps for bulk, 1 mm, 10 μm, 1 μm and 100 nm. The first tensor index denotes the response and the second denotes the temperature gradient.

- `mp-380.Kappadat` gives κ in W m⁻¹ K⁻¹.
- `mp-380.Alphadat` gives α in J s m⁻² K⁻¹.
- `mp-380.chidat` gives χ in A K⁻¹ using the full Born tensors when available.
- `mp-380.alphajson` lists the symmetry-allowed components and their relations in the input Cartesian axes.

Based on the ChiralPY Code Ocean capsule 9518530 by Yue Yang, Yu Mao, Zhanghuan Li and Yuanfeng Xu. See the [MIT license](LICENSE).
