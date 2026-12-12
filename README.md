# FHI-aims → DeepH converter

Convert real-space matrices from a periodic FHI-aims calculation with
spin–orbit coupling (SOC) into the atom-pair HDF5 format used by DeepH-dock.
The conversion produces a complex spinor Hamiltonian (`soc-hamiltonian.h5`),
a scalar-relativistic spinor-diagonal baseline (`hamiltonian.h5`), overlap
matrices (`overlap.h5`), and structure/basis metadata (`POSCAR`, `info.json`)
for downstream ML Hamiltonian workflows.

This is a standalone post-processing repository. To convert existing FHI-aims
output files, you only need this repo, Python, and the packages installed below.
Generating those input files requires a compatible FHI-aims build with real-space
SOC Hamiltonian export options, as described in
[Prepare the FHI-aims calculation](#2-prepare-the-fhi-aims-calculation).

This repository contains two tools:

| Tool | Purpose |
| --- | --- |
| [`fhi_to_deepH/run_aims_soc_to_deeph.py`](fhi_to_deepH/run_aims_soc_to_deeph.py) | Convert one calculation directory using the bundled parser. Start here for exported FHI-aims files. |
| [`build_spinor_hamiltonian.py`](build_spinor_hamiltonian.py) | Assemble a spinor matrix from four already unpacked NumPy arrays. |

The accompanying [`test_build_spinor_hamiltonian.py`](test_build_spinor_hamiltonian.py)
and `tests/` suites check spinor assembly, binary/plain I/O, legacy-vs-Nov26
sign auto-detection, `spin collinear` (`DFT+U`) + SOC assembly, post-SOC Fermi
parsing, and Bloch Hamiltonian invariants.

## 1. Install

Clone the repository and create an environment using Python 3.12–3.14:

```bash
git clone https://github.com/AdamCoxson/FHI-aims-DeepH-converter.git
cd FHI-aims-DeepH-converter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy h5py ase "deepx-dock==0.9.11"
```

DeepH-dock is installed as `deepx-dock` and imported as `deepx_dock`. Its
[installation guide](https://docs.deeph-pack.com/deeph-dock/en/latest/installation_and_setup.html)
covers other installation methods. The command above installs version `0.9.11`,
which was checked with this converter.

Check that the runner and its imports work:

```bash
python fhi_to_deepH/run_aims_soc_to_deeph.py --help
python -c "import sys; sys.path.insert(0, 'fhi_to_deepH'); from aims_soc_to_deeph import FHIAimsReader; print('Imports OK')"
```

## 2. Prepare the FHI-aims calculation

You need an FHI-aims build (`FHIaims_Nov26` or compatible legacy export build)
that exports the raw real-space SOC components alongside the scalar-relativistic
Hamiltonian and overlap (`PM_index` periodic sparse packing).

Include these settings in `control.in`, in addition to your normal calculation
settings and species definitions (binary SOC output is recommended for exact
IEEE-754 precision and compact files; `plain` is also supported):

```text
include_spin_orbit
output_rs_matrices plain
output rs_soc_matrix binary
```

After running the calculation, your directory will contain:

```text
my_calculation/
├── control.in
├── geometry.in
├── aims.out
├── basis-indices.out
├── rs_indices.out
├── rs_hamiltonian.out        # or rs_hamiltonian_up.out + rs_hamiltonian_dn.out (spin collinear / DFT+U)
├── rs_overlap.out
└── rs_soc_matrix.bin         # or rs_soc_matrix.out when `output rs_soc_matrix plain` is set
```

Supported SOC matrix formats and filenames:
- **Binary (recommended):** `rs_soc_matrix.bin` (`FHIaims_Nov26`) or `realspace_soc_matrix_unfmttd.out` (legacy `260530`), with automatic detection of 4-byte vs 8-byte Fortran record markers and `Int32` vs `Int64` header integers.
- **Plain text:** `rs_soc_matrix.out` (with optional `<n_ham_size> 3` header) or `realspace_soc_matrix.out`.
- When `control.in` explicitly specifies `output rs_soc_matrix plain` or `output rs_soc_matrix binary`, the converter strictly honors that format so stale files of another format cannot shadow the current run.

Supported spin & periodicity scope:
- **Nonmagnetic periodic SOC** (`rs_hamiltonian.out` + SOC) and **collinear / `DFT+U` periodic SOC** (`spin collinear` with `rs_hamiltonian_up.out` + `rs_hamiltonian_dn.out`/`rs_hamiltonian_down.out` + SOC, assembled as `H_uu = H_up - i*V_z`, `H_dd = H_dn + i*V_z`, `H_ud = -i*V_x - V_y`, `H_du = -i*V_x + V_y`).
- Periodic systems with `packed_matrix_format index` (`PM_index`, FHI-aims default for `n_periodic > 0`). Non-periodic molecules (`n_periodic == 0` / `PM_none`) and HDF5 SOC matrices are not supported.

### Legacy vs `FHIaims_Nov26` SOC sign auto-detection (`--legacy-soc-sign`)

Legacy `260530` FHI-aims builds wrote explicitly stored same-orbital off-site
(`R != 0, ib == jb`) SOC entries with the same sign at `+R` and `-R`, whereas
`FHIaims_Nov26` exports exact antisymmetric `V(-R) = -V(+R)^T` components.

By default (`--legacy-soc-sign auto`), the converter inspects canonical
`(+R, ib, ib)` vs `(-R, ib, ib)` SOC pairs above `1e-10` Ha:
- All opposite-sign (or zero) → `FHIaims_Nov26` (`apply_legacy_soc_sign = False`).
- All same-sign → legacy `260530` (`apply_legacy_soc_sign = True`, flipping one half-space once).
- Mixed same-sign and opposite-sign pairs → raises `ValueError` rather than guessing.

You can also force `--legacy-soc-sign false` or `--legacy-soc-sign true` explicitly.

## 3. Convert one calculation

From the repository root, run:

```bash
python fhi_to_deepH/run_aims_soc_to_deeph.py \
    /path/to/my_calculation \
    /path/to/converted_calculation
```

 Any `***` Fortran column-width overflows in `basis-indices.out` (`>= 1000`
atoms, gated on `atomic 1s` starts) are repaired purely in memory without
opening `basis-indices.out` for writing, so read-only calculation directories
are safe.

The consistency tolerance defaults to `1e-4` eV:

```bash
python fhi_to_deepH/run_aims_soc_to_deeph.py \
    /path/to/my_calculation \
    /path/to/converted_calculation \
    --tolerance 1e-4 \
    --legacy-soc-sign auto
```

Symmetry-partner entries are tracked via an explicit boolean population mask;
any discrepancy `>= tolerance` raises `ValueError` (never `assert`, so
`python -O` cannot strip validation). After validation, blocks are symmetrized
via `0.5 * (H(R) + H(-R)^dagger)` so output Hermiticity holds to machine
precision.

## 4. Understand the outputs

| File | Contents |
| --- | --- |
| `soc-hamiltonian.h5` | Full complex SOC spinor Hamiltonian, in eV. **Use this as the SOC training target.** |
| `hamiltonian.h5` | Scalar-relativistic baseline (`diag(H_sr, H_sr)` or `diag(H_up, H_dn)`), with zero spin-off-diagonal blocks, in eV. |
| `overlap.h5` | Real, dimensionless spatial overlap, without spin doubling. |
| `info.json` | Atom and spatial-orbital counts, orbital angular momenta by element, spin flags, occupation and post-SOC Fermi energy (`fermi_energy_eV`). |
| `POSCAR` | Structure in Cartesian coordinates, in Å, with atoms grouped alphabetically by chemical symbol. |

**Check the Hamiltonian filename in your downstream workflow.** A consumer
that reads `hamiltonian.h5` by default will load the scalar baseline (`xi_inv = 0.0 eV`).
Configure it to use `soc-hamiltonian.h5`, or use the pipeline's `convert_modern_to_legacy`
helper which stages `soc-hamiltonian.h5` when `spin_orbit=True`.

Energies are converted using `1 Hartree = 27.2113845 eV`. Both scalar-relativistic
(`| Chemical potential (Fermi level):`) and post-SOC
(`| Chemical potential (Fermi level) in eV :`) lines in `aims.out` are recognized,
recording the final (post-SOC) Fermi level in `info.json`.

Within each atom-pair Hamiltonian block, all spin-up orbitals precede all
spin-down orbitals (`(2*n, 2*m)` complex128 vs `(n, m)` float64 overlap).

### Read an HDF5 block

```python
import h5py

with h5py.File("converted_calculation/soc-hamiltonian.h5", "r") as f:
    k = 0
    pair = f["atom_pairs"][k]
    start, end = f["chunk_boundaries"][k:k + 2]
    shape = tuple(f["chunk_shapes"][k])
    block = f["entries"][start:end].reshape(shape)

print("[R1, R2, R3, i, j]:", pair)
print("Block shape:", block.shape)
```

## Array-only spinor assembly

If you already have unpacked scalar and SOC matrices, use the independent
NumPy helper from the repository root:

```python
import numpy as np
from build_spinor_hamiltonian import build_spinor_hamiltonian

h_scalar = np.array([[1.0, 0.2], [0.2, 2.0]])
p_x = np.zeros((2, 2))
p_y = np.zeros((2, 2))
p_z = np.array([[0.0, 0.01], [-0.01, 0.0]])

h_spinor = build_spinor_hamiltonian(h_scalar, p_x, p_y, p_z)
print(h_spinor.shape)  # (4, 4), complex128
```

The helper constructs:

```text
            [ h_scalar - i*p_z    -i*p_x - p_y     ]
H_spinor =  [                                      ]
            [ -i*p_x + p_y        h_scalar + i*p_z ]
```

## Run the tests

From the repository root, with your Python environment activated, run:

```bash
python -m unittest -v test_build_spinor_hamiltonian
python -m unittest discover -s tests -v
```

## External Test Data & Datasets

Raw FHI-aims real-space matrix exports and converted DeepH `.h5` datasets are not committed to Git. See [DATA_LOCATIONS.md](DATA_LOCATIONS.md) for local/workstation dataset paths and future online archive links.

## License

[MIT](LICENSE).
