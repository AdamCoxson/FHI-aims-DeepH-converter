"""Convert one plain FHI-aims SOC calculation into modern DeepH-dock HDF5 format.

Usage: python run_aims_soc_to_deeph.py AIMS_DIRECTORY OUTPUT_DIRECTORY
Requires NumPy, h5py, ASE and DeepH-dock (deepx_dock). Supports both binary
(`rs_soc_matrix.bin`, `realspace_soc_matrix_unfmttd.out`) and plain-text
(`rs_soc_matrix.out`, `realspace_soc_matrix.out`) SOC exports, auto-detects
legacy (260530) vs FHIaims_Nov26 diagonal sign conventions, and supports both
nonmagnetic and `spin collinear` (e.g. DFT+U) SOC calculations.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile


def _import_soc_module():
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    import aims_soc_to_deeph as soc_mod
    return soc_mod


def parse_soc_hamiltonian(aims_directory, output_directory, tolerance=1e-4, legacy_soc_sign="auto"):
    """Write spinor/scalar H, overlap and metadata without modifying raw inputs."""
    soc_mod = _import_soc_module()

    source = Path(aims_directory).resolve(strict=True)
    destination = Path(output_directory).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(destination)
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

    base_names = [
        "control.in",
        "geometry.in",
        "aims.out",
        "basis-indices.out",
        "rs_indices.out",
        "rs_overlap.out",
    ]
    for name in base_names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)

    _, spinful, spin_orbit, aims_data_type = soc_mod._read_ctrl_in(source)
    if not spin_orbit or aims_data_type != "plain":
        raise ValueError("This runner requires a plain-output SOC calculation (include_spin_orbit + output_rs_matrices plain)")

    names = list(base_names)
    if spinful:
        if (source / "rs_hamiltonian.out").is_file():
            raise ValueError(
                f"Ambiguous Hamiltonian files in {source}: unpolarized rs_hamiltonian.out coexists with spin collinear"
            )
        if not (source / "rs_hamiltonian_up.out").is_file():
            raise FileNotFoundError(source / "rs_hamiltonian_up.out")
        dn_path = soc_mod._resolve_spin_dn_path(
            source, soc_mod.FILES_IN_SPIN_DN_CANDIDATES
        )
        names.extend(["rs_hamiltonian_up.out", dn_path.name])
    else:
        if (source / "rs_hamiltonian_up.out").is_file() or any(
            (source / c).is_file() for c in soc_mod.FILES_IN_SPIN_DN_CANDIDATES
        ):
            raise ValueError(
                f"Ambiguous Hamiltonian files in {source}: spin-collinear files coexist with non-collinear control.in"
            )
        if not (source / "rs_hamiltonian.out").is_file():
            raise FileNotFoundError(source / "rs_hamiltonian.out")
        names.append("rs_hamiltonian.out")

    soc_file, _ = soc_mod._find_soc_matrix_file(source)
    names.append(soc_file.name)

    with tempfile.TemporaryDirectory(prefix="aims_soc_conversion_") as scratch:
        stage = Path(scratch)
        for name in names:
            (stage / name).symlink_to(source / name)
        reader = soc_mod.FHIAimsReader(
            stage,
            destination,
            export_H=True,
            export_H0=True,
            tolerance=tolerance,
            legacy_soc_sign=legacy_soc_sign,
        )
        result = reader.analysis_data()
        if result != 0:
            raise RuntimeError(f"FHI-aims parser returned status {result}")
        destination.mkdir(parents=True, exist_ok=True)
        reader.dump_data()
        return len(reader.atom_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aims_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help="Hermiticity consistency tolerance in eV before exact 0.5*(H(R)+H(-R)^dagger) symmetrization (default: 1e-4)",
    )
    parser.add_argument(
        "--legacy-soc-sign",
        choices=("auto", "true", "false"),
        default="auto",
        help="Handle legacy (260530) same-sign R!=0 diagonal SOC bug: auto (default), true, or false",
    )
    args = parser.parse_args()
    blocks = parse_soc_hamiltonian(
        args.aims_directory,
        args.output_directory,
        args.tolerance,
        legacy_soc_sign=args.legacy_soc_sign,
    )
    print(f"Converted {blocks} atom-pair blocks to {args.output_directory.resolve()}")


if __name__ == "__main__":
    main()
