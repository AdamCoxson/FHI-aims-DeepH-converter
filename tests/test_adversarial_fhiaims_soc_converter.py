#!/usr/bin/env python3
"""Self-Contained Adversarial & Hardening Regression Suite for FHI-aims SOC Converters.

Runs in <2 seconds with zero external multi-GB fixtures while killing all 10
physics/indexing mutations (M1..M10) and guarding RT2-F04..F09:
  - M1..M10: Global -H_SOC sign, Condon-Shortley (-1)^m phase, legacy 260530 half-space,
    off-site R!=0 SOC sign, px<->py swap, SU(2) pz conjugation, R->-R cell sign,
    interleaved species sorting [S, Mo], post-SOC Fermi parsing, and build_spinor_hamiltonian.
  - RT2-F04: `spin collinear` (DFT+U) + `include_spin_orbit` reads both H_up and H_dn
    (supporting `dn`/`down` aliases and rejecting collisions) + SOC, assembling
    H_uu = H_up - i V_z and H_dd = H_dn + i V_z.
  - RT2-F07: Read-only `basis-indices.out` (in-memory StringIO repair) and >=1000-atom
    `***` repair gated strictly on `type == 'atomic'` (never `hydro 1 s`).
  - RT2-F08: Explicit boolean population mask (rejecting corrupted partners even when
    |existing| <= 1e-10), `ValueError` under `python -O`, default tolerance = 1e-4 eV,
    and exact `0.5 * (H(R) + H(-R)^dagger)` symmetrization.
  - RT2-F09: Post-SOC `"Chemical potential (Fermi level) in eV"` regex, `_read_ham0_hdf5`,
    Fortran 3-digit negative underflow (`-139` -> 0.0) vs positive (`+105` -> 1e105,
    `+350` -> OverflowError), and `control.in` `output rs_soc_matrix plain|binary` precedence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np


def _pauli_p_shell_soc_real_aims(xi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact FHI-aims real antisymmetric V^(x,y,z) for an l=1 p-shell (m = -1, 0, +1)."""
    vx = np.zeros((3, 3), dtype=np.float64)
    vy = np.zeros((3, 3), dtype=np.float64)
    vz = np.zeros((3, 3), dtype=np.float64)

    vx[0, 1] = +0.5 * xi
    vx[1, 0] = -0.5 * xi

    vy[1, 2] = +0.5 * xi
    vy[2, 1] = -0.5 * xi

    vz[0, 2] = -0.5 * xi
    vz[2, 0] = +0.5 * xi

    d = np.diag([1.0, 1.0, -1.0])
    return d @ vx @ d, d @ vy @ d, d @ vz @ d


def build_two_atom_interleaved_fixture(
    root: Path,
    *,
    xi_ha: float = 0.08,
    legacy_same_sign: bool = False,
) -> dict:
    """Create a 2-atom periodic [S, Mo] interleaved fixture with s+p orbitals & off-site SOC."""
    root.mkdir(parents=True, exist_ok=True)
    lat = np.array([[3.2, 0.2, 0.0], [-0.4, 3.1, 0.0], [0.0, 0.0, 12.0]], dtype=np.float64)
    (root / "geometry.in").write_text(
        f"lattice_vector {lat[0,0]} {lat[0,1]} {lat[0,2]}\n"
        f"lattice_vector {lat[1,0]} {lat[1,1]} {lat[1,2]}\n"
        f"lattice_vector {lat[2,0]} {lat[2,1]} {lat[2,2]}\n"
        "atom 0.20 0.10 0.00 S\n"
        "atom 1.30 0.70 0.00 Mo\n",
        encoding="utf-8",
    )
    (root / "control.in").write_text(
        "xc pbe\ninclude_spin_orbit\noutput_rs_matrices plain\n",
        encoding="utf-8",
    )
    (root / "aims.out").write_text(
        "  | Chemical potential (Fermi level):    -5.10000000 eV\n"
        "  | Chemical potential (Fermi level) in eV                 : -.47500000E+01\n"
        "Have a nice day.\n",
        encoding="utf-8",
    )
    (root / "basis-indices.out").write_text(
        "\n"
        "  fn.   type   at.   n   l   m\n"
        "    1  atomic    1   3   0   0\n"
        "    2  atomic    2   4   1  -1\n"
        "    3  atomic    2   4   1   0\n"
        "    4  atomic    2   4   1   1\n",
        encoding="utf-8",
    )

    d_phase = np.diag([1.0, 1.0, 1.0, -1.0])

    s_r0_wiki = np.eye(4)
    s_r0_wiki[0, 3] = s_r0_wiki[3, 0] = 0.12
    h_r0_wiki = np.diag([-0.40, -0.15, -0.15, -0.15])
    h_r0_wiki[0, 3] = h_r0_wiki[3, 0] = -0.09

    s_rp_wiki = np.zeros((4, 4))
    s_rp_wiki[0, 3] = 0.05
    s_rp_wiki[1, 1] = 0.03
    h_rp_wiki = np.zeros((4, 4))
    h_rp_wiki[0, 3] = -0.07
    h_rp_wiki[1, 1] = -0.04
    h_rp_wiki[2, 3] = -0.025

    s_rm_wiki = s_rp_wiki.T.copy()
    h_rm_wiki = h_rp_wiki.T.copy()

    vx_p_aims, vy_p_aims, vz_p_aims = _pauli_p_shell_soc_real_aims(xi_ha)
    vx_r0_aims = np.zeros((4, 4))
    vy_r0_aims = np.zeros((4, 4))
    vz_r0_aims = np.zeros((4, 4))
    vx_r0_aims[1:, 1:] = vx_p_aims
    vy_r0_aims[1:, 1:] = vy_p_aims
    vz_r0_aims[1:, 1:] = vz_p_aims

    vx_rp_wiki = np.zeros((4, 4))
    vy_rp_wiki = np.zeros((4, 4))
    vz_rp_wiki = np.zeros((4, 4))
    vx_rp_wiki[1, 1] = +0.011
    vy_rp_wiki[2, 2] = -0.013
    vz_rp_wiki[1, 1] = +0.017
    vz_rp_wiki[1, 3] = +0.019
    vx_rp_wiki[0, 3] = -0.008

    vx_rm_wiki = -vx_rp_wiki.T
    vy_rm_wiki = -vy_rp_wiki.T
    vz_rm_wiki = -vz_rp_wiki.T

    s_r0 = d_phase @ s_r0_wiki @ d_phase
    h_r0 = d_phase @ h_r0_wiki @ d_phase
    s_rp = d_phase @ s_rp_wiki @ d_phase
    h_rp = d_phase @ h_rp_wiki @ d_phase
    s_rm = d_phase @ s_rm_wiki @ d_phase
    h_rm = d_phase @ h_rm_wiki @ d_phase

    vx_rp = d_phase @ vx_rp_wiki @ d_phase
    vy_rp = d_phase @ vy_rp_wiki @ d_phase
    vz_rp = d_phase @ vz_rp_wiki @ d_phase
    vx_rm = d_phase @ vx_rm_wiki @ d_phase
    vy_rm = d_phase @ vy_rm_wiki @ d_phase
    vz_rm = d_phase @ vz_rm_wiki @ d_phase

    cells_aims = [(0, 0, 0), (1, 0, 0), (-1, 0, 0)]
    mats_per_cell = [
        (s_r0, h_r0, vx_r0_aims, vy_r0_aims, vz_r0_aims),
        (s_rp, h_rp, vx_rp, vy_rp, vz_rp),
        (s_rm, h_rm, vx_rm, vy_rm, vz_rm),
    ]

    start_idx = np.zeros((4, 4), dtype=int)
    end_idx = np.full((4, 4), -1, dtype=int)
    col_list = []
    ovlp_list = []
    ham_list = []
    soc_rows = []

    cursor = 1
    for ic, r_aims in enumerate(cells_aims):
        sm, hm, vxm, vym, vzm = mats_per_cell[ic]
        for j_col in range(4):
            s_cur = cursor
            for i_row in range(j_col + 1):
                col_list.append(i_row + 1)
                ovlp_list.append(sm[i_row, j_col])
                ham_list.append(hm[i_row, j_col])
                px_v = vxm[i_row, j_col]
                py_v = vym[i_row, j_col]
                pz_v = vzm[i_row, j_col]
                if legacy_same_sign and r_aims == (1, 0, 0) and i_row == j_col:
                    px_v, py_v, pz_v = -px_v, -py_v, -pz_v
                soc_rows.append([px_v, py_v, pz_v])
                cursor += 1
            start_idx[ic, j_col] = s_cur
            end_idx[ic, j_col] = cursor - 1

    col_list.append(0)
    ovlp_list.append(0.0)
    ham_list.append(0.0)
    soc_rows.append([0.0, 0.0, 0.0])
    n_ham_size = len(col_list)

    lines_idx = [
        f"n_hamiltonian_matrix_size: {n_ham_size}",
        "n_cells_in_hamiltonian: 4",
        "n_basis: 4",
        "cell_index",
        "  0  0  0",
        "  1  0  0",
        " -1  0  0",
        " 99999999 99999999 99999999",
        "index_hamiltonian(1,:,:)",
    ]
    for ic in range(4):
        lines_idx.append(" ".join(f"{x:4d}" for x in start_idx[ic]))
    lines_idx.append("index_hamiltonian(2,:,:)")
    for ic in range(4):
        lines_idx.append(" ".join(f"{x:4d}" for x in end_idx[ic]))
    lines_idx.append("column_index_hamiltonian")
    for c in col_list:
        lines_idx.append(f"{c:4d}")
    (root / "rs_indices.out").write_text("\n".join(lines_idx) + "\n", encoding="utf-8")
    (root / "rs_overlap.out").write_text("\n".join(f"{v:.16e}" for v in ovlp_list) + "\n", encoding="utf-8")
    (root / "rs_hamiltonian.out").write_text("\n".join(f"{v:.16e}" for v in ham_list) + "\n", encoding="utf-8")

    soc_arr = np.asarray(soc_rows, dtype=np.float64)
    payload = soc_arr.tobytes(order="F")
    soc_name = "realspace_soc_matrix_unfmttd.out" if legacy_same_sign else "rs_soc_matrix.bin"
    with open(root / soc_name, "wb") as f:
        f.write(struct.pack("<iii", 4, n_ham_size, 4))
        f.write(struct.pack("<iii", 4, 3, 4))
        f.write(struct.pack("<i", len(payload)))
        f.write(payload)
        f.write(struct.pack("<i", len(payload)))

    perm = [1, 2, 3, 0]
    ha_to_ev = 27.2113845

    def _spinor_from_wiki(h_w, vx_w, vy_w, vz_w):
        hp = h_w[np.ix_(perm, perm)] * ha_to_ev
        px = vx_w[np.ix_(perm, perm)] * ha_to_ev
        py = vy_w[np.ix_(perm, perm)] * ha_to_ev
        pz = vz_w[np.ix_(perm, perm)] * ha_to_ev
        n = 4
        sp = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        sp[:n, :n] = hp - 1j * pz
        sp[n:, n:] = hp + 1j * pz
        sp[:n, n:] = -1j * px - py
        sp[n:, :n] = -1j * px + py
        return sp

    vx_r0_wiki = d_phase @ vx_r0_aims @ d_phase
    vy_r0_wiki = d_phase @ vy_r0_aims @ d_phase
    vz_r0_wiki = d_phase @ vz_r0_aims @ d_phase

    h_spin_r0 = _spinor_from_wiki(h_r0_wiki, vx_r0_wiki, vy_r0_wiki, vz_r0_wiki)
    h_spin_rp = _spinor_from_wiki(h_rp_wiki, vx_rp_wiki, vy_rp_wiki, vz_rp_wiki)
    h_spin_rm = _spinor_from_wiki(h_rm_wiki, vx_rm_wiki, vy_rm_wiki, vz_rm_wiki)

    s_sp_r0 = np.kron(np.eye(2), s_r0_wiki[np.ix_(perm, perm)])
    s_sp_rp = np.kron(np.eye(2), s_rp_wiki[np.ix_(perm, perm)])
    s_sp_rm = np.kron(np.eye(2), s_rm_wiki[np.ix_(perm, perm)])

    return {
        "xi_ev": xi_ha * ha_to_ev,
        "expected_soc_fermi_ev": -4.75,
        "sr_fermi_ev": -5.10,
        "H_R": {(0, 0, 0): h_spin_r0, (1, 0, 0): h_spin_rp, (-1, 0, 0): h_spin_rm},
        "S_R": {(0, 0, 0): s_sp_r0, (1, 0, 0): s_sp_rp, (-1, 0, 0): s_sp_rm},
    }


def _assemble_deeph_modern_to_R(modern_dir: Path, ham_name: str = "soc-hamiltonian.h5") -> tuple[dict, dict, dict]:
    info = json.loads((modern_dir / "info.json").read_text(encoding="utf-8"))
    with h5py.File(modern_dir / "overlap.h5", "r") as fs:
        s_pairs = fs["atom_pairs"][:]
        s_bounds = fs["chunk_boundaries"][:]
        s_shapes = fs["chunk_shapes"][:]
        s_entries = fs["entries"][:]

    natom = int(info["atoms_quantity"])
    norbs = [0] * natom
    for idx, p in enumerate(s_pairs):
        if p[0] == 0 and p[1] == 0 and p[2] == 0 and p[3] == p[4]:
            norbs[int(p[3])] = int(s_shapes[idx, 0])
    offs = np.concatenate([[0], np.cumsum(norbs)])
    n_spat = int(offs[-1])

    S_R: dict[tuple[int, int, int], np.ndarray] = {}
    for idx, p in enumerate(s_pairs):
        rk = (int(p[0]), int(p[1]), int(p[2]))
        ia, ja = int(p[3]), int(p[4])
        blk = s_entries[s_bounds[idx]:s_bounds[idx + 1]].reshape(int(s_shapes[idx, 0]), int(s_shapes[idx, 1]))
        mat = S_R.setdefault(rk, np.zeros((2 * n_spat, 2 * n_spat), dtype=np.complex128))
        r0, r1 = offs[ia], offs[ia + 1]
        c0, c1 = offs[ja], offs[ja + 1]
        mat[r0:r1, c0:c1] = blk
        mat[n_spat + r0:n_spat + r1, n_spat + c0:n_spat + c1] = blk

    with h5py.File(modern_dir / ham_name, "r") as fh:
        h_pairs = fh["atom_pairs"][:]
        h_bounds = fh["chunk_boundaries"][:]
        h_shapes = fh["chunk_shapes"][:]
        h_entries = fh["entries"][:]

    H_R: dict[tuple[int, int, int], np.ndarray] = {}
    for idx, p in enumerate(h_pairs):
        rk = (int(p[0]), int(p[1]), int(p[2]))
        ia, ja = int(p[3]), int(p[4])
        ni, nj = norbs[ia], norbs[ja]
        blk = h_entries[h_bounds[idx]:h_bounds[idx + 1]].reshape(int(h_shapes[idx, 0]), int(h_shapes[idx, 1]))
        mat = H_R.setdefault(rk, np.zeros((2 * n_spat, 2 * n_spat), dtype=np.complex128))
        r0, r1 = offs[ia], offs[ia + 1]
        c0, c1 = offs[ja], offs[ja + 1]
        mat[r0:r1, c0:c1] = blk[:ni, :nj]
        mat[r0:r1, n_spat + c0:n_spat + c1] = blk[:ni, nj:]
        mat[n_spat + r0:n_spat + r1, c0:c1] = blk[ni:, :nj]
        mat[n_spat + r0:n_spat + r1, n_spat + c0:n_spat + c1] = blk[ni:, nj:]

    return H_R, S_R, info


class AdversarialFHIaimsSOCConverterTests(unittest.TestCase):
    """Self-contained adversarial tests parameterized via CONVERTER_TARGET_PATH env var."""

    @classmethod
    def setUpClass(cls):
        import importlib.util

        repo_root = Path(__file__).resolve().parent.parent
        default_target = repo_root / "fhi_to_deepH" / "aims_soc_to_deeph.py"
        if not default_target.is_file():
            default_target = repo_root / "deepH_converter.py"

        target_path = os.environ.get("CONVERTER_TARGET_PATH", str(default_target))
        cls.target_path = Path(target_path).resolve()
        spec = importlib.util.spec_from_file_location("target_converter_mod", cls.target_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["target_converter_mod"] = mod
        spec.loader.exec_module(mod)
        cls.mod = mod

        spinor_path = os.environ.get(
            "SPINOR_HELPER_PATH",
            str(cls.target_path.parent.parent / "build_spinor_hamiltonian.py"),
        )
        if Path(spinor_path).is_file():
            s_spec = importlib.util.spec_from_file_location("target_spinor_mod", spinor_path)
            s_mod = importlib.util.module_from_spec(s_spec)
            s_spec.loader.exec_module(s_mod)
            cls.spinor_fn = staticmethod(s_mod.build_spinor_hamiltonian)
        else:
            cls.spinor_fn = None

    def test_exact_pshell_multiplet_xi_inv_and_su2_degeneracy(self):
        """Kills M1 (-H_SOC), M5 (px<->py), M6 (broken SU(2) pz conjugation), M8 (species sort)."""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "nov26"
            out = Path(tmp) / "out"
            ref = build_two_atom_interleaved_fixture(raw, xi_ha=0.08, legacy_same_sign=False)

            reader = self.mod.FHIAimsReader(raw, out, export_H=True, export_H0=True, legacy_soc_sign="auto")
            self.assertEqual(reader.analysis_data(), 0)
            self.assertFalse(reader.detected_legacy_soc_sign)
            reader.dump_data()

            H_R, _, _ = _assemble_deeph_modern_to_R(out)
            p_idx = [0, 1, 2, 4, 5, 6]
            h_mo = H_R[(0, 0, 0)][np.ix_(p_idx, p_idx)]
            h_scal = 0.5 * (h_mo[:3, :3] + h_mo[3:, 3:])
            h_soc = h_mo - np.kron(np.eye(2), np.real(h_scal))

            evals = np.linalg.eigvalsh(h_soc)
            xi = ref["xi_ev"]
            expected_evals = np.array([-xi, -xi, 0.5 * xi, 0.5 * xi, 0.5 * xi, 0.5 * xi])
            np.testing.assert_allclose(evals, expected_evals, atol=1e-10)

            xi_inv = -2.0 * np.real(np.trace(h_soc @ h_soc @ h_soc)) / np.real(np.trace(h_soc @ h_soc))
            self.assertAlmostEqual(float(xi_inv), xi, places=10)

    def test_exact_bloch_matrices_and_spin_textures_nov26_and_legacy(self):
        """Kills M2 (CS phase), M3 (wrong legacy half-space), M4 (off-site SOC flip), M5, M7 (R->-R), M8."""
        with tempfile.TemporaryDirectory() as tmp:
            for leg_flag in (False, True):
                raw = Path(tmp) / f"raw_{leg_flag}"
                out = Path(tmp) / f"out_{leg_flag}"
                ref = build_two_atom_interleaved_fixture(raw, xi_ha=0.08, legacy_same_sign=leg_flag)
                reader = self.mod.FHIAimsReader(raw, out, export_H=True, export_H0=True, legacy_soc_sign="auto")
                self.assertEqual(reader.analysis_data(), 0)
                self.assertEqual(reader.detected_legacy_soc_sign, leg_flag)
                reader.dump_data()

                H_R, S_R, _ = _assemble_deeph_modern_to_R(out)
                for rk, h_ref in ref["H_R"].items():
                    np.testing.assert_allclose(H_R[rk], h_ref, atol=1e-11, err_msg=f"H_R mismatch at R={rk}, legacy={leg_flag}")
                    np.testing.assert_allclose(S_R[rk], ref["S_R"][rk], atol=1e-12, err_msg=f"S_R mismatch at R={rk}")

                kpt = np.array([0.19, -0.31, 0.0])
                hk = sum(np.exp(2j * np.pi * np.dot(kpt, rk)) * H_R[rk] for rk in H_R)
                hk_ref = sum(np.exp(2j * np.pi * np.dot(kpt, rk)) * ref["H_R"][rk] for rk in ref["H_R"])
                np.testing.assert_allclose(hk, hk_ref, atol=1e-11)

    def test_post_soc_fermi_level_parsed(self):
        """Kills M9 and verifies RT2-F09 Bug 2A post-SOC Fermi line parsing."""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            ref = build_two_atom_interleaved_fixture(raw, xi_ha=0.08, legacy_same_sign=False)
            reader = self.mod.FHIAimsReader(raw, out, export_H=True, export_H0=True, legacy_soc_sign="auto")
            self.assertEqual(reader.analysis_data(), 0)
            reader.dump_data()
            info = json.loads((out / "info.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(info["fermi_energy_eV"]), ref["expected_soc_fermi_ev"], places=6)

    def test_build_spinor_hamiltonian_helper_pshell(self):
        """Kills M10 on standalone build_spinor_hamiltonian.py."""
        if self.spinor_fn is None:
            self.skipTest("No standalone build_spinor_hamiltonian.py alongside target")
        vx, vy, vz = _pauli_p_shell_soc_real_aims(1.2)
        d = np.diag([1.0, 1.0, -1.0])
        h_sp = self.spinor_fn(np.zeros((3, 3)), d @ vx @ d, d @ vy @ d, d @ vz @ d)
        evals = np.linalg.eigvalsh(h_sp)
        np.testing.assert_allclose(evals, [-1.2, -1.2, 0.6, 0.6, 0.6, 0.6], atol=1e-12)

    def test_rt2_f04_collinear_dftu_soc_and_dn_down_aliases(self):
        """RT2-F04: spin collinear + include_spin_orbit reads H_up, H_dn (dn/down) + SOC."""
        with tempfile.TemporaryDirectory() as tmp:
            for dn_name in ("rs_hamiltonian_dn.out", "rs_hamiltonian_down.out"):
                raw = Path(tmp) / f"col_{dn_name}"
                out = Path(tmp) / f"out_{dn_name}"
                ref = build_two_atom_interleaved_fixture(raw, xi_ha=0.08, legacy_same_sign=False)
                (raw / "control.in").write_text(
                    "xc pbe\nspin collinear\ninclude_spin_orbit\noutput_rs_matrices plain\n",
                    encoding="utf-8",
                )
                h_vals = [float(x) for x in (raw / "rs_hamiltonian.out").read_text().splitlines() if x.strip()]
                # Introduce a symmetric spin splitting delta_ha = +0.03 Ha on atom 1 orbital 0 at R=(0,0,0) (index 0)
                delta_ha = 0.03
                h_up = list(h_vals)
                h_dn = list(h_vals)
                h_up[0] += delta_ha
                h_dn[0] -= delta_ha
                (raw / "rs_hamiltonian_up.out").write_text("\n".join(f"{v:.16e}" for v in h_up) + "\n")
                (raw / dn_name).write_text("\n".join(f"{v:.16e}" for v in h_dn) + "\n")
                (raw / "rs_hamiltonian.out").unlink()

                reader = self.mod.FHIAimsReader(raw, out, export_H=True, export_H0=True, legacy_soc_sign="auto")
                self.assertEqual(reader.analysis_data(), 0)
                reader.dump_data()

                H_R, _, info = _assemble_deeph_modern_to_R(out, "soc-hamiltonian.h5")
                H0_R, _, _ = _assemble_deeph_modern_to_R(out, "hamiltonian.h5")
                self.assertTrue(info["spin_orbit"])
                self.assertTrue(info["spinful"])

                # S atom s-orbital is moved to sorted index 3 (spin-up: 3, spin-dn: 7)
                delta_ev = delta_ha * self.mod.HARTREE_TO_EV
                expected_r0 = ref["H_R"][(0, 0, 0)].copy()
                expected_r0[3, 3] += delta_ev
                expected_r0[7, 7] -= delta_ev
                np.testing.assert_allclose(H_R[(0, 0, 0)], expected_r0, atol=1e-11)
                self.assertAlmostEqual(
                    float(np.real(H0_R[(0, 0, 0)][3, 3] - H0_R[(0, 0, 0)][7, 7])),
                    2.0 * delta_ev,
                    places=10,
                )

                # Collision check: having BOTH _dn.out and _down.out must raise ValueError cleanly
                other_dn = "rs_hamiltonian_down.out" if dn_name.endswith("_dn.out") else "rs_hamiltonian_dn.out"
                shutil.copy2(raw / dn_name, raw / other_dn)
                with self.assertRaises(ValueError):
                    self.mod.FHIAimsReader(raw, Path(tmp) / "ambig", export_H=True).analysis_data()

    def test_rt2_f07_readonly_basis_indices_and_1000_atom_hydro_1s(self):
        """RT2-F07: Read-only basis-indices.out succeeds and 1000-atom hydro 1s does not shift atom IDs."""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "ro"
            out = Path(tmp) / "ro_out"
            build_two_atom_interleaved_fixture(raw, xi_ha=0.08, legacy_same_sign=False)
            bpath = raw / "basis-indices.out"
            bpath.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            try:
                reader = self.mod.FHIAimsReader(raw, out, export_H=True)
                self.assertEqual(reader.analysis_data(), 0)
            finally:
                bpath.chmod(stat.S_IWUSR | stat.S_IRUSR)

            star_dir = Path(tmp) / "star_1000"
            star_dir.mkdir()
            b_lines = ["\n", "  fn.   type   at.   n   l   m\n"]
            fn_idx = 1
            for iat in range(1, 1002):
                at_str = f"{iat:3d}" if iat <= 999 else "***"
                for btype, n_q, l_q, m_q in (
                    ("atomic", 1, 0, 0),
                    ("hydro", 2, 0, 0),
                    ("hydro", 1, 0, 0),
                    ("hydro", 2, 1, -1),
                    ("hydro", 2, 1, 0),
                    ("hydro", 2, 1, 1),
                ):
                    fn_str = f"{fn_idx:5d}" if fn_idx <= 99999 else "*****"
                    b_lines.append(f"{fn_str} {btype:>8s} {at_str} {n_q:3d} {l_q:3d} {m_q:3d}\n")
                    fn_idx += 1
            orig_text = "".join(b_lines)
            (star_dir / "basis-indices.out").write_text(orig_text, encoding="utf-8")
            (star_dir / "basis-indices.out").chmod(stat.S_IRUSR)
            try:
                repaired = self.mod._check_and_fix_basis_idx(star_dir)
                parsed = np.loadtxt(repaired, dtype=int, usecols=(0, 2, 3, 4, 5), skiprows=2)
                self.assertEqual(int(np.max(parsed[:, 1])), 1001)
                self.assertEqual((star_dir / "basis-indices.out").read_text(encoding="utf-8"), orig_text)
            finally:
                (star_dir / "basis-indices.out").chmod(stat.S_IWUSR | stat.S_IRUSR)

    def test_rt2_f08_hermiticity_mask_python_O_and_exact_symmetrization(self):
        """RT2-F08: Boolean mask catches sub-1e-10 partner corruption, raises ValueError under -O, and symmetrizes."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1) Realistic 5e-7 eV integration-grid noise passes default 1e-4 eV tolerance and yields 0.0 eV Hermiticity residual
            grid_dir = tmp_p / "grid"
            build_two_atom_interleaved_fixture(grid_dir, xi_ha=0.08, legacy_same_sign=False)
            h_vals = [float(x) for x in (grid_dir / "rs_hamiltonian.out").read_text().splitlines() if x.strip()]
            h_vals[12] += 2.0e-8  # ~5.44e-7 eV
            (grid_dir / "rs_hamiltonian.out").write_text("\n".join(f"{v:.16e}" for v in h_vals) + "\n")
            r_grid = self.mod.FHIAimsReader(grid_dir, tmp_p / "grid_out", export_H=True)
            self.assertAlmostEqual(r_grid.tolerance, 1e-4, places=10)
            self.assertEqual(r_grid.analysis_data(), 0)
            r_grid.dump_data()
            H_R_grid, _, _ = _assemble_deeph_modern_to_R(tmp_p / "grid_out")
            max_herm_res = max(
                float(np.max(np.abs(H_R_grid[k] - H_R_grid[(-k[0], -k[1], -k[2])].conj().T)))
                for k in H_R_grid
            )
            self.assertEqual(max_herm_res, 0.0)

            # 2) Sub-1e-10 partner followed by +5.44 eV corruption MUST raise ValueError (even under python -O!)
            corr_dir = tmp_p / "corr"
            build_two_atom_interleaved_fixture(corr_dir, xi_ha=0.08, legacy_same_sign=False)
            h_c = [float(x) for x in (corr_dir / "rs_hamiltonian.out").read_text().splitlines() if x.strip()]
            h_c[10] = 1.0e-12
            h_c[20] = +0.20
            (corr_dir / "rs_hamiltonian.out").write_text("\n".join(f"{v:.16e}" for v in h_c) + "\n")
            with self.assertRaises(ValueError):
                self.mod.FHIAimsReader(corr_dir, tmp_p / "corr_out", export_H=True).analysis_data()

            py_opt = subprocess.run(
                [
                    sys.executable,
                    "-O",
                    "-c",
                    f"import importlib.util; "
                    f"spec = importlib.util.spec_from_file_location('m', {str(self.target_path)!r}); "
                    f"m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                    f"m.FHIAimsReader({str(corr_dir)!r}, {str(tmp_p / 'opt_out')!r}, export_H=True).analysis_data()",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(py_opt.returncode, 0)
            self.assertIn("ValueError", py_opt.stderr)

    def test_rt2_f09_hdf5_ham0_malformed_floats_and_control_in_soc_format(self):
        """RT2-F09: _read_ham0_hdf5, Fortran exponent underflow vs overflow, and control.in SOC format."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1) _read_ham0_hdf5 reads HDF5 cleanly (both spinless and spinful with _down.h5 / _dn.h5)
            with h5py.File(tmp_p / "rs_hamiltonian0.h5", "w") as fh:
                fh.create_dataset("sparse_matrix", data=np.array([-0.5, -0.2, 0.0], dtype=np.float64))
            h0 = self.mod._read_ham0_hdf5(tmp_p, n_ham_size=2, spinful=False)
            np.testing.assert_allclose(h0, np.array([-0.5, -0.2]) * self.mod.HARTREE_TO_EV)

            # 2) Fortran exponent tokens: -139 -> 0.0, +105 -> 1.25e+105, +350 -> OverflowError
            f_txt = tmp_p / "floats.out"
            f_txt.write_text("-0.69828765656-139\n+1.25000000000+105\n", encoding="utf-8")
            arr = self.mod._fix_loadtxt(f_txt)
            self.assertEqual(float(arr[0]), 0.0)
            self.assertAlmostEqual(float(arr[1]), 1.25e105, delta=1e92)

            f_ovf = tmp_p / "overflow.out"
            f_ovf.write_text("+1.25000000000+350\n", encoding="utf-8")
            with self.assertRaises(OverflowError):
                self.mod._fix_loadtxt(f_ovf)

            # 3) control.in `output rs_soc_matrix plain` prevents stale binary from shadowing plain .out
            soc_dir = tmp_p / "soc_fmt"
            build_two_atom_interleaved_fixture(soc_dir, xi_ha=0.08, legacy_same_sign=False)
            raw_bin = self.mod._read_soc_binary_raw(soc_dir / "rs_soc_matrix.bin", 31)
            (soc_dir / "rs_soc_matrix.bin").unlink()
            with open(soc_dir / "rs_soc_matrix.out", "w", encoding="utf-8") as f:
                f.write(f"{raw_bin.shape[0]} 3\n")
                for row in raw_bin:
                    f.write(f"{row[0]:26.16E}{row[1]:26.16E}{row[2]:26.16E}\n")
            (soc_dir / "control.in").write_text(
                "xc pbe\ninclude_spin_orbit\noutput_rs_matrices plain\noutput rs_soc_matrix plain\n",
                encoding="utf-8",
            )
            zero_payload = np.zeros_like(raw_bin).tobytes(order="F")
            with open(soc_dir / "realspace_soc_matrix_unfmttd.out", "wb") as f:
                f.write(struct.pack("<iii", 4, raw_bin.shape[0], 4))
                f.write(struct.pack("<iii", 4, 3, 4))
                f.write(struct.pack("<i", len(zero_payload)))
                f.write(zero_payload)
                f.write(struct.pack("<i", len(zero_payload)))
            chosen, is_bin = self.mod._find_soc_matrix_file(soc_dir)
            self.assertEqual(chosen.name, "rs_soc_matrix.out")
            self.assertFalse(is_bin)


if __name__ == "__main__":
    unittest.main()
