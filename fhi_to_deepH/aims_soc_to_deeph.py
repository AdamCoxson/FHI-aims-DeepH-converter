import numpy as np
import h5py
import io
import json
import collections
import math
import os
from pathlib import Path
from ase.io import read
import re
import struct

from functools import partial


from deepx_dock.CONSTANT import DEEPX_INFO_FILENAME
from deepx_dock.CONSTANT import DEEPX_HAMILTONIAN_FILENAME, DEEPX_OVERLAP_FILENAME, DEEPX_POSCAR_FILENAME
from deepx_dock.misc import get_data_dir_lister
from deepx_dock.convert.fhi_aims.parse_ctrl_in import read_from_control_in

structure_reference = '''
shape:
    im_mx: (n_hamiltonian_matrix_size)
    idx_mx: (2, n_cells_in_hamiltonian, n_basis), start and end index for each (i_cell, i_basis_row)
    col_idx_mx: (n_hamiltonian_matrix_size)
    cell_idx: (3, n_cells_in_hamiltonian)

matrix ref:
!             Example with cell_index(1,:) == 0,
!                          cell_index(2,:) == - cell_index(3,:):
!                       j=1   j=2
!             i=1 R=1 (  1     2  )   ! index_hamiltonian(:,1,1) = [ 1, 2]
!             i=2 R=1 (  2*    0  )   ! index_hamiltonian(:,1,2) = [ 0,-1]
!             i=1 R=2 (  0     3  )   ! index_hamiltonian(:,2,1) = [ 3, 3]
!             i=2 R=2 (  0     4  )   ! index_hamiltonian(:,2,2) = [ 4, 4]
!             i=1 R=3 (  0     0  )   ! index_hamiltonian(:,3,1) = [ 0,-1]
!             i=2 R=3 (  3*    4' )   ! index_hamiltoniah(:,3,2) = [ 5, 5]
!             hamiltonian              = [1, 2, 3, 4, 4']  # values
!             column_index_hamiltonian = [1, 2, 2, 2, 2]  # corresponding j
!             ! 2* and 3* are not stored because of symmetry [only 'U' stored]
!             ! 4  and 4' are equal because of symmetry but both stored.
!
!           Looping then looks like this:
!
!           do i_cell_row = 1, n_cells_in_hamiltonian-1   ! yes, "-1".
!             do i_basis_row = 1, n_basis
!               i_index_first = index_hamiltonian(1, i_cell_row, i_basis_row)
!               i_index_last = index_hamiltonian(2, i_cell_row, i_basis_row)
!               do i_index = i_index_first, i_index_last
!                 i_basis_col = column_index_hamiltonian(i_index)
!                 ! Use:
!                 !    hamiltonian(i_index, i_spin)
!                 !    density_matrix_sparse(i_index)
!                 !    and i_basis_row, i_cell_row, i_basis_col
!                 ! or any combination of
!                 !    (i_basis_row, i_loc_cell_row), &
!                 !    & (i_basis_col, i_loc_cell_col),
!                 ! with
!                 !    i_cell_row == &
!                 !    & position_in_hamiltonian(i_loc_cell_row, i_loc_cell_col)
!               end do
!             end do
!           end do
!
!
!           Just a few remarks:
!            * I (JW) would have named
!               + index_hamiltonian        -> row2index
!               + column_index_hamiltonian -> index2col
!              because the former specifies a range of indices for a given row
!              consisting of i_basis_row and i_cell_row.  The latter gives
!              the column (i_basis_col, as i_cell_col=0) for a given index.
!            * It is kind of unconventional in fortran that the fast index
!              corresponds to the column instead of the row.

basis ref:
    do i_basis = 1, n_basis, 1
      i_fn = basis_fn(i_basis)

      write(info_str,'(I5,1X,A8,1X,I3,1X,I3,1X,I3,1X,I3)') &
        i_basis, basisfn_type(i_fn), &
        basis_atom(i_basis), basisfn_n(i_fn), basis_l(i_basis), &
        basis_m(i_basis)
        !   fn.   type   at.   n   l   m
      call localorb_info(info_str,50,'(A)')

    enddo

    phase:
        (-1)**logical_and(m>0, m%2==1)
    order: from m=-l to m=+l (wikipedia real spherical harmonics: https://en.wikipedia.org/wiki/Table_of_spherical_harmonics)
'''

HARTREE_TO_EV = 27.2113845 # 27.211386

_MALFORMED_SCI_RE = re.compile(
    r'^[+-]?(?:\d+\.\d*|\.\d+)-\d{3,}$'
)
_POSITIVE_MALFORMED_SCI_RE = re.compile(
    r'^(?P<mant>[+-]?(?:\d+\.\d*|\.\d+))\+(?P<exp>\d{3,})$'
)
_FERMI_LINE_RE = re.compile(
    r'\|\s*Chemical potential \(Fermi level\)(?:\s+in\s+eV)?\s*:\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?)'
)

DEEPX_ELECTRIC_RESPONSE_FILENAME = "electric_response.h5"
DEEPX_MOMENTUM_FILENAME = "momentum.h5"
DEEPX_HAMILTONIAN0_FILENAME = "hamiltonian0.h5"

AIMS_CONTROL_FILENAME = "control.in"
AIMS_STRUCT_FILENAME = "geometry.in"
AIMS_BASIS_FILENAME = "basis-indices.out"
FILES_MX_IDX = "rs_indices.out"
FILES_MX_IDX_NOSYMM = "rs_indices_nosymm.out"
FILES_NECESSARY = set([AIMS_CONTROL_FILENAME, AIMS_STRUCT_FILENAME, AIMS_BASIS_FILENAME, FILES_MX_IDX])
FILES_LOG = 'aims.out'
FILES_IN = ["rs_overlap.out", "rs_hamiltonian.out"]
FILES_IN_SOC_CANDIDATES = (
    ("rs_soc_matrix.bin", True),
    ("realspace_soc_matrix_unfmttd.out", True),
    ("rs_soc_matrix.out", False),
    ("realspace_soc_matrix.out", False),
)
FILES_IN_SOC = "rs_soc_matrix.out"
FILES_IN_H0 = "rs_hamiltonian0.out"
FILES_IN_SPIN = ["rs_overlap.out", "rs_hamiltonian_up.out", "rs_hamiltonian_dn.out"]
FILES_IN_SPIN_DN_CANDIDATES = ("rs_hamiltonian_dn.out", "rs_hamiltonian_down.out")
FILES_IN_SPIN_H0 = ["rs_hamiltonian0_up.out", "rs_hamiltonian0_dn.out"]
FILES_IN_SPIN_H0_DN_CANDIDATES = ("rs_hamiltonian0_dn.out", "rs_hamiltonian0_down.out")
FILES_IN_HDF5 = ["rs_overlap.h5", "rs_hamiltonian.h5"]
FILES_IN_H0_HDF5 = "rs_hamiltonian0.h5"
FILES_IN_SPIN_HDF5 = ["rs_overlap.h5", "rs_hamiltonian_up.h5", "rs_hamiltonian_down.h5"]
FILES_IN_SPIN_DN_HDF5_CANDIDATES = ("rs_hamiltonian_dn.h5", "rs_hamiltonian_down.h5")
FILES_IN_SPIN_H0_HDF5 = ["rs_hamiltonian0_up.h5", "rs_hamiltonian0_dn.h5"]
FILES_IN_SPIN_H0_DN_HDF5_CANDIDATES = ("rs_hamiltonian0_dn.h5", "rs_hamiltonian0_down.h5")
FILES_IN_ELECTRIC_RESPONSE = ["first_order_H_sparse_coord_2_spin_1.dat", "first_order_H_sparse_coord_3_spin_1.dat", "first_order_H_sparse_coord_1_spin_1.dat"]
FILES_IN_MOMENTUM = ["rs_momentum_matrix2.dat", "rs_momentum_matrix3.dat", "rs_momentum_matrix1.dat"]
FILES_OUT = [DEEPX_HAMILTONIAN_FILENAME, DEEPX_OVERLAP_FILENAME]
UNITS = [HARTREE_TO_EV, 1.0]
BASIS_TYPE_ORDER = {'ionic': 0, 'atomic': 1, 'hydro': 2}  # for sorting basis types

def validation_check_aims(root_dir: Path, prev_dirname: Path):
    all_files = [str(v.name) for v in root_dir.iterdir()]
    if FILES_NECESSARY.issubset(set(all_files)):
        yield prev_dirname

def _read_ctrl_in(aims_dir_path: Path):
    ctrl_in_path = Path(aims_dir_path) / AIMS_CONTROL_FILENAME
    ctrl_params = read_from_control_in(ctrl_in_path)
    spinful = False
    spin_orbit = False
    if 'spin' in ctrl_params.keys():
        if ctrl_params["spin"].lower() == 'collinear':
            spinful = True
    if 'include_spin_orbit' in ctrl_params:
        spin_orbit = True
    aims_data_type:str = ctrl_params.get('output_rs_matrices', None)
    if not aims_data_type:
        raise ValueError("The 'output_rs_matrices' parameter is missing in control.in!")
    #if aims_data_type.lower() == 'hdf5':
    #    raise NotImplementedError("The 'hdf5' output_rs_matrices type is not supported yet!")
    if aims_data_type.lower() not in ['plain', 'hdf5']:
        raise ValueError(f"Unsupported 'output_rs_matrices' type: {aims_data_type}!")

    return ctrl_params, spinful, spin_orbit, aims_data_type.lower()


def _map_positions_to_center_cell(site_positions: np.ndarray, lat: np.ndarray, eps: float = 1e-8):
        """
        Mimic FHI-aims map_to_center_cell behavior for periodic coordinates:
            frac <- frac - eps
            frac <- frac - nint(frac)
            frac <- frac + eps
        """
        map_to_center_cell_matrix = np.linalg.inv(lat)
        frac = site_positions @ map_to_center_cell_matrix
        frac = frac - eps
        frac = frac - np.rint(frac)
        frac = frac + eps
        return frac @ lat

def _parse_struct(aims_dir_path: Path):
    atoms_path = Path(aims_dir_path) / AIMS_STRUCT_FILENAME
    atoms = read(atoms_path)
    ''' NOT change orginal atoms object '''
    is_periodic = False
    if atoms.pbc.any():
        is_periodic = True
        lat = atoms.cell.array
    if not is_periodic:
        lat = np.array([[5.2917721e8,0,0],[0,5.2917721e8,0],[0,0,5.2917721e8]])
    
    site_positions = atoms.get_positions()
    if is_periodic:
        site_positions = _map_positions_to_center_cell(site_positions, lat)
    element = atoms.get_atomic_numbers()
    species = atoms.get_chemical_symbols()

    # Calculate the total number of electrons (occupation)
    total_occupation_num = int(np.sum(np.asarray(element, dtype=int)))

    # Sort atoms to match VASP POSCAR grouping requirement
    # Sort by species to ensure grouped elements (e.g. all C, then all H)
    # Use stable sort to preserve relative order of atoms of the same species
    sort_idxs = np.argsort(species, kind='stable')
    site_positions = site_positions[sort_idxs]
    element = element[sort_idxs]
    species = [species[i] for i in sort_idxs]

    return is_periodic, lat, site_positions, element, species, sort_idxs, total_occupation_num

def _check_and_fix_basis_idx(aims_dir_path: Path) -> io.StringIO:
    '''
    Repair >999-atom / >99999-basis Fortran width overflow (`***` / `*****`) in
    `basis-indices.out` purely in memory without opening `basis-indices.out` in `'w'` mode.

    New-atom boundaries under `at. == '***'` are gated strictly on `type == 'atomic'`
    with `n == 1, l == 0, m == 0`, so `hydro 1 s` polarization shells never corrupt atom IDs.
    '''
    basis_path = Path(aims_dir_path) / AIMS_BASIS_FILENAME

    with open(basis_path, 'r', encoding='utf-8') as bs_idx_file:
        basis_info = bs_idx_file.readlines()

    this_line_info = []
    prev_line_info = []
    this_line_atom_index = 1
    this_line_basis_index = 1
    skips = ["   ", " ", "      ", "   ", "   ", "   "]

    for idx_line, line_info in enumerate(basis_info):
        if line_info.strip() == '':
            continue
        this_line_info = line_info.split()
        if this_line_info[0].startswith('fn'):
            continue
        if len(this_line_info) < 6:
            raise ValueError(f"Invalid basis line: {line_info}")

        if len(prev_line_info) == 0:
            this_line_basis_index = int(this_line_info[0])
            this_line_atom_index = int(this_line_info[2])
            prev_line_info = this_line_info.copy()
            continue

        line_modified = False

        try:
            this_line_basis_index = int(this_line_info[0])
        except ValueError:  # while *****
            this_line_basis_index = int(prev_line_info[0]) + 1
            this_line_info[0] = str(this_line_basis_index)
            line_modified = True

        try:
            this_line_atom_index = int(this_line_info[2])  # if atom_index is int
        except ValueError:  # while ***
            line_modified = True
            this_type = this_line_info[1]
            this_n = int(this_line_info[3])
            this_l = int(this_line_info[4])
            this_m = int(this_line_info[5])
            if this_n <= 0:
                raise ValueError(f"Invalid basis line: {this_line_info}")
            if this_type == "atomic" and this_n == 1:
                if this_l != 0 or this_m != 0:
                    raise ValueError(f"Invalid basis line: {this_line_info}")
                this_line_atom_index += 1
            this_line_info[2] = str(this_line_atom_index)

        if line_modified:
            basis_info[idx_line] = "".join([skips[i] + this_line_info[i] for i in range(len(this_line_info))]) + "\n"

        prev_line_info = this_line_info.copy()

    return io.StringIO("".join(basis_info))

def _parse_basis(
    aims_dir_path: Path,
    atomic_num: int,
    species: list[str],
    sort_idxs: np.ndarray,
    repaired_stream: io.StringIO | None = None,
):
    if repaired_stream is None:
        repaired_stream = _check_and_fix_basis_idx(aims_dir_path)
    repaired_text = repaired_stream.getvalue()

    basis_types = np.loadtxt(
            io.StringIO(repaired_text), dtype=str, usecols=(1,), skiprows=2
        ) # 'atomic', 'ionic', 'hydro', ...
    basis_indices = np.loadtxt(
            io.StringIO(repaired_text),
            dtype=int, usecols=(0,2,3,4,5), skiprows=2
    ) # shape: [N_orb, 5], 5: i_orb, i_atom, n, l, m
    # !!!!!!!!!!!!!!! be careful with i_orb and i_atom are start from 1 !!!!!!!!!!!!!!!!!!!!!
    
    N_orb:int = basis_indices.shape[0]
    assert N_orb == basis_indices[-1,0], "Basis number not match!"
    N_atom:int = max(basis_indices[:, 1])
    assert N_atom == atomic_num, "Atom number not match!"
    basis_indices[:, 0] -= 1  # i_orb start from 0
    basis_indices[:, 1] -= 1  # i_atom start from 0
    
    # Remap atom indices according to the sorting
    old2new = np.zeros(N_atom, dtype=int)
    old2new[sort_idxs] = np.arange(N_atom)
    basis_indices[:, 1] = old2new[basis_indices[:, 1]]

    phase_factor = (-1)**(
            np.logical_and(basis_indices[:,-1] > 0, basis_indices[:,-1] % 2 == 1)
    ) # m > 0 and odd -> -1, else 1    
    # TODO: like SingleAtom, parse basis types into more detailed info if necessary

    orbit_quantity_list:list[int] = [int(0)] * N_atom   # for matrix info
    # Sort indices based on keys: l > n > atom_index > m > basis_type
    # now, not sort.
    '''
    _sorted_indices = sorted(range(basis_indices.shape[0]), 
                             key=lambda k: (basis_indices[k,3], basis_indices[k,2],
                                            basis_indices[k,4], basis_indices[k,1],
                                            BASIS_TYPE_ORDER[basis_types[k]]))

    '''
    # NOT USE SORT!
    _sorted_indices = range(N_orb)
    
    atom_elem_dict:dict[str, int] = collections.Counter(species)  # for POSCAR
    _elem_orb_map:dict[int, list[str]] = {}
    elem_orb_map:dict[str, list[int]] = {}
    basis_trans_index:dict[int, list[int]] = {}  # {idx_atom: [new_basis_indices...]}
    
    for ao in basis_indices:
        atom_index = ao[1]
        orbit_quantity_list[atom_index] += 1

    for atom_idx in range(N_atom):
        _elem_orb_map[atom_idx] = []
        basis_trans_index[atom_idx] = []

    for old_idx in _sorted_indices:
        atom_index, ll, n, m = basis_indices[old_idx,1], basis_indices[old_idx,3],\
                                basis_indices[old_idx,2], basis_indices[old_idx,4]
        basis_trans_index[atom_index].append(old_idx)
        orb_type:str = basis_types[old_idx]
        #if f"{orb_type},{n},{ll}" not in _elem_orb_map[atom_index]:
        if ll == - m:
            _elem_orb_map[atom_index].append(f"{orb_type},{n},{ll}")

    for atom_idx, orb_map in _elem_orb_map.items():
        elem = species[atom_idx]
        elem_orb_map[elem] = [int(inl.split(',')[2]) for inl in orb_map] # only l, for info

    _sub_idx_count = np.zeros(N_atom, dtype = int)
    sub_idx = np.zeros((N_orb, 3), dtype=int)  # row_index = old_index: (atom_index, new_index, new_orb_sub_index_in_atom)
    
    for new_idx in range(N_orb):
        old_idx = _sorted_indices[new_idx]
        atom_index = basis_indices[old_idx,1]
        sub_idx[old_idx, 0] = atom_index
        sub_idx[old_idx, 1] = new_idx
        sub_idx[old_idx, 2] = _sub_idx_count[atom_index]
        _sub_idx_count[atom_index] += 1

    # BE CAREFUL: the phase_factor is corresponding to the old basis order
    return phase_factor, orbit_quantity_list, atom_elem_dict, elem_orb_map, basis_trans_index, N_atom, N_orb, sub_idx

def _read_mx_indices(aims_dir_path: Path, symm: bool = True):
    '''
    type of rs_indices.out:
    <not a comment line>
n_hamiltonian_matrix_size:        91157
n_cells_in_hamiltonian:          106
n_basis:           90
cell_index
    <3 int each line, total n_cells_in_hamiltonian lines>
index_hamiltonian(1,:,:)  # 1=strat_idx, idx_cell, idx_orb
    <n_basis int each line, total n_cells_in_hamiltonian lines>
index_hamiltonian(2,:,:)  # 2=end_idx, idx_cell, idx_orb
    <n_basis int each line, total n_cells_in_hamiltonian lines>
column_index_hamiltonian
    <1 int each line, total n_hamiltonian_matrix_size lines>

    the last line of the cell_index is 99999999, 99999999, 99999999
    and the last of the column_index_hamiltonian is 0
    thus the last line of the (1,:,:), (2,:,:) and col_idx is useless
    '''
    if symm:
        mx_idx_path = Path(aims_dir_path) / FILES_MX_IDX
    else:
        mx_idx_path = Path(aims_dir_path) / FILES_MX_IDX_NOSYMM
    
    with open(mx_idx_path, 'r') as f:
        lines = f.readlines()
    
    n_ham_size = int(lines[0].split()[1])
    n_cells = int(lines[1].split()[1])
    n_basis = int(lines[2].split()[1])

    idx_line = 3
    # Skip header "cell_index"
    if "cell_index" in lines[idx_line]:
        idx_line += 1
    
    cell_indices = []
    for _ in range(n_cells):
        cell_idx_line = lines[idx_line].split()
        cell_indices.append( (int(cell_idx_line[0]), int(cell_idx_line[1]), int(cell_idx_line[2])) )
        idx_line += 1
    
    # Skip header "index_hamiltonian(1,:,:)"
    if "index_hamiltonian" in lines[idx_line]:
        idx_line += 1

    start_idx_matrix = np.zeros( (n_cells, n_basis), dtype=int )
    for i in range(n_cells):
        start_idx_line = lines[idx_line].split()
        for j in range(n_basis):
            start_idx_matrix[i, j] = int(start_idx_line[j])
        idx_line += 1
    
    # Skip header "index_hamiltonian(2,:,:)"
    if "index_hamiltonian" in lines[idx_line]:
        idx_line += 1

    end_idx_matrix = np.zeros( (n_cells, n_basis), dtype=int )
    for i in range(n_cells):
        end_idx_line = lines[idx_line].split()
        for j in range(n_basis):
            end_idx_matrix[i, j] = int(end_idx_line[j])
        idx_line += 1

    # Skip header "column_index_hamiltonian"
    if "column_index" in lines[idx_line]:
        idx_line += 1

    col_idx = np.zeros( (n_ham_size,), dtype=int )
    for i in range(n_ham_size):
        col_idx_line = lines[idx_line].split()
        col_idx[i] = int(col_idx_line[0])
        idx_line += 1


    n_cells -= 1
    cell_indices = cell_indices[:-1]
    start_idx_matrix = start_idx_matrix[:-1, :]
    end_idx_matrix = end_idx_matrix[:-1, :]


    col_idx = col_idx[:-1]
    n_ham_size -= 1

    # fortran to python index
    start_idx_matrix -= 1   # be careful with the index -1 is original 0
    # for end_idx_matrix, -1 is original -1
    col_idx -= 1            # not have index <0

    return n_ham_size, n_cells, n_basis, \
            -np.array(cell_indices, dtype=int), \
            start_idx_matrix, end_idx_matrix, col_idx

def _parse_fortran_float(token: str) -> float:
    """Parse a float token from FHI-aims output, handling 3-digit Fortran exponents.

    Negative 3+-digit exponents missing 'E' (e.g. '-0.69828765656-139') underflow to 0.0.
    Positive 3+-digit exponents missing 'E' (e.g. '+0.12345678900+105') are repaired by
    inserting 'E+', raising OverflowError if the resulting value exceeds IEEE-754 float64.
    """
    try:
        val = float(token)
        if not math.isfinite(val):
            raise OverflowError(f"Non-finite float token: '{token}'")
        return val
    except ValueError:
        if "D" in token or "d" in token:
            try:
                val = float(token.replace("D", "E").replace("d", "E"))
                if not math.isfinite(val):
                    raise OverflowError(f"Overflow in Fortran float token: '{token}'")
                return val
            except ValueError:
                pass
        if _MALFORMED_SCI_RE.match(token):
            return 0.0
        m_pos = _POSITIVE_MALFORMED_SCI_RE.match(token)
        if m_pos is not None:
            repaired = f"{m_pos.group('mant')}E+{m_pos.group('exp')}"
            val = float(repaired)
            if not math.isfinite(val):
                raise OverflowError(
                    f"Positive exponent overflow in Fortran float token: '{token}'"
                )
            return val
        raise ValueError(f"Cannot parse token: '{token}'")


def _fix_loadtxt(file_path: Path, dtype = np.float64):
    """np.loadtxt wrapper that handles malformed Fortran scientific notation."""
    try:
        arr = np.loadtxt(file_path, dtype)
        if not np.all(np.isfinite(arr)):
            raise OverflowError(f"Non-finite value encountered while reading {file_path}")
        return arr
    except OverflowError:
        raise
    except Exception:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        data = []
        for line in lines:
            tokens = line.split()
            if not tokens:
                continue
            row = [_parse_fortran_float(token) for token in tokens]
            data.append(row)
        arr = np.array(data, dtype=dtype)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.ravel()
        return arr

def _read_mx_val(file_path: Path, n_ham_size: int):
    # file type: txt, n_ham_size lines, each line: value, float64
    mx_values = _fix_loadtxt(file_path, dtype=np.float64)

    if mx_values.shape[0] == n_ham_size + 1:
        # Check if the extra value is indeed zero-padding (common in some aims outputs)
        # But primarily rely on shape
        mx_values = mx_values[:-1]
    else:
        assert mx_values.shape[0] == n_ham_size, f"Matrix size match error: expected {n_ham_size}, got {mx_values.shape[0]}"
    return mx_values

def _read_ovlp(aims_dir_path: Path, n_ham_size: int):
    ovlp_path = Path(aims_dir_path) / FILES_IN[0]
    return _read_mx_val(ovlp_path, n_ham_size)

def _resolve_spin_dn_path(aims_dir_path: Path, candidates: tuple[str, ...]) -> Path:
    base = Path(aims_dir_path)
    found: list[Path] = []
    for name in candidates:
        p = base / name
        if p.is_file() and not any(os.path.samefile(p, ex) for ex in found):
            found.append(p)
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ValueError(f"Ambiguous spin-down matrix files in {base}: {names}")
    if not found:
        raise FileNotFoundError(
            f"No spin-down matrix file found in {base} (searched: {', '.join(candidates)})"
        )
    return found[0]

def _read_ham(aims_dir_path: Path, n_ham_size: int, spinful: bool, minus_H0: bool = False):
    base = Path(aims_dir_path)
    if spinful:
        if (base / FILES_IN[1]).is_file():
            raise ValueError(
                f"Ambiguous Hamiltonian files in {base}: unpolarized {FILES_IN[1]} coexists "
                f"with spin collinear setting"
            )
        ham_up_path = base / FILES_IN_SPIN[1]
        ham_dn_path = _resolve_spin_dn_path(base, FILES_IN_SPIN_DN_CANDIDATES)
        ham_up_values = _read_mx_val(ham_up_path, n_ham_size) * HARTREE_TO_EV
        ham_dn_values = _read_mx_val(ham_dn_path, n_ham_size) * HARTREE_TO_EV
        if minus_H0:
            ham0_up_path = base / FILES_IN_SPIN_H0[0]
            ham0_dn_path = _resolve_spin_dn_path(base, FILES_IN_SPIN_H0_DN_CANDIDATES)
            ham0_up_values = _read_mx_val(ham0_up_path, n_ham_size) * HARTREE_TO_EV
            ham0_dn_values = _read_mx_val(ham0_dn_path, n_ham_size) * HARTREE_TO_EV
            ham_up_values -= ham0_up_values
            ham_dn_values -= ham0_dn_values
        return ham_up_values, ham_dn_values
    else:
        if (base / FILES_IN_SPIN[1]).is_file() or any((base / c).is_file() for c in FILES_IN_SPIN_DN_CANDIDATES):
            raise ValueError(
                f"Ambiguous Hamiltonian files in {base}: spin-collinear Hamiltonian files "
                f"coexist with non-collinear control.in"
            )
        ham_path = base / FILES_IN[1]
        ham_values = _read_mx_val(ham_path, n_ham_size) * HARTREE_TO_EV
        if minus_H0:
            ham0_plain_path = base / FILES_IN_H0
            ham0_values = _read_mx_val(ham0_plain_path, n_ham_size) * HARTREE_TO_EV
            ham_values -= ham0_values
        return ham_values

def _read_ham0(aims_dir_path: Path, n_ham_size: int, spinful: bool):
    base = Path(aims_dir_path)
    if spinful:
        ham0_up_path = base / FILES_IN_SPIN_H0[0]
        ham0_dn_path = _resolve_spin_dn_path(base, FILES_IN_SPIN_H0_DN_CANDIDATES)
        ham0_up_values = _read_mx_val(ham0_up_path, n_ham_size) * HARTREE_TO_EV
        ham0_dn_values = _read_mx_val(ham0_dn_path, n_ham_size) * HARTREE_TO_EV
        return ham0_up_values, ham0_dn_values
    else:
        ham0_plain_path = base / FILES_IN_H0
        ham0_values = _read_mx_val(ham0_plain_path, n_ham_size) * HARTREE_TO_EV
        return ham0_values

def _parse_requested_soc_format(aims_dir_path: Path) -> str | None:
    """Return 'plain', 'binary', or None from `output rs_soc_matrix` in control.in."""
    ctrl_path = Path(aims_dir_path) / AIMS_CONTROL_FILENAME
    if not ctrl_path.is_file():
        return None
    requested: str | None = None
    with open(ctrl_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            clean = raw_line.split("#", 1)[0].strip()
            if not clean:
                continue
            tokens = clean.split()
            if len(tokens) >= 2 and tokens[0].lower() == "output" and tokens[1].lower() in (
                "rs_soc_matrix",
                "realspace_soc_matrix",
            ):
                if len(tokens) < 3:
                    continue
                fmt = tokens[2].lower()
                if fmt not in ("plain", "binary"):
                    raise ValueError(
                        f"Unsupported 'output rs_soc_matrix' format {tokens[2]!r} in {ctrl_path} "
                        f"(expected 'plain' or 'binary')"
                    )
                if requested is not None and requested != fmt:
                    raise ValueError(
                        f"Conflicting 'output rs_soc_matrix' format directives in {ctrl_path}: "
                        f"{requested!r} vs {fmt!r}"
                    )
                requested = fmt
    return requested


def _find_soc_matrix_file(aims_dir_path: Path) -> tuple[Path, bool]:
    """Locate the SOC matrix file, honoring `control.in` `output rs_soc_matrix` format when present."""
    base = Path(aims_dir_path)
    requested_fmt = _parse_requested_soc_format(base)
    if requested_fmt == "plain":
        candidates = tuple((name, is_bin) for name, is_bin in FILES_IN_SOC_CANDIDATES if not is_bin)
    elif requested_fmt == "binary":
        candidates = tuple((name, is_bin) for name, is_bin in FILES_IN_SOC_CANDIDATES if is_bin)
    else:
        candidates = FILES_IN_SOC_CANDIDATES
        # Guard against mixed Nov26 + legacy binary collision in auto discovery
        nov_bin = base / "rs_soc_matrix.bin"
        leg_bin = base / "realspace_soc_matrix_unfmttd.out"
        if nov_bin.is_file() and leg_bin.is_file() and not os.path.samefile(nov_bin, leg_bin):
            raise ValueError(
                f"Ambiguous binary SOC files in {base}: both rs_soc_matrix.bin and "
                f"realspace_soc_matrix_unfmttd.out exist"
            )

    if requested_fmt in ("plain", "binary"):
        existing_fmt = []
        for name, is_bin in candidates:
            p = base / name
            if p.is_file() and not any(os.path.samefile(p, ex[0]) for ex in existing_fmt):
                existing_fmt.append((p, is_bin))
        if len(existing_fmt) > 1:
            names = ", ".join(p.name for p, _ in existing_fmt)
            raise ValueError(
                f"Ambiguous {requested_fmt} SOC matrix files in {base}: {names}"
            )
        if len(existing_fmt) == 1:
            return existing_fmt[0]
    else:
        for filename, is_binary in candidates:
            candidate = base / filename
            if candidate.is_file():
                return candidate, is_binary

    searched = ", ".join(name for name, _ in candidates)
    raise FileNotFoundError(
        f"No real-space SOC matrix file found in {base} (searched: {searched})"
    )


def _read_soc_binary_raw(soc_path: Path, n_ham_size: int) -> np.ndarray:
    """Read Fortran sequential unformatted SOC matrix in Hartree.

    Auto-detects 4-byte vs 8-byte record markers and Int32 vs Int64 header ints.
    """
    file_size = soc_path.stat().st_size
    size_mismatch_ld = None

    for marker_bytes in (4, 8):
        marker_fmt = "<Q" if marker_bytes == 8 else "<I"
        for int_bytes in (4, 8):
            int_fmt = "<q" if int_bytes == 8 else "<i"
            min_size = 3 * 2 * marker_bytes + 2 * int_bytes
            if file_size < min_size:
                continue
            with open(soc_path, "rb") as f:
                m1 = struct.unpack(marker_fmt, f.read(marker_bytes))[0]
                if m1 != int_bytes:
                    continue
                ld = struct.unpack(int_fmt, f.read(int_bytes))[0]
                m1_end = struct.unpack(marker_fmt, f.read(marker_bytes))[0]
                if m1_end != m1 or ld <= 0:
                    continue

                m2 = struct.unpack(marker_fmt, f.read(marker_bytes))[0]
                if m2 != int_bytes:
                    continue
                ncols = struct.unpack(int_fmt, f.read(int_bytes))[0]
                m2_end = struct.unpack(marker_fmt, f.read(marker_bytes))[0]
                if m2_end != m2 or ncols != 3:
                    continue

                expected_payload_bytes = ld * 3 * 8
                m3 = struct.unpack(marker_fmt, f.read(marker_bytes))[0]
                if m3 != expected_payload_bytes:
                    continue
                if f.tell() + expected_payload_bytes + marker_bytes != file_size:
                    continue

                if ld not in (n_ham_size, n_ham_size + 1):
                    size_mismatch_ld = ld
                    continue

                arr = np.fromfile(f, dtype="<f8", count=ld * 3)
                m3_end_raw = f.read(marker_bytes)
                if len(m3_end_raw) != marker_bytes:
                    continue
                m3_end = struct.unpack(marker_fmt, m3_end_raw)[0]
                if m3_end != m3 or arr.size != ld * 3:
                    continue
                soc_data = arr.reshape((ld, 3), order="F")
                if soc_data.shape[0] == n_ham_size + 1:
                    soc_data = soc_data[:-1, :]
                return soc_data

    if size_mismatch_ld is not None:
        raise AssertionError(
            f"SOC matrix size match error: expected {n_ham_size}, got {size_mismatch_ld}"
        )
    raise ValueError(
        f"Failed to parse binary Fortran unformatted SOC matrix {soc_path} "
        f"(file_size={file_size}, expected n_ham_size={n_ham_size})"
    )


def _read_soc_plain_raw(soc_path: Path, n_ham_size: int) -> np.ndarray:
    """Read plain-text SOC matrix in Hartree."""
    with open(soc_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if lines and len(lines[0].split()) == 2:
        lines = lines[1:]  # Skip header (n_ham_size, 3)

    data = []
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        data.append([_parse_fortran_float(x) for x in tokens])
    soc_data = np.array(data, dtype=np.float64)

    if soc_data.shape[0] == n_ham_size + 1:
        soc_data = soc_data[:-1, :]
    else:
        assert soc_data.shape[0] == n_ham_size, (
            f"SOC matrix size match error: expected {n_ham_size}, got {soc_data.shape[0]}"
        )
    return soc_data


def _read_soc_matrices(aims_dir_path: Path, n_ham_size: int):
    soc_path, is_binary = _find_soc_matrix_file(aims_dir_path)
    if is_binary:
        soc_data_ha = _read_soc_binary_raw(soc_path, n_ham_size)
    else:
        soc_data_ha = _read_soc_plain_raw(soc_path, n_ham_size)
    soc_data = soc_data_ha * HARTREE_TO_EV
    return soc_data[:, 0], soc_data[:, 1], soc_data[:, 2]


def _is_canonical_positive_R(nR) -> bool:
    for comp in nR:
        if comp > 0:
            return True
        if comp < 0:
            return False
    return False


def _normalize_legacy_soc_sign(mode: str | bool) -> str:
    if isinstance(mode, bool):
        return "true" if mode else "false"
    normalized = str(mode).strip().lower()
    if normalized not in ("auto", "true", "false"):
        raise ValueError(f"legacy_soc_sign must be 'auto', 'true', or 'false', got {mode!r}")
    return normalized


def _detect_legacy_soc_sign(
    start_idx_matrix: np.ndarray,
    end_idx_matrix: np.ndarray,
    col_idx: np.ndarray,
    cell_indices: np.ndarray,
    soc_components_ev: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_cells: int,
    n_basis: int,
    threshold_ha: float = 1e-10,
) -> bool:
    """Detect whether R != 0, ib == jb SOC entries carry the legacy same-sign bug.

    Inspects canonical (+R, ib, ib) vs (-R, ib, ib) pairs with |val| > threshold_ha.
    Returns True if all significant pairs are same-sign (legacy 260530 bug),
    False if all are opposite-sign (FHIaims_Nov26) or none exceed threshold.
    Raises ValueError if mixed same-sign and opposite-sign pairs are found.
    """
    threshold_ev = threshold_ha * HARTREE_TO_EV
    cell_map = {
        (int(cell_indices[r, 0]), int(cell_indices[r, 1]), int(cell_indices[r, 2])): r
        for r in range(n_cells)
    }

    same_sign_count = 0
    opp_sign_count = 0

    for idx_R in range(n_cells):
        nR = (
            int(cell_indices[idx_R, 0]),
            int(cell_indices[idx_R, 1]),
            int(cell_indices[idx_R, 2]),
        )
        if not any(nR) or not _is_canonical_positive_R(nR):
            continue
        idx_neg_R = cell_map.get((-nR[0], -nR[1], -nR[2]))
        if idx_neg_R is None:
            continue

        for ib in range(n_basis):
            s_pos = int(start_idx_matrix[idx_R, ib])
            e_pos = int(end_idx_matrix[idx_R, ib])
            if s_pos < 0 or e_pos <= s_pos:
                continue
            s_neg = int(start_idx_matrix[idx_neg_R, ib])
            e_neg = int(end_idx_matrix[idx_neg_R, ib])
            if s_neg < 0 or e_neg <= s_neg:
                continue

            pos_matches = np.where(col_idx[s_pos:e_pos] == ib)[0]
            if pos_matches.size == 0:
                continue
            neg_matches = np.where(col_idx[s_neg:e_neg] == ib)[0]
            if neg_matches.size == 0:
                continue

            idx_pos = s_pos + int(pos_matches[0])
            idx_neg = s_neg + int(neg_matches[0])

            for comp_arr in soc_components_ev:
                v_pos = float(comp_arr[idx_pos])
                v_neg = float(comp_arr[idx_neg])
                if abs(v_pos) > threshold_ev and abs(v_neg) > threshold_ev:
                    if v_pos * v_neg > 0.0:
                        same_sign_count += 1
                    elif v_pos * v_neg < 0.0:
                        opp_sign_count += 1

    if same_sign_count > 0 and opp_sign_count > 0:
        raise ValueError(
            f"Mixed same-sign (n={same_sign_count}) and opposite-sign (n={opp_sign_count}) "
            f"R!=0, ib==jb SOC entries above {threshold_ha} Ha; cannot auto-detect SOC sign convention."
        )
    return same_sign_count > 0

def _parse_whether_electric_response(aims_dir_path: Path) -> bool:
    # if have FILES_IN_ELECTRIC_RESPONSE
    for in_path in FILES_IN_ELECTRIC_RESPONSE:
        if (aims_dir_path / in_path).exists():
            return True
    return False

def _parse_whether_momentum(aims_dir_path: Path) -> bool:
    # if have FILES_IN_MOMENTUM
    for in_path in FILES_IN_MOMENTUM:
        if (aims_dir_path / in_path).exists():
            return True
    return False

def _read_electric_response(aims_dir_path: Path, n_ham_size: int):
    first_order_matrices: list[np.ndarray] = []
    for in_path in FILES_IN_ELECTRIC_RESPONSE:
        filepath = aims_dir_path / in_path
        first_order_matrices.append(_read_mx_val(filepath, n_ham_size) * HARTREE_TO_EV)
    return first_order_matrices

def _read_momentum_matrix_nosymm(aims_dir_path: Path, n_ham_size_nosymm: int):
    momentum_matrices: list[np.ndarray] = []
    for in_path in FILES_IN_MOMENTUM:
        filepath = aims_dir_path / in_path
        momentum_matrices.append(_read_mx_val(filepath, n_ham_size_nosymm))
    return momentum_matrices

def _read_mx_val_hdf5(file_path: Path, n_ham_size: int):
    # file type: hdf5, dataset 'sparse_matrix', size n_ham_size
    with h5py.File(file_path, 'r') as f:
        mx_values = f['sparse_matrix'][:]
    mx_values = np.array(mx_values, dtype=np.float64)
    if mx_values.shape[0] == n_ham_size + 1:
        # Check if the extra value is indeed zero-padding (common in some aims outputs)
        # But primarily rely on shape
        mx_values = mx_values[:-1]
    else:
        assert mx_values.shape[0] == n_ham_size, f"Matrix size match error: expected {n_ham_size}, got {mx_values.shape[0]}"
    return mx_values

def _read_ovlp_hdf5(aims_dir_path: Path, n_ham_size: int):
    ovlp_path = Path(aims_dir_path) / FILES_IN_HDF5[0]
    return _read_mx_val_hdf5(ovlp_path, n_ham_size)

def _read_ham_hdf5(aims_dir_path: Path, n_ham_size: int, spinful: bool, minus_H0: bool = False):
    base = Path(aims_dir_path)
    if spinful:
        if (base / FILES_IN_HDF5[1]).is_file():
            raise ValueError(
                f"Ambiguous HDF5 Hamiltonian files in {base}: unpolarized {FILES_IN_HDF5[1]} "
                f"coexists with spin collinear setting"
            )
        ham_up_path = base / FILES_IN_SPIN_HDF5[1]
        ham_dn_path = _resolve_spin_dn_path(base, FILES_IN_SPIN_DN_HDF5_CANDIDATES)
        ham_up_values = _read_mx_val_hdf5(ham_up_path, n_ham_size) * HARTREE_TO_EV
        ham_dn_values = _read_mx_val_hdf5(ham_dn_path, n_ham_size) * HARTREE_TO_EV
        if minus_H0:
            ham0_up_path = base / FILES_IN_SPIN_H0_HDF5[0]
            ham0_dn_path = _resolve_spin_dn_path(base, FILES_IN_SPIN_H0_DN_HDF5_CANDIDATES)
            ham0_up_values = _read_mx_val_hdf5(ham0_up_path, n_ham_size) * HARTREE_TO_EV
            ham0_dn_values = _read_mx_val_hdf5(ham0_dn_path, n_ham_size) * HARTREE_TO_EV
            ham_up_values -= ham0_up_values
            ham_dn_values -= ham0_dn_values
        return ham_up_values, ham_dn_values
    else:
        if (base / FILES_IN_SPIN_HDF5[1]).is_file() or any(
            (base / c).is_file() for c in FILES_IN_SPIN_DN_HDF5_CANDIDATES
        ):
            raise ValueError(
                f"Ambiguous HDF5 Hamiltonian files in {base}: spin-collinear HDF5 files "
                f"coexist with non-collinear control.in"
            )
        ham_path = base / FILES_IN_HDF5[1]
        ham_values = _read_mx_val_hdf5(ham_path, n_ham_size) * HARTREE_TO_EV
        if minus_H0:
            ham0_path = base / FILES_IN_H0_HDF5
            ham0_values = _read_mx_val_hdf5(ham0_path, n_ham_size) * HARTREE_TO_EV
            ham_values -= ham0_values
        return ham_values

def _read_ham0_hdf5(aims_dir_path: Path, n_ham_size: int, spinful: bool):
    base = Path(aims_dir_path)
    if spinful:
        ham0_up_path = base / FILES_IN_SPIN_H0_HDF5[0]
        ham0_dn_path = _resolve_spin_dn_path(base, FILES_IN_SPIN_H0_DN_HDF5_CANDIDATES)
        ham0_up_values = _read_mx_val_hdf5(ham0_up_path, n_ham_size) * HARTREE_TO_EV
        ham0_dn_values = _read_mx_val_hdf5(ham0_dn_path, n_ham_size) * HARTREE_TO_EV
        return ham0_up_values, ham0_dn_values
    else:
        ham0_path = Path(aims_dir_path) / FILES_IN_H0_HDF5
        ham0_values = _read_mx_val_hdf5(ham0_path, n_ham_size) * HARTREE_TO_EV
        return ham0_values

def _read_fermi(aims_dir_path: Path):
    log_path = Path(aims_dir_path) / FILES_LOG
    fermi_energy = 0.0
    '''
    Matches both scalar-relativistic and post-SOC FHI-aims Fermi lines:
        | Chemical potential (Fermi level):    -5.35075436 eV
        | Chemical potential (Fermi level) in eV                 : -.49989221E+01
    '''
    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m = _FERMI_LINE_RE.search(line)
            if m is not None:
                fermi_energy = _parse_fortran_float(m.group(1))
    return fermi_energy

def _trans_mxs_to_R_dict(start_idx_matrix:np.ndarray, end_idx_matrix:np.ndarray, col_idx:np.ndarray,
                          cell_indices:np.ndarray, orbit_quantity_list: list[int], phase_factor: np.ndarray,
                          mxs: list[np.ndarray], n_cells:int, n_basis:int, sub_idx:np.ndarray, symm:bool = True, symm_signs: list[int] = None, tolerance: float = 1e-4, apply_legacy_soc_sign: bool = True):
    '''
    deeph data structure ref:
        atom_pairs: (n_atom_pairs, 5), int
                    each row: [R1, R2, R3; i_atom, j_atom]
        chunk_boundaries: (n_atom_pairs+1,), int
                    each element: starting index of each chunk in atom_pairs
        chunk_shapes: (n_atom_pairs, 2), int
                    each row: [n_rows, n_cols] of the corresponding chunk
                            n_rows_i * n_cols_i = chunk_boundaries(i+1) - chunk_boundaries(i)
        entries: (M,), double if spinless or ovlp, complex double if spinful
                    sorted entries of all chunks concatenated
    '''
    num_mx = len(mxs)
    if symm_signs is None:
        symm_signs = [1] * num_mx
    mx_R:dict[tuple, list[np.ndarray]] = {}
    pop_R:dict[tuple, list[np.ndarray]] = {}

    for idx_R in range(n_cells):
        nR:np.ndarray = cell_indices[idx_R] # (R1, R2, R3)
        for idx_i_basis in range(n_basis):
            # old orb index is idx_i_basis
            i_atom = sub_idx[idx_i_basis, 0]   # (atom_index, new_index, new_orb_sub_index_in_atom)
            start_idx_in_val = start_idx_matrix[idx_R, idx_i_basis]
            end_idx_in_val = end_idx_matrix[idx_R, idx_i_basis]
            if start_idx_in_val < 0 or end_idx_in_val < 0 or end_idx_in_val < start_idx_in_val - 0.1:
                continue
            for idx_in_val in range(start_idx_in_val, end_idx_in_val):
                idx_j_basis = col_idx[idx_in_val]  # old orb index
                j_atom = sub_idx[idx_j_basis, 0]
                R_key = (int(nR[0]), int(nR[1]), int(nR[2]), int(i_atom), int(j_atom))
                R_hermi_key = (-int(nR[0]), -int(nR[1]), -int(nR[2]), int(j_atom), int(i_atom))
                if R_key not in mx_R:
                    mx_R[R_key] = [
                        np.zeros((orbit_quantity_list[i_atom], orbit_quantity_list[j_atom]), dtype=mx.dtype)
                        for mx in mxs
                    ]
                    pop_R[R_key] = [
                        np.zeros((orbit_quantity_list[i_atom], orbit_quantity_list[j_atom]), dtype=bool)
                        for _ in mxs
                    ]
                if R_hermi_key not in mx_R:
                    mx_R[R_hermi_key] = [
                        np.zeros((orbit_quantity_list[j_atom], orbit_quantity_list[i_atom]), dtype=mx.dtype)
                        for mx in mxs
                    ]
                    pop_R[R_hermi_key] = [
                        np.zeros((orbit_quantity_list[j_atom], orbit_quantity_list[i_atom]), dtype=bool)
                        for _ in mxs
                    ]
                # fill in values
                idx_row_sub = sub_idx[idx_i_basis, 2]
                idx_col_sub = sub_idx[idx_j_basis, 2]
                for mx_idx in range(num_mx):
                    single_val = mxs[mx_idx][idx_in_val] * phase_factor[idx_i_basis] * phase_factor[idx_j_basis]

                    # Fix for FHI-aims Category A diagonal symmetry bug (legacy 260530 builds only)
                    # If this is a SOC matrix (symm_signs == -1), and it's a diagonal element
                    # (same orbital) with R != 0, enforce antisymmetry consistently when requested.
                    if apply_legacy_soc_sign and any(nR) and (idx_i_basis == idx_j_basis) and (symm_signs is not None) and (symm_signs[mx_idx] == -1):
                        if not _is_canonical_positive_R(nR):
                            single_val = -single_val

                    # FHI-aims CSC stores upper-triangle (+R_aims, i_row <= j_col) where
                    # idx_i_basis = j_col, idx_j_basis = i_row, and nR = -R_aims.
                    # Placing into R_key = (-R_aims, j_atom, i_atom)[j_loc, i_loc] is the
                    # transpose partner of (+R_aims, i_atom, j_atom)[i_loc, j_loc], so
                    # antisymmetric matrices (symm_signs == -1) must be negated at R_key
                    # and kept positive at R_hermi_key.
                    val_R_key = single_val * symm_signs[mx_idx]
                    if pop_R[R_key][mx_idx][idx_row_sub, idx_col_sub]:
                        existing_r = mx_R[R_key][mx_idx][idx_row_sub, idx_col_sub]
                        if abs(existing_r - val_R_key) >= tolerance:
                            raise ValueError(
                                f"Hermitian check failed for mx_idx={mx_idx} at R={nR}, "
                                f"atom pair=({i_atom},{j_atom}), orb=({idx_i_basis},{idx_j_basis}): "
                                f"existing={existing_r}, new={val_R_key}, tolerance={tolerance}"
                            )
                    mx_R[R_key][mx_idx][idx_row_sub, idx_col_sub] = val_R_key
                    pop_R[R_key][mx_idx][idx_row_sub, idx_col_sub] = True
                    if symm:
                        single_hermi = single_val  # == val_R_key * symm_signs[mx_idx]
                        if not pop_R[R_hermi_key][mx_idx][idx_col_sub, idx_row_sub]:
                            mx_R[R_hermi_key][mx_idx][idx_col_sub, idx_row_sub] = single_hermi  # real matrix assumed
                            pop_R[R_hermi_key][mx_idx][idx_col_sub, idx_row_sub] = True
                        else:
                            existing_h = mx_R[R_hermi_key][mx_idx][idx_col_sub, idx_row_sub]
                            if abs(existing_h - single_hermi) >= tolerance:
                                raise ValueError(
                                    f"Hermitian check failed for mx_idx={mx_idx} at R={nR}, "
                                    f"atom pair=({i_atom},{j_atom}), orb=({idx_i_basis},{idx_j_basis}): "
                                    f"existing={existing_h}, new={single_hermi}, tolerance={tolerance}"
                                )

    if symm:
        # Enforce exact 0.5 * (H(R) + H(-R)^dagger) Hermiticity / antisymmetry after validation
        visited_keys: set[tuple] = set()
        for key in list(mx_R.keys()):
            if key in visited_keys:
                continue
            neg_key = (-key[0], -key[1], -key[2], key[4], key[3])
            visited_keys.add(key)
            visited_keys.add(neg_key)
            for mx_idx in range(num_mx):
                sign = symm_signs[mx_idx]
                if key == neg_key:
                    mx_R[key][mx_idx] = 0.5 * (mx_R[key][mx_idx] + sign * mx_R[key][mx_idx].T)
                else:
                    avg = 0.5 * (mx_R[key][mx_idx] + sign * mx_R[neg_key][mx_idx].T)
                    mx_R[key][mx_idx] = avg
                    mx_R[neg_key][mx_idx] = sign * avg.T

    return num_mx, mx_R

def _trans_R_dict_to_entries(mx_R: dict[tuple, list[np.ndarray]], num_mx: int):
    entries_lst = [ [] for _ in range(num_mx) ]  # list of entries for each matrix
    num_of_atom_pairs = len(mx_R.keys())
    atom_pairs = np.zeros((num_of_atom_pairs, 5), dtype=int)
    chunk_boundaries = np.zeros((num_of_atom_pairs + 1,), dtype=int)
    chunk_shapes = np.zeros((num_of_atom_pairs, 2), dtype=int)
    idx_pair = 0
    for atom_pair_key, sub_mx_lst in mx_R.items():
        atom_pairs[idx_pair, :] = np.array(atom_pair_key, dtype=int)
        n_rows, n_cols = sub_mx_lst[0].shape
        chunk_shapes[idx_pair, 0] = n_rows
        chunk_shapes[idx_pair, 1] = n_cols
        for mx_idx in range(num_mx):
            entries_lst[mx_idx].append( sub_mx_lst[mx_idx].flatten())
        chunk_boundaries[idx_pair + 1] = chunk_boundaries[idx_pair] + n_rows * n_cols
        idx_pair += 1
    entries = [ np.concatenate(entries_sublist) for entries_sublist in entries_lst ]

    return atom_pairs, chunk_boundaries, chunk_shapes, entries

def _trans_mxs_to_entries(start_idx_matrix:np.ndarray, end_idx_matrix:np.ndarray, col_idx:np.ndarray,
                          cell_indices:np.ndarray, orbit_quantity_list: list[int], phase_factor: np.ndarray,
                          mxs: list[np.ndarray], n_cells:int, n_basis:int, sub_idx:np.ndarray, symm:bool = True, symm_signs: list[int] = None, tolerance: float = 1e-4, apply_legacy_soc_sign: bool = True):

    num_mx, mx_R = _trans_mxs_to_R_dict(start_idx_matrix, end_idx_matrix, col_idx, cell_indices, orbit_quantity_list,
                                        phase_factor, mxs, n_cells, n_basis, sub_idx, symm=symm, symm_signs=symm_signs, tolerance=tolerance, apply_legacy_soc_sign=apply_legacy_soc_sign)

    atom_pairs, chunk_boundaries, chunk_shapes, entries = _trans_R_dict_to_entries(mx_R, num_mx)

    return atom_pairs, chunk_boundaries, chunk_shapes, entries

def _trans_electric_response_to_entries(start_idx_matrix:np.ndarray, end_idx_matrix:np.ndarray, col_idx:np.ndarray,
                          cell_indices:np.ndarray, orbit_quantity_list: list[int], phase_factor: np.ndarray,
                          first_order_matrices: list[np.ndarray], n_cells:int, n_basis:int, sub_idx:np.ndarray, symm: bool = True):

    assert len(first_order_matrices) == 3, "Expected three first-order matrices for electric response"
    _, mx_R = _trans_mxs_to_R_dict(start_idx_matrix, end_idx_matrix, col_idx, cell_indices, orbit_quantity_list,
                                        phase_factor, first_order_matrices, n_cells, n_basis, sub_idx, symm=symm)

    first_order_mx_R: dict[tuple[int, int, int, int, int], list[np.ndarray]] = {}
    for key, mx_list in mx_R.items():
        # key: (R1, R2, R3, i_atom, j_atom), each edge
        # mx_list: [dHde_y, dHde_z, dHde_x]
        # to: concatenate[dHde_y, dHde_z, dHde_x], let each edge to x l=1, m=[-1,0,1]
        first_order_mx_R[key] = [np.concatenate(mx_list, axis=0)]

    atom_pairs, chunk_boundaries, chunk_shapes, entries = _trans_R_dict_to_entries(first_order_mx_R, 1)

    return atom_pairs, chunk_boundaries, chunk_shapes, entries[0]

class PeriodicAimsDataTranslator:
    def __init__(self,
        aims_data_dir, deeph_data_dir,
        export_H=True, export_H0=False,
        export_rho=False, export_r=False,
        minus_H0 = False, tolerance: float = 1e-4,
        n_jobs=-1, n_tier=0, legacy_soc_sign: str | bool = "auto"
    ):
        self.aims_data_dir = Path(aims_data_dir)
        self.deeph_data_dir = Path(deeph_data_dir)
        self.export_H = export_H
        self.export_H0 = export_H0
        self.export_rho = export_rho
        self.export_r = export_r
        self.minus_H0 = minus_H0
        self.tolerance = tolerance
        self.n_jobs = n_jobs
        self.n_tier = n_tier
        self.legacy_soc_sign = _normalize_legacy_soc_sign(legacy_soc_sign)
        self.deeph_data_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def transfer_one_aims_to_deeph(dir_name: str, aims_path: Path, deeph_path: Path,
                                  export_H = True,  export_H0 = False,
                                  export_rho=False, export_r=False, minus_H0=False, tolerance: float = 1e-4,
                                  legacy_soc_sign: str | bool = "auto"):
        aims_dir_path = aims_path / dir_name
        if not aims_dir_path.is_dir():
            return
        deeph_dir_path = deeph_path / dir_name
        reader = FHIAimsReader(aims_dir_path, deeph_dir_path, export_H, export_H0, export_rho, export_r, tolerance, legacy_soc_sign=legacy_soc_sign)
        ierr = reader.analysis_data(minus_H0=minus_H0)
        reader.dump_data()
        return ierr

class FHIAimsReader:
    def __init__(self, aims_path: str | Path, deeph_path: str | Path,
                export_H = True,  export_H0 = False,
                export_rho=False, export_r=False, tolerance: float = 1e-4,
                legacy_soc_sign: str | bool = "auto"):
        self.aims_path = Path(aims_path)
        self.deeph_path = Path(deeph_path)
        self.mx_lst:list[np.ndarray] = []  # list of sparse matrix
        self.export_H = export_H; self.export_H0 = export_H0
        self.export_rho = export_rho; self.export_r = export_r
        self.tolerance = tolerance
        self.legacy_soc_sign = _normalize_legacy_soc_sign(legacy_soc_sign)
        self.detected_legacy_soc_sign: bool | None = None

    def analysis_data(self, minus_H0=False):
        # ------------ calculation parameters from control.in ------------
        self.ctrl_params, self.spinful, self.spin_orbit, self.aims_data_type = _read_ctrl_in(self.aims_path)  # DONE: plain / hdf5
        # ------------ structure info from geometry.in ------------
        self.is_periodic, self.lat, self.site_positions, \
        self.element, self.species, sort_idxs, self.total_occ_num = _parse_struct(self.aims_path)
        assert self.is_periodic, "Only periodic system is supported!"
        # ------------ basis info from basis-indices.out (repaired in memory) ------------
        repaired_basis = _check_and_fix_basis_idx(self.aims_path)
        self.phase_factor, self.orbit_quantity_list, self.atom_elem_dict, \
        self.elem_orb_map, self.basis_trans_index, N_atom, N_orb, self.sub_idx = _parse_basis(
            self.aims_path, len(self.element), self.species, sort_idxs, repaired_stream=repaired_basis
        )
            # check
        assert N_atom == len(self.element), "Atom number not match!"
        self.natom = N_atom
        # ------------ matrix indices from rs_indices.out ------------
        self.n_ham_size, self.n_cells, self.n_basis, self.cell_indices, \
        self.start_idx_matrix, self.end_idx_matrix, self.col_idx = _read_mx_indices(self.aims_path)
            # check
        assert N_orb == sum(self.orbit_quantity_list) == self.n_basis, "Basis number not match!"
        # ------------ matrix values from rs_overlap.out and rs_hamiltonian.out ------------
        self.mx_lst = []
        if self.aims_data_type == 'plain':
            self.mx_lst.append(_read_ovlp(self.aims_path, self.n_ham_size))
            if self.export_H:
                if self.spin_orbit:
                    if self.spinful:
                        ham_up_values, ham_dn_values = _read_ham(
                            self.aims_path, self.n_ham_size, spinful=True, minus_H0=minus_H0
                        )
                        pi_x, pi_y, pi_z = _read_soc_matrices(self.aims_path, self.n_ham_size)
                        self.mx_lst.extend([ham_up_values, ham_dn_values, pi_x, pi_y, pi_z])
                    else:
                        h_scal = _read_ham(self.aims_path, self.n_ham_size, spinful=False, minus_H0=minus_H0)
                        pi_x, pi_y, pi_z = _read_soc_matrices(self.aims_path, self.n_ham_size)
                        self.mx_lst.extend([h_scal, pi_x, pi_y, pi_z])
                elif self.spinful:
                    ham_up_values, ham_dn_values = _read_ham(
                        self.aims_path, self.n_ham_size, spinful=True, minus_H0=minus_H0
                    )
                    self.mx_lst.extend([ham_up_values, ham_dn_values])
                else:
                    self.mx_lst.append(_read_ham(self.aims_path, self.n_ham_size, spinful=False, minus_H0=minus_H0))
            if self.export_H0:
                if self.spin_orbit:
                    if self.spinful:
                        if minus_H0:
                            ham0_up_values, ham0_dn_values = _read_ham0(self.aims_path, self.n_ham_size, spinful=True)
                        else:
                            ham0_up_values, ham0_dn_values = _read_ham(
                                self.aims_path, self.n_ham_size, spinful=True, minus_H0=False
                            )
                        self.ham0_lst = [ham0_up_values, ham0_dn_values]
                    else:
                        if minus_H0:
                            self.ham0_lst = [_read_ham0(self.aims_path, self.n_ham_size, spinful=False)]
                        else:
                            self.ham0_lst = [_read_ham(self.aims_path, self.n_ham_size, spinful=False, minus_H0=False)]
                elif self.spinful:
                    ham0_up_values, ham0_dn_values = _read_ham0(self.aims_path, self.n_ham_size, spinful=True)
                    self.ham0_lst = [ham0_up_values, ham0_dn_values]
                else:
                    self.ham0_lst = [_read_ham0(self.aims_path, self.n_ham_size, spinful=False)]
        elif self.aims_data_type == 'hdf5':
            if self.spin_orbit:
                raise NotImplementedError("SOC is not yet supported for hdf5 aims_data_type!")
            self.mx_lst.append(_read_ovlp_hdf5(self.aims_path, self.n_ham_size))
            if self.export_H:
                if self.spinful:
                    ham_up_values, ham_dn_values = _read_ham_hdf5(self.aims_path, self.n_ham_size, self.spinful, minus_H0=minus_H0)
                    self.mx_lst.append(ham_up_values)
                    self.mx_lst.append(ham_dn_values)
                else:
                    self.mx_lst.append(_read_ham_hdf5(self.aims_path, self.n_ham_size, self.spinful, minus_H0=minus_H0))
            if self.export_H0:
                if self.spinful:
                    ham0_up_values, ham0_dn_values = _read_ham0_hdf5(self.aims_path, self.n_ham_size, self.spinful)
                    self.ham0_lst = [ham0_up_values, ham0_dn_values]
                else:
                    self.ham0_lst = [_read_ham0_hdf5(self.aims_path, self.n_ham_size, self.spinful)]
        else:
            raise ValueError(f"Unsupported aims_data_type: {self.aims_data_type}!")
        # ------------ transform to deeph data structure ------------
        symm_signs = None
        apply_legacy_soc_sign = False
        if self.spin_orbit:
            if self.export_H:
                if self.spinful:
                    symm_signs = [1, 1, 1, -1, -1, -1]
                    soc_components = (self.mx_lst[3], self.mx_lst[4], self.mx_lst[5])
                else:
                    symm_signs = [1, 1, -1, -1, -1]
                    soc_components = (self.mx_lst[2], self.mx_lst[3], self.mx_lst[4])
                if self.legacy_soc_sign == "auto":
                    apply_legacy_soc_sign = _detect_legacy_soc_sign(
                        self.start_idx_matrix,
                        self.end_idx_matrix,
                        self.col_idx,
                        self.cell_indices,
                        soc_components,
                        self.n_cells,
                        self.n_basis,
                    )
                else:
                    apply_legacy_soc_sign = (self.legacy_soc_sign == "true")
                self.detected_legacy_soc_sign = apply_legacy_soc_sign
            else:
                symm_signs = [1]

        self.atom_pairs, self.chunk_boundaries, self.chunk_shapes, self.entries_lst = _trans_mxs_to_entries(
            self.start_idx_matrix, self.end_idx_matrix, self.col_idx, self.cell_indices,
            self.orbit_quantity_list, self.phase_factor, self.mx_lst, self.n_cells, self.n_basis, self.sub_idx, symm_signs=symm_signs, tolerance=self.tolerance, apply_legacy_soc_sign=apply_legacy_soc_sign
        )
        if self.export_H0:
            _, _, _, self.ham0_entries_lst = _trans_mxs_to_entries(
                self.start_idx_matrix, self.end_idx_matrix, self.col_idx, self.cell_indices,
                self.orbit_quantity_list, self.phase_factor, self.ham0_lst, self.n_cells, self.n_basis, self.sub_idx, tolerance=self.tolerance
            )
        # ------------ spin concatenate if necessary ------------
        if self.spin_orbit:
            if self.export_H:
                if self.spinful:
                    h_up = self.entries_lst[1]
                    h_dn = self.entries_lst[2]
                    p_x = self.entries_lst[3]
                    p_y = self.entries_lst[4]
                    p_z = self.entries_lst[5]
                    self.entries_lst = [self.entries_lst[0]]
                    ham_spin_entries = self._soc_concatenate(h_up, p_x, p_y, p_z, h_dn=h_dn)
                    self.entries_lst.append(ham_spin_entries)
                else:
                    h_s = self.entries_lst[1]
                    p_x = self.entries_lst[2]
                    p_y = self.entries_lst[3]
                    p_z = self.entries_lst[4]
                    self.entries_lst = [self.entries_lst[0]]
                    ham_spin_entries = self._soc_concatenate(h_s, p_x, p_y, p_z)
                    self.entries_lst.append(ham_spin_entries)
            if self.export_H0:
                if self.spinful:
                    ham0_spin_entries = self._spin_concatenate(self.ham0_entries_lst[0], self.ham0_entries_lst[1])
                else:
                    h0_s = self.ham0_entries_lst[0]
                    ham0_spin_entries = self._spin_concatenate(h0_s, h0_s)
                self.ham0_entries_lst = [ham0_spin_entries]
        elif self.spinful:
            if self.export_H:
                ham_up_entries = self.entries_lst[1]
                ham_dn_entries = self.entries_lst[2]
                # Reset entries list to keep only [0] (Overlap)
                self.entries_lst = [self.entries_lst[0]]
                ham_spin_entries = self._spin_concatenate(ham_up_entries, ham_dn_entries)
                self.entries_lst.append(ham_spin_entries)
            if self.export_H0:
                ham0_spin_entries = self._spin_concatenate(self.ham0_entries_lst[0], self.ham0_entries_lst[1])
                self.ham0_entries_lst = [ham0_spin_entries]
        # ------------ parse whether have electric response output file ---------------
        self.with_electric_response = _parse_whether_electric_response(self.aims_path)
        self.with_momentum = _parse_whether_momentum(self.aims_path)
        if self.with_electric_response:
            # H(1) matrices
            self.first_order_matrices = _read_electric_response(self.aims_path, self.n_ham_size)
            _, self.electric_res_chunk_boundaries, self.electric_res_chunk_shapes, self.electric_response_entries = \
            _trans_electric_response_to_entries(self.start_idx_matrix, self.end_idx_matrix, self.col_idx, self.cell_indices,
            self.orbit_quantity_list, self.phase_factor, self.first_order_matrices, self.n_cells, self.n_basis, self.sub_idx)
        if self.with_momentum:
            # momentum matrices
            self.n_ham_size_nosymm, self.n_cells_nosymm, self.n_basis_nosymm, self.cell_indices_nosymm, \
            self.start_idx_matrix_nosymm, self.end_idx_matrix_nosymm, self.col_idx_nosymm = \
                _read_mx_indices(self.aims_path, symm=False)
            self.momentum_matrices = _read_momentum_matrix_nosymm(self.aims_path, self.n_ham_size_nosymm)
            self.atom_pairs_nosymm, self.momentum_chunk_boundaries_nosymm, self.momentum_chunk_shapes_nosymm, self.momentum_entries = \
            _trans_electric_response_to_entries(self.start_idx_matrix_nosymm, self.end_idx_matrix_nosymm, self.col_idx_nosymm, self.cell_indices_nosymm,
            self.orbit_quantity_list, self.phase_factor, self.momentum_matrices, self.n_cells_nosymm, self.n_basis_nosymm, self.sub_idx, symm=False)
        # ------------ fermi energy from aims.out ------------
        self.fermi_level = 0.00000
            # check if file exists
        if (self.aims_path / FILES_LOG).is_file():
            self.fermi_level = _read_fermi(self.aims_path)
            return 0
        else:
            return -1

    def dump_data(self):
        # ------------ make deeph data dir ------------
        self.deeph_path.mkdir(parents=True, exist_ok=True)
        # ------------ dump POSCAR ------------
        self._dump_poscar()
        # ------------ dump info.json ------------
        self._dump_info_json()
        # ------------ dump overlap.h5 ------------
        self._dump_S()
        # ------------ dump hamiltonian.h5 ------------
        if self.export_H:
            self._dump_H()
        if self.export_H0:
            self._dump_H0()
        # ------------ dump electric_response.h5 ------
        self._dump_electric_response()

    def _spin_concatenate(self, up_entries, dn_entries):

        entries_lst = []
        for idx_pair, _chunk_shape in enumerate(self.chunk_shapes):
            n_rows, n_cols = _chunk_shape
            # Extract up/down blocks (flattened)
            start = self.chunk_boundaries[idx_pair]
            end = self.chunk_boundaries[idx_pair+1]
            block_up_flat = up_entries[start:end]
            block_dn_flat = dn_entries[start:end]

            # Reshape to 2D
            block_up = block_up_flat.reshape(n_rows, n_cols)
            block_dn = block_dn_flat.reshape(n_rows, n_cols)

            # Create 2x2 spinor block
            #   [ UU  UD ]
            #   [ DU  DD ]
            # For collinear: UD=0, DU=0
            block_spin = np.zeros((2*n_rows, 2*n_cols), dtype=np.complex128)
            block_spin[0:n_rows, 0:n_cols] = block_up
            block_spin[n_rows:, n_cols:] = block_dn

            entries_lst.append(block_spin.flatten())

        return np.concatenate(entries_lst)

    def _soc_concatenate(self, h_scal, p_x, p_y, p_z, h_dn=None):
        entries_lst = []
        for idx_pair, _chunk_shape in enumerate(self.chunk_shapes):
            n_rows, n_cols = _chunk_shape
            start = self.chunk_boundaries[idx_pair]
            end = self.chunk_boundaries[idx_pair+1]

            b_h = h_scal[start:end].reshape(n_rows, n_cols)
            b_px = p_x[start:end].reshape(n_rows, n_cols)
            b_py = p_y[start:end].reshape(n_rows, n_cols)
            b_pz = p_z[start:end].reshape(n_rows, n_cols)

            H_up_up = b_h - 1j * b_pz
            H_dn_dn = b_h + 1j * b_pz
            if h_dn is not None:
                b_h_dn = h_dn[start:end].reshape(n_rows, n_cols)
                H_dn_dn = b_h_dn + 1j * b_pz
            H_up_dn = -1j * b_px - b_py
            H_dn_up = -1j * b_px + b_py

            block_spin = np.zeros((2*n_rows, 2*n_cols), dtype=np.complex128)
            block_spin[0:n_rows, 0:n_cols] = H_up_up
            block_spin[n_rows:, n_cols:] = H_dn_dn
            block_spin[0:n_rows, n_cols:] = H_up_dn
            block_spin[n_rows:, 0:n_cols] = H_dn_up

            entries_lst.append(block_spin.flatten())

        return np.concatenate(entries_lst)

    def _dump_poscar(self):
        file_path = self.deeph_path / DEEPX_POSCAR_FILENAME
        
        poscar = [
            "POSCAR generated by DeepH-dock \n",
            "1.0\n",
            '  ' + ' '.join(map(str, self.lat[0])) + '\n',
            '  ' + ' '.join(map(str, self.lat[1])) + '\n',
            '  ' + ' '.join(map(str, self.lat[2])) + '\n',
            ' '.join(self.atom_elem_dict.keys()) + '\n',
            ' '.join(map(str, self.atom_elem_dict.values())) + '\n',
            "Cartesian\n",
        ] + [
            '  ' + ' '.join([f"{x:.16f}" for x in self.site_positions[i]]) + '\n'
            for i in range(self.natom)
        ]
        with open(file_path, 'w') as fwp:
            fwp.writelines(poscar)

    def _dump_info_json(self):
        file_path = self.deeph_path / DEEPX_INFO_FILENAME
        info_json = {
            "atoms_quantity": int(self.natom),
            "occupation": int(self.total_occ_num),
            "orbits_quantity": int(self.n_basis),
            "orthogonal_basis": False,
            "spinful": bool(self.spinful or self.spin_orbit),
            "spin_orbit": bool(self.spin_orbit),
            "fermi_energy_eV": self.fermi_level,
            "elements_orbital_map": self.elem_orb_map,
        }
        with open(file_path, 'w') as fwj:
            json.dump(info_json, fwj)

    def _dump_S(self):
        file_path = self.deeph_path / DEEPX_OVERLAP_FILENAME
        with h5py.File(file_path, 'w') as fwh:
            fwh.create_dataset(
                'atom_pairs', data=self.atom_pairs, dtype='i4'
            )
            fwh.create_dataset(
                'chunk_boundaries', data=self.chunk_boundaries, dtype='i4'
            )
            fwh.create_dataset(
                'chunk_shapes', data=self.chunk_shapes, dtype='i4'
            )
            fwh.create_dataset(
                'entries', data=self.entries_lst[0]
            )
    
    def _dump_H(self):
        file_path = self.deeph_path / "soc-hamiltonian.h5"
        # spinful: 4x entries (2N x 2N matrix), so boundaries * 4, shapes * 2
        boundary_factor = 4 if (self.spinful or self.spin_orbit) else 1
        shape_factor = 2 if (self.spinful or self.spin_orbit) else 1
        
        with h5py.File(file_path, 'w') as fwh:
            fwh.create_dataset(
                'atom_pairs', data=self.atom_pairs, dtype='i4'
            )
            fwh.create_dataset(
                'chunk_boundaries', data=self.chunk_boundaries * boundary_factor, dtype='i4'
            )
            fwh.create_dataset(
                'chunk_shapes', data=self.chunk_shapes * shape_factor, dtype='i4'
            )
            fwh.create_dataset(
                'entries', data=self.entries_lst[1]
            )

    def _dump_H0(self):
        file_path = self.deeph_path / "hamiltonian.h5"
        # spinful: 4x entries (2N x 2N matrix), so boundaries * 4, shapes * 2
        boundary_factor = 4 if (self.spinful or self.spin_orbit) else 1
        shape_factor = 2 if (self.spinful or self.spin_orbit) else 1
        
        with h5py.File(file_path, 'w') as fwh:
            fwh.create_dataset(
                'atom_pairs', data=self.atom_pairs, dtype='i4'
            )
            fwh.create_dataset(
                'chunk_boundaries', data=self.chunk_boundaries * boundary_factor, dtype='i4'
            )
            fwh.create_dataset(
                'chunk_shapes', data=self.chunk_shapes * shape_factor, dtype='i4'
            )
            fwh.create_dataset(
                'entries', data=self.ham0_entries_lst[0]
            )

    def _dump_electric_response(self):
        if self.with_electric_response:
            # dump H(1)
            file_path = self.deeph_path / DEEPX_ELECTRIC_RESPONSE_FILENAME
            with h5py.File(file_path, 'w') as fwh:
                fwh.create_dataset(
                    'atom_pairs', data=self.atom_pairs, dtype='i4'
                )
                fwh.create_dataset(
                    'chunk_boundaries', data=self.electric_res_chunk_boundaries, dtype='i4'
                )
                fwh.create_dataset(
                    'chunk_shapes', data=self.electric_res_chunk_shapes, dtype='i4'
                )
                fwh.create_dataset(
                    'entries', data=self.electric_response_entries
                )
        
        if self.with_momentum:
            # dump momentum matrix
            file_path = self.deeph_path / DEEPX_MOMENTUM_FILENAME
            with h5py.File(file_path, 'w') as fwh:
                fwh.create_dataset(
                    'atom_pairs', data=self.atom_pairs_nosymm, dtype='i4'
                )
                fwh.create_dataset(
                    'chunk_boundaries', data=self.momentum_chunk_boundaries_nosymm, dtype='i4'
                )
                fwh.create_dataset(
                    'chunk_shapes', data=self.momentum_chunk_shapes_nosymm, dtype='i4'
                )
                fwh.create_dataset(
                    'entries', data=self.momentum_entries
                )

    # DONE: parallel HDF5 support case aims_save_type='hdf5'
    # TODO: density matrix, real-space grid V, etc
    # DONE: only dump S by setting sc_iter_limit = 0
    # TODO: support non-collinear spin and SOC cases
    

