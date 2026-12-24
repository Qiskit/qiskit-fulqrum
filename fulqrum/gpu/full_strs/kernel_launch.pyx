# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# distutils: language = c++
# cython: language_level=3


from libc.stdint cimport int32_t, int64_t, uint16_t, uint32_t, uint64_t, uintptr_t
from libc.string cimport memset

from ..cuda_runtime import check_cuda_runtime

check_cuda_runtime()


cdef extern from "../kernels/full_strs/params.hpp":
    cdef struct FsKeys:
        const uint64_t* keys
        const uint64_t* halo_keys
        int64_t num_rows
        int32_t num_orbitals
        int32_t key_words

    cdef struct FsVectors:
        const double* x
        double* y
        const double* diagonal
        int64_t num_rows

    cdef struct FsDiagonalLines:
        const double* x
        double* y
        const uint64_t* const* alpha_lines
        const uint64_t* alpha_strings
        const uint64_t* beta_strings
        const double* alpha_energy
        const double* beta_energy
        const double* pair
        int64_t num_lines
        int32_t num_orbitals
        int32_t string_words

    cdef struct FsCliques:
        const uint32_t* members
        const int32_t* offsets
        double* partials
        double* y
        int64_t first_clique
        int64_t num_cliques
        int32_t cls
        int32_t bucket
        uint32_t output_begin
        uint32_t output_end
        uint32_t source_begin
        uint32_t source_end

    cdef struct FsRdm:
        double* gamma_alpha
        double* gamma_beta
        double* same_alpha
        double* same_beta
        double* other_alpha
        double* other_beta
        double* canonical_alpha
        double* canonical_beta
        double* mixed
        int32_t num_orbitals
        int32_t half

    cdef struct FsMember:
        int32_t row
        uint32_t orbitals

    cdef struct FsParentBatch:
        const uint64_t* const* alpha_lines
        const int64_t* beta_start
        const uint64_t* beta_words
        const int32_t* string_start
        const int32_t* strings
        const uint16_t* orbitals
        const uint32_t* word_start
        const int64_t* cell_start
        const int32_t* beta_string_start
        const int32_t* beta_strings
        const uint16_t* beta_orbitals
        const int32_t* beta_parents
        int32_t* word_parent
        int32_t* block_string
        uint64_t* seen
        uint64_t* shared
        int32_t* first_shared
        int32_t* cell_dets
        uint16_t* dets
        void* masks
        int32_t* found
        int32_t* found_size
        int32_t* cliques
        void* scan_scratch
        int32_t* offsets
        FsMember* members
        int32_t* counters
        uint64_t* parent_cliques
        uint64_t* parent_members
        uint64_t* parent_pairs
        uint64_t scan_scratch_bytes
        int64_t first_parent
        int64_t num_parents
        int64_t num_cells
        int64_t num_words
        int64_t max_shared
        int64_t num_cliques
        const double* x_remote
        double* y_remote
        int64_t split_row
        int32_t cls
        int32_t parents_per_beta
        int32_t mask_bits
        int32_t wide_orbitals
        int32_t write_warp

    cdef struct FsPairTables:
        const double* singles
        const double* doubles
        const double* mixed
        int64_t doubles_beta_offset
        const uint64_t* alpha_strings
        const uint64_t* beta_strings
        uint64_t alpha_reference[2]
        uint64_t beta_reference[2]
        int64_t opposite_offset
        int32_t num_orbitals
        int32_t num_pairs
        int32_t string_words

    cdef enum FsParamStruct:
        kFsKeys
        kFsVectors
        kFsCliques
        kFsRdm
        kFsParentBatch
        kFsPairTables
        kFsDiagonalLines
        kFsParamStructCount


cdef extern from "src/clique_class.hpp" namespace "fq::full_strs":
    cdef enum CliqueClass:
        kAlphaSingle
        kAlphaDouble
        kBetaSingle
        kBetaDouble
        kMixed
        kNumClasses


cdef extern from "../kernels/full_strs/launch.hpp":
    int fs_launch_diagonal(const FsVectors* vectors, void* stream) nogil
    int fs_launch_diagonal_lines(const FsDiagonalLines* lines, void* stream) nogil
    int fs_launch_string_energies(const uint64_t* strings, int64_t num_strings, int num_words, int shift,
                                  int num_orbitals, const double* single, const double* pair, double constant,
                                  double* out, void* stream) nogil
    int fs_find_cliques(const FsParentBatch* batch, void* stream) nogil
    int fs_write_cliques(const FsParentBatch* batch, void* stream) nogil
    int fs_write_members(const FsParentBatch* batch, void* stream) nogil
    int fs_multiply_cliques(const FsParentBatch* batch, const FsPairTables* tables, const int32_t* bucket_sizes,
                           const double* x, double* y, void* stream) nogil
    size_t fs_clique_offsets_scratch_bytes(int64_t num_cliques)
    int fs_launch_rdm_cliques(const FsKeys* keys, const FsCliques* cliques, const FsRdm* out, const double* x,
                             void* stream) nogil
    int fs_launch_pair_occupation(const FsKeys* keys, const double* x, double* occupation, int sectors,
                                  int num_orbitals, void* stream) nogil
    size_t fs_param_struct_size(int which)
    size_t fs_pair_tables_abi()
    size_t fs_mask_size(int mask_bits)
    const char* fs_error_name(int status)


CLASS_IDS = {
    "ALPHA_SINGLE": kAlphaSingle,
    "ALPHA_DOUBLE": kAlphaDouble,
    "BETA_SINGLE": kBetaSingle,
    "BETA_DOUBLE": kBetaDouble,
    "MIXED": kMixed,
}
MASK_BYTES = {bits: fs_mask_size(bits) for bits in (32, 64, 128)}


def _check_struct_sizes():

    sizes = {
        kFsKeys: sizeof(FsKeys),
        kFsVectors: sizeof(FsVectors),
        kFsCliques: sizeof(FsCliques),
        kFsRdm: sizeof(FsRdm),
        kFsParentBatch: sizeof(FsParentBatch),
        kFsPairTables: sizeof(FsPairTables),
        kFsDiagonalLines: sizeof(FsDiagonalLines),
    }
    for which, size in sizes.items():
        if fs_param_struct_size(which) != size:
            raise RuntimeError(
                f"full-string kernel parameter struct {which} has {fs_param_struct_size(which)} bytes in "
                f"libfull_strs_cuda.so but {size} bytes here; rebuild the GPU module"
            )


_check_struct_sizes()

cdef FsPairTables _layout_probe
if fs_pair_tables_abi() != <size_t>(<char*>&_layout_probe.doubles_beta_offset - <char*>&_layout_probe):
    raise RuntimeError(
        "libfull_strs_cuda.so reads the pair tables with another layout than this module; rebuild the GPU module"
    )


def _launch_error(str what, int status):

    return RuntimeError(f"{what} failed: {fs_error_name(status).decode()} ({status})")


def launch_diagonal(uintptr_t x, uintptr_t y, uintptr_t diagonal, int64_t num_rows, uintptr_t stream=0):


    cdef FsVectors vectors
    memset(&vectors, 0, sizeof(vectors))
    vectors.x = <const double*>x
    vectors.y = <double*>y
    vectors.diagonal = <const double*>diagonal
    vectors.num_rows = num_rows
    cdef int status
    with nogil:
        status = fs_launch_diagonal(&vectors, <void*>stream)
    if status != 0:
        raise _launch_error("full-string diagonal launch", status)


def launch_string_energies(uintptr_t strings, int64_t num_strings, int num_words, int shift, int num_orbitals,
                           uintptr_t single, uintptr_t pair, double constant, uintptr_t out, uintptr_t stream=0):
    """Write the energy of each string of one spin to ``out``; ``shift`` is 0 for alpha and the orbital count for beta."""

    cdef int status
    with nogil:
        status = fs_launch_string_energies(<const uint64_t*>strings, num_strings, num_words, shift, num_orbitals,
                                           <const double*>single, <const double*>pair, constant, <double*>out,
                                           <void*>stream)
    if status != 0:
        raise _launch_error("full-string energy launch", status)


def launch_diagonal_lines(uintptr_t x, uintptr_t y, uintptr_t alpha_lines, uintptr_t alpha_strings,
                          uintptr_t beta_strings, uintptr_t alpha_energy, uintptr_t beta_energy, uintptr_t pair,
                          int64_t num_lines, int num_orbitals, int string_words, uintptr_t stream=0):
    """Set ``y = diag * x`` over the alpha-line layout from the energies of the strings and the pair energies."""

    cdef FsDiagonalLines lines
    memset(&lines, 0, sizeof(lines))
    lines.x = <const double*>x
    lines.y = <double*>y
    lines.alpha_lines = <const uint64_t* const*>alpha_lines
    lines.alpha_strings = <const uint64_t*>alpha_strings
    lines.beta_strings = <const uint64_t*>beta_strings
    lines.alpha_energy = <const double*>alpha_energy
    lines.beta_energy = <const double*>beta_energy
    lines.pair = <const double*>pair
    lines.num_lines = num_lines
    lines.num_orbitals = num_orbitals
    lines.string_words = string_words
    cdef int status
    with nogil:
        status = fs_launch_diagonal_lines(&lines, <void*>stream)
    if status != 0:
        raise _launch_error("full-string diagonal lines launch", status)


def clique_offsets_scratch_bytes(int64_t num_cliques):

    return fs_clique_offsets_scratch_bytes(num_cliques)


cdef FsParentBatch _parent_batch(dict values) except *:
    """Return the ``FsParentBatch`` with the given fields; pointers are integer addresses."""
    cdef FsParentBatch out
    memset(&out, 0, sizeof(out))
    out.alpha_lines = <const uint64_t* const*><uintptr_t>values["alpha_lines"]
    out.beta_start = <const int64_t*><uintptr_t>values["beta_start"]
    out.beta_words = <const uint64_t*><uintptr_t>values["beta_words"]
    out.string_start = <const int32_t*><uintptr_t>values["string_start"]
    out.strings = <const int32_t*><uintptr_t>values["strings"]
    out.orbitals = <const uint16_t*><uintptr_t>values["orbitals"]
    out.word_start = <const uint32_t*><uintptr_t>values["word_start"]
    out.cell_start = <const int64_t*><uintptr_t>values["cell_start"]
    out.beta_string_start = <const int32_t*><uintptr_t>values["beta_string_start"]
    out.beta_strings = <const int32_t*><uintptr_t>values["beta_strings"]
    out.beta_orbitals = <const uint16_t*><uintptr_t>values["beta_orbitals"]
    out.beta_parents = <const int32_t*><uintptr_t>values["beta_parents"]
    out.word_parent = <int32_t*><uintptr_t>values["word_parent"]
    out.block_string = <int32_t*><uintptr_t>values["block_string"]
    out.seen = <uint64_t*><uintptr_t>values.get("seen", 0)
    out.shared = <uint64_t*><uintptr_t>values.get("shared", 0)
    out.first_shared = <int32_t*><uintptr_t>values.get("first_shared", 0)
    out.cell_dets = <int32_t*><uintptr_t>values.get("cell_dets", 0)
    out.dets = <uint16_t*><uintptr_t>values.get("dets", 0)
    out.masks = <void*><uintptr_t>values.get("masks", 0)
    out.found = <int32_t*><uintptr_t>values.get("found", 0)
    out.found_size = <int32_t*><uintptr_t>values.get("found_size", 0)
    out.cliques = <int32_t*><uintptr_t>values.get("cliques", 0)
    out.scan_scratch = <void*><uintptr_t>values["scan_scratch"]
    out.offsets = <int32_t*><uintptr_t>values.get("offsets", 0)
    out.members = <FsMember*><uintptr_t>values.get("members", 0)
    out.counters = <int32_t*><uintptr_t>values["counters"]
    out.parent_cliques = <uint64_t*><uintptr_t>values.get("parent_cliques", 0)
    out.parent_members = <uint64_t*><uintptr_t>values.get("parent_members", 0)
    out.parent_pairs = <uint64_t*><uintptr_t>values.get("parent_pairs", 0)
    out.scan_scratch_bytes = values["scan_scratch_bytes"]
    out.first_parent = values["first_parent"]
    out.num_parents = values["num_parents"]
    out.num_cells = values["num_cells"]
    out.num_words = values["num_words"]
    out.max_shared = values["max_shared"]
    out.num_cliques = values["num_cliques"]
    out.x_remote = NULL
    out.y_remote = NULL
    out.split_row = 0x7FFFFFFFFFFFFFFF
    out.cls = values["cls"]
    out.parents_per_beta = values["parents_per_beta"]
    out.mask_bits = values["mask_bits"]
    if out.cls == kMixed and fs_mask_size(out.mask_bits) == 0:
        raise ValueError(f"mask_bits {out.mask_bits} is not 32, 64 or 128")
    out.wide_orbitals = values["wide_orbitals"]
    out.write_warp = values.get("write_warp", 0)
    return out


def launch_find_cliques(dict batch, uintptr_t stream):
    """Find the cliques of a batch of parents; see ``fs_find_cliques``."""
    cdef FsParentBatch parent_batch = _parent_batch(batch)
    cdef int status
    with nogil:
        status = fs_find_cliques(&parent_batch, <void*>stream)
    if status != 0:
        raise _launch_error("full-string clique search", status)


def launch_write_cliques(dict batch, uintptr_t stream):
    """Write the cliques that ``launch_find_cliques`` found; see ``fs_write_cliques``."""
    cdef FsParentBatch parent_batch = _parent_batch(batch)
    cdef int status
    with nogil:
        status = fs_write_cliques(&parent_batch, <void*>stream)
    if status != 0:
        raise _launch_error("full-string clique members", status)


def launch_write_members(dict batch, uintptr_t stream):
    """Write the members of the cliques of ``launch_write_cliques`` again, with the kernel ``write_warp`` selects."""
    cdef FsParentBatch parent_batch = _parent_batch(batch)
    cdef int status
    with nogil:
        status = fs_write_members(&parent_batch, <void*>stream)
    if status != 0:
        raise _launch_error("full-string clique members", status)


def launch_multiply_cliques(dict batch, dict tables, const int32_t[::1] bucket_sizes, uintptr_t x, uintptr_t y,
                           uintptr_t stream, uintptr_t x_remote=0, uintptr_t y_remote=0,
                           int64_t split_row=0x7FFFFFFFFFFFFFFF):
    """Add the products of the cliques that ``launch_write_cliques`` wrote; see ``fs_multiply_cliques``.

    Rows from ``split_row`` on address ``x_remote`` and ``y_remote`` at the row minus ``split_row``.
    """
    cdef FsParentBatch parent_batch = _parent_batch(batch)
    parent_batch.x_remote = <const double*>x_remote
    parent_batch.y_remote = <double*>y_remote
    parent_batch.split_row = split_row
    cdef FsPairTables pair_tables
    pair_tables.singles = <const double*><uintptr_t>tables["singles"]
    pair_tables.doubles = <const double*><uintptr_t>tables["doubles"]
    pair_tables.mixed = <const double*><uintptr_t>tables["mixed"]
    pair_tables.doubles_beta_offset = tables["doubles_beta_offset"]
    pair_tables.alpha_strings = <const uint64_t*><uintptr_t>tables["alpha_strings"]
    pair_tables.beta_strings = <const uint64_t*><uintptr_t>tables["beta_strings"]
    pair_tables.opposite_offset = tables["opposite_offset"]
    pair_tables.num_orbitals = tables["num_orbitals"]
    pair_tables.num_pairs = tables["num_pairs"]
    pair_tables.string_words = tables["string_words"]
    for k in range(2):
        pair_tables.alpha_reference[k] = tables["alpha_reference"][k]
        pair_tables.beta_reference[k] = tables["beta_reference"][k]
    cdef int status
    with nogil:
        status = fs_multiply_cliques(&parent_batch, &pair_tables, &bucket_sizes[0], <const double*>x, <double*>y,
                                    <void*>stream)
    if status != 0:
        raise _launch_error("full-string clique products", status)


def launch_rdm_cliques(uintptr_t keys, uintptr_t halo_keys, int64_t num_rows, int num_orbitals, uintptr_t members,
                      uintptr_t offsets, int64_t first_clique, int64_t num_cliques, int cls, tuple ranges, uintptr_t x,
                      dict rdm, uintptr_t stream=0, int bucket=-1, int half=0, int key_words=1):


    if not -1 <= bucket <= 6:
        raise ValueError(f"bucket must be in -1 to 6; got {bucket}")
    if half not in (0, 1, 2):
        raise ValueError(f"half must be 0, 1 or 2; got {half}")
    cdef FsKeys key_struct
    memset(&key_struct, 0, sizeof(key_struct))
    key_struct.keys = <const uint64_t*>keys
    key_struct.halo_keys = <const uint64_t*>halo_keys
    key_struct.num_rows = num_rows
    key_struct.num_orbitals = num_orbitals
    key_struct.key_words = key_words
    cdef FsCliques clique_struct
    memset(&clique_struct, 0, sizeof(clique_struct))
    clique_struct.members = <const uint32_t*>members
    clique_struct.offsets = <const int32_t*>offsets
    clique_struct.first_clique = first_clique
    clique_struct.num_cliques = num_cliques
    clique_struct.cls = cls
    clique_struct.bucket = bucket
    clique_struct.output_begin = ranges[0]
    clique_struct.output_end = ranges[1]
    clique_struct.source_begin = ranges[2]
    clique_struct.source_end = ranges[3]
    cdef FsRdm out
    memset(&out, 0, sizeof(out))
    out.gamma_alpha = <double*><uintptr_t>rdm["gamma_alpha"]
    out.gamma_beta = <double*><uintptr_t>rdm["gamma_beta"]
    out.same_alpha = <double*><uintptr_t>rdm["same_alpha"]
    out.same_beta = <double*><uintptr_t>rdm["same_beta"]
    out.other_alpha = <double*><uintptr_t>rdm["other_alpha"]
    out.other_beta = <double*><uintptr_t>rdm["other_beta"]
    out.canonical_alpha = <double*><uintptr_t>rdm["canonical_alpha"]
    out.canonical_beta = <double*><uintptr_t>rdm["canonical_beta"]
    out.mixed = <double*><uintptr_t>rdm["mixed"]
    out.num_orbitals = num_orbitals
    out.half = half
    cdef int status
    with nogil:
        status = fs_launch_rdm_cliques(&key_struct, &clique_struct, &out, <const double*>x, <void*>stream)
    if status != 0:
        raise _launch_error("full-string RDM clique launch", status)


def launch_pair_occupation(uintptr_t keys, int64_t num_rows, uintptr_t x, uintptr_t occupation, int sectors,
                           int num_orbitals, uintptr_t stream=0, int key_words=1):


    if sectors not in (0, 1, 2):
        raise ValueError(f"sectors must be 0, 1 or 2; got {sectors}")
    cdef FsKeys key_struct
    memset(&key_struct, 0, sizeof(key_struct))
    key_struct.keys = <const uint64_t*>keys
    key_struct.num_rows = num_rows
    key_struct.num_orbitals = num_orbitals
    key_struct.key_words = key_words
    cdef int status
    with nogil:
        status = fs_launch_pair_occupation(&key_struct, <const double*>x, <double*>occupation, sectors, num_orbitals,
                                           <void*>stream)
    if status != 0:
        raise _launch_error("full-string pair occupation launch", status)
