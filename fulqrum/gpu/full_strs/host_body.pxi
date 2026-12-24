from cpython.ref cimport Py_INCREF
from libc.stdint cimport int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.string cimport memcpy
from libcpp.memory cimport unique_ptr
from libcpp.vector cimport vector

import numpy as np
cimport numpy as cnp

from ...core.qubit_operator cimport QubitOperator, QubitOperator_t

cnp.import_array()


cdef extern from "src/key_width.hpp":
    int FQ_W


KEY_WORDS = FQ_W
ROW_WORDS = 2 * FQ_W


cdef extern from "src/clique_class.hpp" namespace "fq::full_strs":
    cdef enum CliqueClass:
        kAlphaSingle
        kAlphaDouble
        kBetaSingle
        kBetaDouble
        kMixed
        kNumClasses


CLASS_IDS = {
    "ALPHA_SINGLE": kAlphaSingle,
    "ALPHA_DOUBLE": kAlphaDouble,
    "BETA_SINGLE": kBetaSingle,
    "BETA_DOUBLE": kBetaDouble,
    "MIXED": kMixed,
}


cdef extern from "src/host.hpp":
    cdef cppclass CppKinds "fq::full_strs::ParentKinds":
        int alpha
        int beta

    cdef cppclass CppTables "fq::full_strs::CoefficientTables<FQ_W, double>":
        int num_orbitals
        int64_t num_pairs
        int64_t num_quads
        uint64_t reference[4]
        vector[double] single_value
        vector[double] single_delta
        vector[double] single_reference
        vector[double] double_value
        vector[double] mixed_value

    cdef cppclass CppParentTable "fq::full_strs::ParentTable":
        vector[int32_t] string_start
        vector[int32_t] strings
        vector[uint16_t] orbitals
        vector[uint32_t] word_start
        vector[int64_t] cell_start
        vector[int64_t] num_words
        vector[int64_t] num_dets

    cdef cppclass CppStringBitmap "fq::full_strs::StringBitmap":
        vector[int64_t] word_start

    cdef cppclass CppStringList "fq::full_strs::StringList":
        const uint64_t* strings
        int64_t num_strings
        const int64_t* num_dets
        const int64_t* num_bits

    cdef cppclass CppBitmapIndex "fq::full_strs::BitmapIndex<FQ_W>":
        CppBitmapIndex(const CppStringList& alpha, const CppStringList& beta, int num_orbitals,
                       int alpha_kind, int beta_kind, bint with_bitmaps, int class_mask,
                       int64_t build_bytes) except + nogil
        void add_dets(const uint64_t* dets, int64_t count) except + nogil
        void finish() except + nogil
        int64_t num_rows
        CppStringBitmap alpha_bitmap
        CppStringBitmap beta_bitmap
        vector[int64_t] alpha_line_start
        vector[uint64_t] alpha_words
        vector[uint64_t] beta_words
        CppParentTable* tables
        vector[int32_t] beta_parents
        int parents_per_beta
        CppKinds kinds
        int built
        int64_t num_ranges(int cls)
        int64_t largest_range(int cls)

    cdef cppclass CppValues "fq::full_strs::OperatorValues<FQ_W, double>":
        CppValues(const QubitOperator_t& op, const uint64_t* keys, int64_t num_rows,
                  const uint64_t* reference) except + nogil
        CppTables tables
        vector[double] diagonal
        vector[double] energies
        double table_element(const uint64_t* out, const uint64_t* source) nogil
        double term_element(const uint64_t* out, const uint64_t* source) nogil

    cdef cppclass CppString "std::array<uint64_t, FQ_W>":
        pass

    vector[CppString] cpp_unique_strings "fq::full_strs::unique_strings<FQ_W>"(
        const uint64_t* keys, int64_t num_rows, int spin) except + nogil
    void cpp_string_ids "fq::full_strs::string_ids<FQ_W>"(
        const uint64_t* strings, int64_t num_strings, const uint64_t* keys, int64_t num_rows, int spin,
        int64_t* ids) except + nogil


CLASSES = ("alpha_single", "alpha_double", "beta_single", "beta_double", "mixed")
KINDS = ("intersection", "union")


cdef cnp.ndarray owned_view(object owner, void* data, cnp.npy_intp count, int typenum):


    cdef cnp.npy_intp dims[1]
    dims[0] = count
    cdef cnp.ndarray out = cnp.PyArray_SimpleNewFromData(1, dims, typenum, data)
    Py_INCREF(owner)
    cnp.PyArray_SetBaseObject(out, owner)
    cnp.PyArray_CLEARFLAGS(out, cnp.NPY_ARRAY_WRITEABLE)
    return out


cdef cnp.ndarray key_array(object keys):


    cdef cnp.ndarray out = np.ascontiguousarray(keys, dtype=np.uint64)
    if out.ndim != 2 or out.shape[1] != ROW_WORDS:
        raise ValueError(
            f"keys must have shape (n, {ROW_WORDS}) ({KEY_WORDS} alpha words, then {KEY_WORDS} beta words); "
            f"got {np.shape(out)}")
    return out


def unique_strings(keys, int spin):
    """Return the different alpha (``spin`` 0) or beta (1) strings, ascending, as uint64 ``(n, W)``."""
    if spin not in (0, 1):
        raise ValueError(f"spin must be 0 or 1, got {spin}")
    cdef cnp.ndarray rows = key_array(keys)
    cdef const uint64_t* data = <const uint64_t*>cnp.PyArray_DATA(rows)
    cdef int64_t num_rows = rows.shape[0]
    cdef vector[CppString] found
    with nogil:
        found = cpp_unique_strings(data, num_rows, spin)
    cdef cnp.ndarray out = np.empty((found.size(), KEY_WORDS), dtype=np.uint64)
    if found.size():
        memcpy(cnp.PyArray_DATA(out), found.data(), out.nbytes)
    return out


def string_ids(strings, keys, int spin):
    """Return the position in ``strings`` of the alpha (``spin`` 0) or beta (1) string of each key."""
    if spin not in (0, 1):
        raise ValueError(f"spin must be 0 or 1, got {spin}")
    cdef cnp.ndarray rows = key_array(keys)
    cdef cnp.ndarray listed = np.ascontiguousarray(strings, dtype=np.uint64).reshape(-1, KEY_WORDS)
    cdef cnp.ndarray out = np.empty(rows.shape[0], dtype=np.int64)
    cdef const uint64_t* string_data = <const uint64_t*>cnp.PyArray_DATA(listed)
    cdef const uint64_t* data = <const uint64_t*>cnp.PyArray_DATA(rows)
    cdef int64_t* ids = <int64_t*>cnp.PyArray_DATA(out)
    cdef int64_t num_strings = listed.shape[0]
    cdef int64_t num_rows = rows.shape[0]
    with nogil:
        cpp_string_ids(string_data, num_strings, data, num_rows, spin, ids)
    return out


cdef CppStringList string_list(tuple arrays):
    """Return a view of NumPy arrays, which must outlive it."""
    strings, num_dets, num_bits = arrays
    cdef cnp.ndarray[uint64_t, ndim=2, mode="c"] words = strings
    cdef cnp.ndarray[int64_t, ndim=1, mode="c"] dets = num_dets
    cdef cnp.ndarray[int64_t, ndim=1, mode="c"] bits = num_bits
    cdef CppStringList out
    if words.shape[1] != KEY_WORDS or not words.shape[0] == dets.shape[0] == bits.shape[0] > 0:
        raise ValueError("strings, num_dets and num_bits must have one row for each string")
    out.strings = <const uint64_t*>cnp.PyArray_DATA(words)
    out.num_strings = words.shape[0]
    out.num_dets = <const int64_t*>cnp.PyArray_DATA(dets)
    out.num_bits = <const int64_t*>cnp.PyArray_DATA(bits)
    return out


cdef class BitmapIndex:
    """A determinant list as bitmaps and parent tables.

    Each spin is a tuple of NumPy arrays in string id order: the strings as uint64 ``(n, W)``, the
    int64 number of determinants of each string, and one past the largest id of the other spin
    paired with each string. Call ``add_dets`` with all determinants, then ``finish``. With
    ``bitmaps=False`` only the parent tables exist, and ``add_dets`` raises an error. ``classes`` names the
    same-spin clique classes (0 to 3) whose parent tables are built, all four if None; ``parent_views`` raises
    ``IndexError`` for a class that was not built. ``build_bytes`` above zero builds each table in ranges of
    parent values that take about that many bytes of host memory; zero builds each table at once.
    """

    cdef unique_ptr[CppBitmapIndex] index

    def __cinit__(self, alpha, beta, int num_orbitals, alpha_kind=None, beta_kind=None, bint bitmaps=True,
                  classes=None, int64_t build_bytes=0):
        cdef CppStringList a = string_list(alpha)
        cdef CppStringList b = string_list(beta)
        cdef int kind_a = -1 if alpha_kind is None else KINDS.index(alpha_kind)
        cdef int kind_b = -1 if beta_kind is None else KINDS.index(beta_kind)
        cdef int mask = 15
        if classes is not None:
            mask = 0
            for cls in classes:
                if not 0 <= int(cls) < 4:
                    raise IndexError(f"class {int(cls)} has no parent table")
                mask |= 1 << int(cls)
            if mask == 0:
                raise ValueError("classes must name at least one clique class")
        with nogil:
            self.index.reset(new CppBitmapIndex(a, b, num_orbitals, kind_a, kind_b, bitmaps, mask, build_bytes))

    def add_dets(self, const uint64_t[::1] dets):
        """Add determinants, each with its alpha id in the high 32 bits and its beta id in the low."""
        cdef int64_t count = dets.shape[0]
        if count:
            with nogil:
                self.index.get().add_dets(&dets[0], count)

    def finish(self):
        """Number the determinants."""
        with nogil:
            self.index.get().finish()

    @property
    def num_rows(self):
        """The number of determinants."""
        return self.index.get().num_rows

    @property
    def built_classes(self):
        """The same-spin clique classes whose parent tables were built."""
        cdef int mask = self.index.get().built
        return tuple(cls for cls in range(4) if (mask >> cls) & 1)

    @property
    def build_ranges(self):
        """For each built class, the (parent ranges, entries of the largest range) of its table build."""
        cdef int mask = self.index.get().built
        return {
            cls: (self.index.get().num_ranges(cls), self.index.get().largest_range(cls))
            for cls in range(4)
            if (mask >> cls) & 1
        }

    @property
    def parents_per_beta(self):
        """The number of single-change parents of each beta string."""
        return self.index.get().parents_per_beta

    @property
    def kinds(self):
        """The kinds of the alpha and the beta parents."""
        return (KINDS[self.index.get().kinds.alpha], KINDS[self.index.get().kinds.beta])

    def bitmap_views(self):
        """Return the bitmaps and the parents of the beta strings as NumPy views."""
        cdef CppBitmapIndex* c = self.index.get()
        return {
            "alpha_start": owned_view(self, c.alpha_line_start.data(), c.alpha_line_start.size(), cnp.NPY_INT64),
            "alpha_words": owned_view(self, c.alpha_words.data(), c.alpha_words.size(), cnp.NPY_UINT64),
            "beta_start": owned_view(self, c.beta_bitmap.word_start.data(), c.beta_bitmap.word_start.size(), cnp.NPY_INT64),
            "beta_words": owned_view(self, c.beta_words.data(), c.beta_words.size(), cnp.NPY_UINT64),
            "beta_parents": owned_view(self, c.beta_parents.data(), c.beta_parents.size(), cnp.NPY_INT32),
        }

    def parent_views(self, int cls):
        """Return the parent table of same-spin clique class ``cls`` as NumPy views."""
        if not 0 <= cls < 4:
            raise IndexError(f"class {cls} has no parent table")
        if not (self.index.get().built >> cls) & 1:
            raise IndexError(f"the parent table of class {cls} was not built")
        cdef CppParentTable* t = &self.index.get().tables[cls]
        return {
            "string_start": owned_view(self, t.string_start.data(), t.string_start.size(), cnp.NPY_INT32),
            "strings": owned_view(self, t.strings.data(), t.strings.size(), cnp.NPY_INT32),
            "orbitals": owned_view(self, t.orbitals.data(), t.orbitals.size(), cnp.NPY_UINT16),
            "word_start": owned_view(self, t.word_start.data(), t.word_start.size(), cnp.NPY_UINT32),
            "cell_start": owned_view(self, t.cell_start.data(), t.cell_start.size(), cnp.NPY_INT64),
            "num_words": owned_view(self, t.num_words.data(), t.num_words.size(), cnp.NPY_INT64),
            "num_dets": owned_view(self, t.num_dets.data(), t.num_dets.size(), cnp.NPY_INT64),
        }


cdef dict rank_table_views(object owner, CppTables* t):
    return {
        "single_value": owned_view(owner, t.single_value.data(), t.single_value.size(), cnp.NPY_FLOAT64),
        "single_delta": owned_view(owner, t.single_delta.data(), t.single_delta.size(), cnp.NPY_FLOAT64),
        "single_reference": owned_view(owner, t.single_reference.data(), t.single_reference.size(), cnp.NPY_FLOAT64),
        "double_value": owned_view(owner, t.double_value.data(), t.double_value.size(), cnp.NPY_FLOAT64),
        "mixed_value": owned_view(owner, t.mixed_value.data(), t.mixed_value.size(), cnp.NPY_FLOAT64),
        "reference": tuple(int(t.reference[k]) for k in range(ROW_WORDS)),
        "num_pairs": t.num_pairs,
        "num_quads": t.num_quads,
        "num_orbitals": t.num_orbitals,
    }


cdef class OperatorValues:
    """The coefficient tables, and the diagonal of keys in any order.

    ``reference`` holds the words of an alpha string, then a beta string. They set the electron
    counts and the reference string of the tables.
    """

    cdef unique_ptr[CppValues] values

    def __cinit__(self, QubitOperator operator, keys, reference):
        cdef cnp.ndarray rows = key_array(keys)
        cdef cnp.ndarray ref = np.ascontiguousarray(reference, dtype=np.uint64).reshape(ROW_WORDS)
        cdef const uint64_t* data = <const uint64_t*>cnp.PyArray_DATA(rows)
        cdef const uint64_t* ref_data = <const uint64_t*>cnp.PyArray_DATA(ref)
        cdef int64_t num_rows = rows.shape[0]
        with nogil:
            self.values.reset(new CppValues(operator.oper, data, num_rows, ref_data))

    def diagonal_view(self):
        cdef vector[double]* values = &self.values.get().diagonal
        return owned_view(self, values.data(), values.size(), cnp.NPY_FLOAT64)

    def energy_tables(self):
        """Return the diagonal as energies: the constant, the count of terms on more than two orbitals, the 2n
        single energies, then the (2n)^2 pair energies."""
        cdef vector[double]* values = &self.values.get().energies
        return owned_view(self, values.data(), values.size(), cnp.NPY_FLOAT64)

    def table_views(self):
        return rank_table_views(self, &self.values.get().tables)

    def table_elements(self, out_keys, source_keys):
        """Return the matrix elements between rows of ``out_keys`` and rows of ``source_keys``, from the tables."""
        return self._elements(out_keys, source_keys, True)

    def term_elements(self, out_keys, source_keys):
        """Return the same elements from the operator terms alone, with no table lookup."""
        return self._elements(out_keys, source_keys, False)

    cdef _elements(self, out_keys, source_keys, bint from_tables):

        cdef cnp.ndarray outs = key_array(out_keys)
        cdef cnp.ndarray sources = key_array(source_keys)
        if outs.shape[0] != sources.shape[0]:
            raise ValueError("out_keys and source_keys must have the same number of rows")
        cdef int64_t count = outs.shape[0]
        values = np.empty(count, dtype=np.float64)
        cdef double[::1] view = values
        cdef const uint64_t* out_data = <const uint64_t*>cnp.PyArray_DATA(outs)
        cdef const uint64_t* source_data = <const uint64_t*>cnp.PyArray_DATA(sources)
        cdef int64_t k
        cdef int64_t row_words = ROW_WORDS
        cdef CppValues* host = self.values.get()
        with nogil:
            for k in range(count):
                if from_tables:
                    view[k] = host.table_element(out_data + row_words * k, source_data + row_words * k)
                else:
                    view[k] = host.term_element(out_data + row_words * k, source_data + row_words * k)
        return values
