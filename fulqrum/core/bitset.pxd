# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
# cython: c_string_type=unicode, c_string_encoding=UTF-8
from libcpp.string cimport string
from libcpp.vector cimport vector
from libcpp cimport bool
from .constants cimport width_t

cdef extern from "src/dynamic_bitset.hpp":

    cdef cppclass DynamicBitset[T]:
        DynamicBitset()
        DynamicBitset(width_t)
        DynamicBitset(width_t, width_t)
        DynamicBitset(string, width_t, width_t)

        vector[T] m_bits

        bint operator==(const DynamicBitset&, const DynamicBitset&)
        bint operator!=(const DynamicBitset&, const DynamicBitset&)
        bint operator[](width_t)
        bint operator<(const DynamicBitset&, const DynamicBitset&)
        bint operator>(const DynamicBitset&, const DynamicBitset&)

        void resize(width_t)
        void set(width_t)
        void reset(width_t)
        void flip(width_t)
        width_t find_first()
        width_t find_next(width_t)
        void clear()

        width_t size()
        width_t num_blocks()
        bint test(width_t)
        bint empty()
        bint all()
        bint any()
        bint none()
        width_t count()
        void push_back(bool)

    # Need to specify type here instead of T
    cdef void to_string(DynamicBitset[size_t]&, string&)

# typedef the kind we want which is always size_t
ctypedef DynamicBitset[size_t] bitset_t



cdef class Bitset:
    cdef bitset_t bits
