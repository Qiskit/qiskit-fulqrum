/**
 * This code is a part of Fulqrum.
 *
 * (C) Copyright IBM 2026.
 *
 * This code is licensed under the Apache License, Version 2.0. You may
 * obtain a copy of this license in the LICENSE.txt file in the root directory
 * of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
 *
 * Any modifications or derivative works of this code must retain this
 * copyright notice, and modified files need to carry a notice indicating
 * that they have been altered from the originals.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "coefficients.hpp"
#include "keys.hpp"

namespace fq::full_strs
{

/** The coefficient tables, and the diagonal of keys in any order. */
template <std::size_t W, typename T>
class OperatorValues
{
public:
    OperatorTerms<W> terms;
    CoefficientTables<W, T> tables;
    std::vector<T> diagonal;
    std::vector<T> energies; // DiagonalEnergies::flat of the operator.

    /** The reference is an alpha string, then a beta string. */
    OperatorValues(const QubitOperator& op,
                   const Word* keys,
                   const std::int64_t num_rows,
                   const Word* reference)
    {
        orbitals_for_width(op.width, kWordBits * static_cast<int>(W));
        terms = split_operator<W>(op, std::is_same_v<T, double>);
        TableSpec<W> spec;
        spec.num_alpha = sector_popcount<W>(reference);
        spec.num_beta = sector_popcount<W>(reference + W);
        std::copy_n(reference, 2 * W, spec.reference.data());
        tables = build_coefficients<W, T>(terms, spec);
        diagonal = diagonal_values<W, T>(terms, keys, num_rows);
        energies = DiagonalEnergies<W, T>(terms).flat();
    }

    /** The matrix element from the coefficient tables. */
    T table_element(const Word* out, const Word* source) const
    {
        return tables.element(out, source);
    }

    /** The matrix element from the operator terms alone: the group of the flips, then its value on the source. */
    T term_element(const Word* out, const Word* source) const
    {
        std::array<Word, 2 * W> flips;
        for(std::size_t word = 0; word < 2 * W; word++)
        {
            flips[word] = out[word] ^ source[word];
        }
        const auto [cls, index] = classify_flips<W>(flips.data(), terms.num_orbitals);
        if(cls < 0)
        {
            return T(0);
        }
        const std::int64_t g = terms.find_group(cls, index);

        return g < 0 ? T(0) : terms.template group_value<T>(g, source);
    }
};

} // namespace fq::full_strs
