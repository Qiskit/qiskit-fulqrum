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
#include <cstddef>
#include <cstdint>

#include "coefficients.hpp"
#include "keys.hpp"

namespace fq::full_strs
{

enum ParentKind : int
{
    kIntersection = 0,
    kUnion = 1
};

struct ParentKinds
{
    int alpha = kIntersection;
    int beta = kIntersection;
};

inline int default_kind(const int num_orbitals, const int num_electrons)
{
    return num_orbitals - num_electrons < num_electrons ? kUnion : kIntersection;
}

template <std::size_t W, typename Visit>
inline void for_each_changed_parent(const Word* string,
                                    const int num_orbitals,
                                    const int kind,
                                    const int num_changed,
                                    Visit&& visit)
{
    int orbitals[64 * W];
    int count = 0;
    for(int orbital = 0; orbital < num_orbitals; orbital++)
    {
        if(has_orbital<W>(string, orbital) == (kind == kIntersection))
        {
            orbitals[count++] = orbital;
        }
    }
    std::array<Word, W> parent;
    std::copy_n(string, W, parent.data());
    for(int i = 0; i < count; i++)
    {
        parent[static_cast<std::size_t>(orbitals[i] / kWordBits)] ^= Word(1)
                                                                     << (orbitals[i] % kWordBits);
        if(num_changed == 1)
        {
            visit(parent, orbitals[i], -1);
        }
        else
        {
            for(int j = i + 1; j < count; j++)
            {
                parent[static_cast<std::size_t>(orbitals[j] / kWordBits)] ^=
                    Word(1) << (orbitals[j] % kWordBits);
                visit(parent, orbitals[i], orbitals[j]);
                parent[static_cast<std::size_t>(orbitals[j] / kWordBits)] ^=
                    Word(1) << (orbitals[j] % kWordBits);
            }
        }
        parent[static_cast<std::size_t>(orbitals[i] / kWordBits)] ^= Word(1)
                                                                     << (orbitals[i] % kWordBits);
    }
}

template <std::size_t W, typename Visit>
inline void for_each_parent(const Word* string,
                            const int num_orbitals,
                            const int kind,
                            const int num_changed,
                            Visit&& visit)
{
    for_each_changed_parent<W>(
        string, num_orbitals, kind, num_changed, [&](const std::array<Word, W>& parent, int, int) {
            visit(parent);
        });
}

template <std::size_t K>
inline bool parent_less(const std::array<Word, K>& a, const std::array<Word, K>& b)
{
    for(std::size_t word = K; word-- > 0;)
    {
        if(a[word] != b[word])
        {
            return a[word] < b[word];
        }
    }
    return false;
}

} // namespace fq::full_strs
