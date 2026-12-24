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
#include <limits>
#include <stdexcept>
#include <vector>

#include "keys.hpp"

namespace fq::full_strs
{

/** A hash table of strings, each with an id. */
template <std::size_t W>
class StringTable
{
public:
    using String = std::array<Word, W>;

    explicit StringTable(const std::size_t max_strings = 512)
    {
        std::size_t size = 1024;
        while(size < 2 * max_strings)
        {
            size *= 2;
        }
        slots.resize(size);
    }

    void add(const String& string, const std::int32_t id)
    {
        if(2 * num_strings >= slots.size())
        {
            grow();
        }
        Slot& slot = slots[find(string)];
        if(slot.id < 0)
        {
            slot = {string, id};
            num_strings++;
        }
    }

    /** Returns the id of a string, or -1 if the table does not hold it. */
    std::int32_t id(const String& string) const
    {
        return slots[find(string)].id;
    }

    std::vector<String> strings() const
    {
        std::vector<String> out;
        out.reserve(num_strings);
        for(const Slot& slot : slots)
        {
            if(slot.id >= 0)
            {
                out.push_back(slot.string);
            }
        }
        return out;
    }

private:
    struct Slot
    {
        String string{};
        std::int32_t id = -1; // Negative in an empty slot.
    };

    std::vector<Slot> slots;
    std::size_t num_strings = 0;

    std::size_t find(const String& string) const
    {
        Word hash = 0;
        for(const Word word : string)
        {
            hash = (hash ^ word) * 0x9E3779B97F4A7C15ULL;
            hash ^= hash >> 32;
        }
        std::size_t k = static_cast<std::size_t>(hash) & (slots.size() - 1);
        while(slots[k].id >= 0 && slots[k].string != string)
        {
            k = (k + 1) & (slots.size() - 1);
        }
        return k;
    }

    void grow()
    {
        std::vector<Slot> old(2 * slots.size());
        old.swap(slots);
        for(const Slot& slot : old)
        {
            if(slot.id >= 0)
            {
                slots[find(slot.string)] = slot;
            }
        }
    }
};

template <std::size_t W>
inline std::array<Word, W> key_string(const Word* keys, const std::int64_t row, const int spin)
{
    std::array<Word, W> out;
    const std::size_t first =
        (2 * static_cast<std::size_t>(row) + static_cast<std::size_t>(spin)) * W;
    std::copy_n(keys + first, W, out.begin());
    return out;
}

/** Returns the different strings of one spin (0 is alpha, 1 is beta) in ascending order. */
template <std::size_t W>
inline std::vector<std::array<Word, W>>
unique_strings(const Word* keys, const std::int64_t num_rows, const int spin)
{
    std::vector<std::array<Word, W>> out;
#pragma omp parallel
    {
        StringTable<W> table;
#pragma omp for schedule(static) nowait
        for(std::int64_t row = 0; row < num_rows; row++)
        {
            table.add(key_string<W>(keys, row, spin), 0);
        }
        const std::vector<std::array<Word, W>> found = table.strings();
#pragma omp critical(full_strs_unique_strings)
        out.insert(out.end(), found.begin(), found.end());
    }
    parallel_sort(out, [](const auto& a, const auto& b) {
        return compare_sector<W>(a.data(), b.data()) < 0;
    });
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/** Finds the position of one spin string of each key in a list of different strings. */
template <std::size_t W>
inline void string_ids(const Word* strings,
                       const std::int64_t num_strings,
                       const Word* keys,
                       const std::int64_t num_rows,
                       const int spin,
                       std::int64_t* ids)
{
    if(num_strings > std::numeric_limits<std::int32_t>::max())
    {
        throw std::overflow_error("The determinants have too many strings");
    }
    StringTable<W> table(static_cast<std::size_t>(num_strings));
    for(std::int64_t k = 0; k < num_strings; k++)
    {
        std::array<Word, W> string;
        std::copy_n(strings + static_cast<std::size_t>(k) * W, W, string.begin());
        table.add(string, static_cast<std::int32_t>(k));
    }

    bool found = true;
#pragma omp parallel for schedule(static) reduction(&& : found)
    for(std::int64_t row = 0; row < num_rows; row++)
    {
        ids[row] = table.id(key_string<W>(keys, row, spin));
        found = found && ids[row] >= 0;
    }
    if(!found)
    {
        throw std::invalid_argument("A key has a string that is not in the list");
    }
}

} // namespace fq::full_strs
