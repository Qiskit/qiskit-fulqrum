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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "groups.hpp"
#include "keys.hpp"

namespace fq::full_strs
{

/**
 * Shared keys (strings with 1 or 2 changed orbitals) for one same-spin group class.
 *
 * Only keys shared by >=2 strings are stored. A cell pairs one key with one opposite-spin
 * string; each key's cells are padded to a multiple of 64.
 */
struct KeyTable
{
    std::vector<std::int32_t> string_start{0};
    std::vector<std::int32_t> strings; // Ascending string ids of each key.
    // Packed changed orbitals: bits 0-7 = first, bits 8-14 = second (0 for singles),
    // bit 15 = parity sign (1 if odd electron count below the changed orbital(s)).
    std::vector<std::uint16_t> orbitals;
    std::vector<std::uint32_t> word_start{0}; // Bitmap words before each string, modulo 2^32.
    std::vector<std::int64_t> cell_start{0};
    std::vector<std::int64_t> num_words; // Bitmap words of the strings of each key.
    std::vector<std::int64_t> num_dets; // Determinants that hold a string of each key.
};

/** Per-string bitmap metadata indexing paired opposite-spin string ids. */
struct StringBitmap
{
    std::vector<std::int64_t> word_start{0};
    std::vector<std::int64_t> num_bits; // One past the largest set bit of each string.
    std::vector<std::int64_t> num_dets;
};

/** The strings of one spin, in id order. */
struct StringList
{
    const Word* strings;
    std::int64_t num_strings;
    const std::int64_t* num_dets; // Determinants that hold each string.
    const std::int64_t* num_bits; // One past the largest id of the other spin paired with it.
};

/**
 * Spin bitmaps and key tables used by the GPU to find connected determinant groups.
 *
 * Determinants are ordered by (alpha_id, beta_id). Populate with add_dets(), then call finish().
 */
template <std::size_t W>
class BitmapIndex
{
public:
    static_assert(kWordBits * W <= 128,
                  "changed_orbitals packs the second orbital in 7 bits (max 128 orbitals)");
    static constexpr std::size_t kAlphaWordParts = 3;

    std::int64_t num_rows = 0;
    StringBitmap alpha_bitmap;
    StringBitmap beta_bitmap;
    std::vector<std::uint32_t> alpha_words; // Low bits, high bits, determinants before the word.
    std::vector<std::uint64_t> beta_words;
    std::array<KeyTable, 4> tables; // In the order of the four same-spin group classes.
    std::vector<std::int32_t> beta_keys; // The single keys of each beta string; -1 if unshared.
    int keys_per_beta = 0;
    GroupKinds kinds;

    /** A negative kind selects the default kind of that spin. */
    BitmapIndex(const StringList& alpha,
                const StringList& beta,
                const int num_orbitals,
                int alpha_kind,
                int beta_kind)
    {
        if(num_orbitals > 128)
        {
            throw std::invalid_argument("The bitmap index supports at most 128 orbitals");
        }
        num_rows =
            std::accumulate(alpha.num_dets, alpha.num_dets + alpha.num_strings, std::int64_t(0));
        if(num_rows > std::numeric_limits<std::int32_t>::max())
        {
            throw std::overflow_error("The bitmap index supports fewer than 2^31 determinants");
        }
        if(alpha_kind < 0)
        {
            alpha_kind = default_kind(num_orbitals, sector_popcount<W>(alpha.strings));
        }
        if(beta_kind < 0)
        {
            beta_kind = default_kind(num_orbitals, sector_popcount<W>(beta.strings));
        }

        kinds = {alpha_kind, beta_kind};

        allocate_words(alpha, alpha_bitmap, alpha_words, kAlphaWordParts);
        allocate_words(beta, beta_bitmap, beta_words, 1);
        build_table(alpha, num_orbitals, alpha_kind, 1, alpha_bitmap, tables[kAlphaSingle]);
        build_table(alpha, num_orbitals, alpha_kind, 2, alpha_bitmap, tables[kAlphaDouble]);
        build_table(beta, num_orbitals, beta_kind, 1, beta_bitmap, tables[kBetaSingle], &beta_keys);
        build_table(beta, num_orbitals, beta_kind, 2, beta_bitmap, tables[kBetaDouble]);
        keys_per_beta =
            static_cast<int>(beta_keys.size() / static_cast<std::size_t>(beta.num_strings));
    }

    /** Adds determinants, each with its alpha id in the high half and its beta id in the low. */
    void add_dets(const std::uint64_t* dets, const std::int64_t count)
    {
#pragma omp parallel for schedule(static)
        for(std::int64_t k = 0; k < count; k++)
        {
            const std::size_t alpha = static_cast<std::size_t>(dets[k] >> 32);
            const std::size_t beta = static_cast<std::size_t>(dets[k] & 0xFFFFFFFFULL);
            const std::size_t alpha_word =
                static_cast<std::size_t>(alpha_bitmap.word_start[alpha]) + beta / kWordBits;
            const std::size_t beta_word =
                static_cast<std::size_t>(beta_bitmap.word_start[beta]) + alpha / kWordBits;
            std::uint32_t& alpha_part =
                alpha_words[alpha_word * kAlphaWordParts + beta % kWordBits / 32];
            std::uint64_t& beta_part = beta_words[beta_word];
#pragma omp atomic
            alpha_part |= std::uint32_t(1) << (beta % 32);
#pragma omp atomic
            beta_part |= std::uint64_t(1) << (alpha % kWordBits);
        }
    }

    /** Computes per-word prefix row offsets in alpha_words and verifies total count. */
    void finish()
    {
        std::uint32_t row = 0;
        for(std::size_t k = 0; k < alpha_words.size(); k += kAlphaWordParts)
        {
            alpha_words[k + 2] = row;
            row += static_cast<std::uint32_t>(__builtin_popcount(alpha_words[k]) +
                                              __builtin_popcount(alpha_words[k + 1]));
        }
        if(row != num_rows)
        {
            throw std::logic_error("The bitmap index holds " + std::to_string(row) + " of " +
                                   std::to_string(num_rows) + " determinants");
        }
    }

private:
    template <typename Part>
    static void allocate_words(const StringList& list,
                               StringBitmap& bitmap,
                               std::vector<Part>& words,
                               const std::size_t parts)
    {
        bitmap.num_dets.assign(list.num_dets, list.num_dets + list.num_strings);
        bitmap.num_bits.assign(list.num_bits, list.num_bits + list.num_strings);
        bitmap.word_start.resize(bitmap.num_bits.size() + 1);
        for(std::size_t id = 0; id < bitmap.num_bits.size(); id++)
        {
            bitmap.word_start[id + 1] =
                bitmap.word_start[id] + (bitmap.num_bits[id] + kWordBits - 1) / kWordBits;
        }
        words.assign(static_cast<std::size_t>(bitmap.word_start.back()) * parts, 0);
    }

    static std::uint16_t
    changed_orbitals(const std::array<Word, W>& key, const int first, const int second)
    {
        const bool odd = between_parity<W>(key.data(), -1, first) !=
                         (second >= 0 && between_parity<W>(key.data(), -1, second));
        return static_cast<std::uint16_t>(first | std::max(second, 0) << 8 | int(odd) << 15);
    }

    struct KeyEntry
    {
        std::array<Word, W> key;
        std::int32_t string;
        std::uint16_t slot; // The position among the keys of the string.
        std::uint16_t orbitals;
    };

    static void build_table(const StringList& list,
                            const int num_orbitals,
                            const int kind,
                            const int num_changed,
                            const StringBitmap& bitmap,
                            KeyTable& table,
                            std::vector<std::int32_t>* keys_of_string = nullptr)
    {
        const std::size_t num_strings = static_cast<std::size_t>(list.num_strings);
        std::size_t keys_per_string = 0;
        for_each_key<W>(
            list.strings, num_orbitals, kind, num_changed, [&](const std::array<Word, W>&) {
                keys_per_string++;
            });
        if(keys_per_string == 0)
        {
            return;
        }
        if(num_strings > std::numeric_limits<std::int32_t>::max() / keys_per_string)
        {
            throw std::overflow_error(
                "The determinants have too many strings for the bitmap index");
        }

        std::vector<KeyEntry> entries(num_strings * keys_per_string);
#pragma omp parallel for schedule(static)
        for(std::size_t id = 0; id < num_strings; id++)
        {
            std::size_t slot = 0;
            for_each_changed_key<W>(
                list.strings + id * W,
                num_orbitals,
                kind,
                num_changed,
                [&](const std::array<Word, W>& key, const int first, const int second) {
                    entries[id * keys_per_string + slot] = {key,
                                                            static_cast<std::int32_t>(id),
                                                            static_cast<std::uint16_t>(slot),
                                                            changed_orbitals(key, first, second)};
                    slot++;
                });
        }
        parallel_sort(entries, [](const KeyEntry& a, const KeyEntry& b) {
            return a.key != b.key ? key_less(a.key, b.key) : a.string < b.string;
        });

        if(keys_of_string != nullptr)
        {
            keys_of_string->assign(entries.size(), -1);
        }
        for(std::size_t first = 0, last = 0; first < entries.size(); first = last)
        {
            while(last < entries.size() && entries[last].key == entries[first].key)
            {
                last++;
            }
            if(last - first < 2)
            {
                continue;
            }

            const std::int32_t key = static_cast<std::int32_t>(table.num_words.size());
            std::int64_t num_words = 0;
            std::int64_t num_bits = 0;
            std::int64_t num_dets = 0;
            for(std::size_t k = first; k < last; k++)
            {
                const std::size_t id = static_cast<std::size_t>(entries[k].string);
                num_words += bitmap.word_start[id + 1] - bitmap.word_start[id];
                num_bits = std::max(num_bits, bitmap.num_bits[id]);
                num_dets += bitmap.num_dets[id];
                table.strings.push_back(entries[k].string);
                table.word_start.push_back(
                    table.word_start.back() +
                    static_cast<std::uint32_t>(bitmap.word_start[id + 1] - bitmap.word_start[id]));
                table.orbitals.push_back(entries[k].orbitals);
                if(keys_of_string != nullptr)
                {
                    (*keys_of_string)[id * keys_per_string + entries[k].slot] = key;
                }
            }
            table.string_start.push_back(static_cast<std::int32_t>(table.strings.size()));
            table.cell_start.push_back(table.cell_start.back() +
                                       (num_bits + kWordBits - 1) / kWordBits * kWordBits);
            table.num_words.push_back(num_words);
            table.num_dets.push_back(num_dets);
        }
    }
};

} // namespace fq::full_strs
