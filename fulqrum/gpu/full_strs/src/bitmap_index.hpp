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
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "keys.hpp"
#include "parents.hpp"

namespace fq::full_strs
{

/**
 * The strings that share each parent of one clique class.
 *
 * A parent is a string with one or two changed orbitals. The table holds the parents that at least two
 * strings share. A cell is one parent paired with one string of the other spin. The cells of a parent
 * fill whole 64-bit words.
 */
struct ParentTable
{
    std::vector<std::int32_t> string_start{0};
    std::vector<std::int32_t> strings; // Ascending string ids of each parent.
    // The changed orbitals of each string, in bits 0-7 and 8-14. Bit 15 is set if the parent has an
    // odd total of electrons below the orbitals.
    std::vector<std::uint16_t> orbitals;
    std::vector<std::uint32_t> word_start{0}; // Bitmap words before each string, modulo 2^32.
    std::vector<std::int64_t> cell_start{0};
    std::vector<std::int64_t> num_words; // Bitmap words of the strings of each parent.
    std::vector<std::int64_t> num_dets; // Determinants that hold a string of each parent.
};

/** The occupied positions of each string in a bitmap over the string ids of the other spin. */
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
 * The determinant list as bitmaps and parent tables, from which the GPU finds all cliques.
 *
 * Determinants are in order of alpha id, then beta id. Call add_dets() until it has received every
 * determinant, then finish().
 */
template <std::size_t W>
class BitmapIndex
{
public:
    // An alpha string holds its words in spans of 64 bytes: the number of determinants of the string before
    // the span in the low half of a 64-bit value, then seven 64-bit words of bits. A string starts on a span
    // boundary, and its last span is padded with zero words.
    static constexpr std::size_t kSpanWords = 7;
    static constexpr std::size_t kSpanParts = 8;

    std::int64_t num_rows = 0;
    StringBitmap alpha_bitmap;
    StringBitmap beta_bitmap;
    std::vector<std::int64_t> alpha_line_start{0}; // 64-bit values before each alpha string in alpha_words.
    std::vector<std::uint64_t> alpha_words; // The spans of all alpha strings.
    std::vector<std::uint64_t> beta_words;
    std::array<ParentTable, 4> tables; // In the order of the four same-spin clique classes.
    std::vector<std::int32_t>
        beta_parents; // The single parents of each beta string; -1 if unshared.
    int parents_per_beta = 0;
    ParentKinds kinds;
    int built = 15; // Bit c is set if the parent table of clique class c was built.
    // For each class, the number of parent ranges of its build and the entries of the largest range.
    std::array<std::array<std::int64_t, 2>, 4> build_ranges{};

    std::int64_t num_ranges(const int cls) const { return build_ranges[cls][0]; }

    std::int64_t largest_range(const int cls) const { return build_ranges[cls][1]; }

    /**
     * A negative kind selects the default kind of that spin. Without bitmaps only the parent tables are built.
     * Only the tables of the classes set in class_mask are built; the others stay empty.
     * A positive build_bytes builds each table in ranges of parent values, so that the entries of one range
     * take about that many bytes with the sort buffer; zero or less builds each table at once.
     */
    BitmapIndex(const StringList& alpha,
                const StringList& beta,
                const int num_orbitals,
                int alpha_kind,
                int beta_kind,
                const bool with_bitmaps = true,
                const int class_mask = 15,
                const std::int64_t build_bytes = 0)
    {
        if(alpha.num_strings <= 0 || beta.num_strings <= 0)
        {
            throw std::invalid_argument("The bitmap index needs at least one string of each spin");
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

        allocate_words(alpha, alpha_bitmap);
        allocate_words(beta, beta_bitmap);
        alpha_line_start.resize(alpha_bitmap.num_bits.size() + 1);
        for(std::size_t id = 0; id < alpha_bitmap.num_bits.size(); id++)
        {
            const std::int64_t words = alpha_bitmap.word_start[id + 1] - alpha_bitmap.word_start[id];
            alpha_line_start[id + 1] =
                alpha_line_start[id] +
                std::int64_t(kSpanParts) *
                    ((words + std::int64_t(kSpanWords) - 1) / std::int64_t(kSpanWords));
        }
        if(with_bitmaps)
        {
            alpha_words.assign(static_cast<std::size_t>(alpha_line_start.back()), 0);
            beta_words.assign(static_cast<std::size_t>(beta_bitmap.word_start.back()), 0);
        }
        if(class_mask <= 0 || class_mask > 15)
        {
            throw std::invalid_argument("The class mask must select at least one of the four classes");
        }
        built = class_mask;
        if((class_mask >> kAlphaSingle) & 1)
        {
            build_table(
                alpha,
                num_orbitals,
                alpha_kind,
                1,
                alpha_bitmap,
                tables[kAlphaSingle],
                build_bytes,
                build_ranges[kAlphaSingle]);
        }
        if((class_mask >> kAlphaDouble) & 1)
        {
            build_table(
                alpha,
                num_orbitals,
                alpha_kind,
                2,
                alpha_bitmap,
                tables[kAlphaDouble],
                build_bytes,
                build_ranges[kAlphaDouble]);
        }
        if((class_mask >> kBetaSingle) & 1)
        {
            build_table(beta,
                        num_orbitals,
                        beta_kind,
                        1,
                        beta_bitmap,
                        tables[kBetaSingle],
                        build_bytes,
                        build_ranges[kBetaSingle],
                        &beta_parents);
        }
        if((class_mask >> kBetaDouble) & 1)
        {
            build_table(
                beta,
                num_orbitals,
                beta_kind,
                2,
                beta_bitmap,
                tables[kBetaDouble],
                build_bytes,
                build_ranges[kBetaDouble]);
        }
        parents_per_beta =
            static_cast<int>(beta_parents.size() / static_cast<std::size_t>(beta.num_strings));
    }

    /** Adds determinants, each with its alpha id in the high half and its beta id in the low. */
    void add_dets(const std::uint64_t* dets, const std::int64_t count)
    {
        if(alpha_words.empty() && count > 0)
        {
            throw std::logic_error("The bitmap index was built without bitmaps");
        }
#pragma omp parallel for schedule(static)
        for(std::int64_t k = 0; k < count; k++)
        {
            const std::size_t alpha = static_cast<std::size_t>(dets[k] >> 32);
            const std::size_t beta = static_cast<std::size_t>(dets[k] & 0xFFFFFFFFULL);
            const std::size_t line_word = beta / kWordBits;
            const std::size_t beta_word =
                static_cast<std::size_t>(beta_bitmap.word_start[beta]) + alpha / kWordBits;
            std::uint64_t& alpha_part =
                alpha_words[static_cast<std::size_t>(alpha_line_start[alpha]) +
                            line_word / kSpanWords * kSpanParts + 1 + line_word % kSpanWords];
            std::uint64_t& beta_part = beta_words[beta_word];
#pragma omp atomic
            alpha_part |= std::uint64_t(1) << (beta % kWordBits);
#pragma omp atomic
            beta_part |= std::uint64_t(1) << (alpha % kWordBits);
        }
    }

    /** Numbers the determinants. */
    void finish()
    {
        std::uint32_t row = 0;
        for(std::size_t id = 0; id + 1 < alpha_line_start.size(); id++)
        {
            const std::size_t line = static_cast<std::size_t>(alpha_line_start[id]);
            const std::size_t end = static_cast<std::size_t>(alpha_line_start[id + 1]);
            for(std::size_t span = line; span < end; span += kSpanParts)
            {
                alpha_words[span] = row;
                for(std::size_t word = span + 1; word < span + kSpanParts; word++)
                {
                    row += static_cast<std::uint32_t>(__builtin_popcountll(alpha_words[word]));
                }
            }
        }
        if(row != num_rows)
        {
            throw std::logic_error("The bitmap index holds " + std::to_string(row) + " of " +
                                   std::to_string(num_rows) + " determinants");
        }
    }

private:
    static void allocate_words(const StringList& list, StringBitmap& bitmap)
    {
        bitmap.num_dets.assign(list.num_dets, list.num_dets + list.num_strings);
        bitmap.num_bits.assign(list.num_bits, list.num_bits + list.num_strings);
        bitmap.word_start.resize(bitmap.num_bits.size() + 1);
        for(std::size_t id = 0; id < bitmap.num_bits.size(); id++)
        {
            bitmap.word_start[id + 1] =
                bitmap.word_start[id] + (bitmap.num_bits[id] + kWordBits - 1) / kWordBits;
        }
    }

    static std::uint16_t
    changed_orbitals(const std::array<Word, W>& parent, const int first, const int second)
    {
        const bool odd = between_parity<W>(parent.data(), -1, first) !=
                         (second >= 0 && between_parity<W>(parent.data(), -1, second));
        return static_cast<std::uint16_t>(first | std::max(second, 0) << 8 | int(odd) << 15);
    }

    struct ParentEntry
    {
        std::array<Word, W> parent;
        std::int32_t string;
        std::uint16_t slot; // The position among the parents of the string.
        std::uint16_t orbitals;
    };

    using Parent = std::array<Word, W>;

    static constexpr std::size_t kBuildBlocks = 256;
    static constexpr std::size_t kSplitterBuckets = 4096;
    static constexpr std::size_t kSampleParents = 65536;
    static constexpr std::size_t kMostPerParent = 32768; // The refinement needs a parent to hold fewer strings.

    static std::size_t block_first(const std::size_t num_strings, const std::size_t block)
    {
        return num_strings * block / kBuildBlocks;
    }

    static std::size_t bucket_of(const std::vector<Parent>& splitters, const Parent& parent)
    {
        return static_cast<std::size_t>(
            std::upper_bound(splitters.begin(),
                             splitters.end(),
                             parent,
                             [](const Parent& value, const Parent& splitter) {
                                 return parent_less(value, splitter);
                             }) -
            splitters.begin());
    }

    /** Counts the parents of every (block of strings, bucket) pair; the result is indexed block * buckets + bucket. */
    static std::vector<std::int64_t> count_buckets(const StringList& list,
                                                   const int num_orbitals,
                                                   const int kind,
                                                   const int num_changed,
                                                   const std::vector<Parent>& splitters)
    {
        const std::size_t num_strings = static_cast<std::size_t>(list.num_strings);
        const std::size_t num_buckets = splitters.size() + 1;
        std::vector<std::int64_t> counts(kBuildBlocks * num_buckets, 0);
#pragma omp parallel for schedule(static)
        for(std::size_t block = 0; block < kBuildBlocks; block++)
        {
            std::int64_t* row = counts.data() + block * num_buckets;
            for(std::size_t id = block_first(num_strings, block);
                id < block_first(num_strings, block + 1);
                id++)
            {
                for_each_changed_parent<W>(
                    list.strings + id * W,
                    num_orbitals,
                    kind,
                    num_changed,
                    [&](const Parent& parent, const int, const int) {
                        row[bucket_of(splitters, parent)]++;
                    });
            }
        }
        return counts;
    }

    /** Returns the parents of every `stride`-th string, sorted. */
    static std::vector<Parent> sample_parents(const StringList& list,
                                              const int num_orbitals,
                                              const int kind,
                                              const int num_changed,
                                              const std::size_t parents_per_string)
    {
        const std::size_t num_strings = static_cast<std::size_t>(list.num_strings);
        const std::size_t wanted = std::max<std::size_t>(kSampleParents / parents_per_string, 1);
        const std::size_t stride = std::max<std::size_t>(num_strings / wanted, 1);
        std::vector<Parent> sample;
        for(std::size_t id = 0; id < num_strings; id += stride)
        {
            for_each_changed_parent<W>(list.strings + id * W,
                                       num_orbitals,
                                       kind,
                                       num_changed,
                                       [&](const Parent& parent, const int, const int) {
                                           sample.push_back(parent);
                                       });
        }
        std::sort(sample.begin(), sample.end(), [](const Parent& a, const Parent& b) {
            return parent_less(a, b);
        });
        return sample;
    }

    static bool in_bounds(const Parent& parent, const Parent* low, const Parent* high)
    {
        return (low == nullptr || !parent_less(parent, *low)) &&
               (high == nullptr || parent_less(parent, *high));
    }

    /** Returns the sorted distinct values of `sorted`, without the smallest, thinned to at most `most` values. */
    static std::vector<Parent> cut_values(const std::vector<Parent>& sorted, const std::size_t most)
    {
        std::vector<Parent> distinct;
        for(const Parent& parent : sorted)
        {
            if(distinct.empty() || distinct.back() != parent)
            {
                distinct.push_back(parent);
            }
        }
        std::vector<Parent> cuts;
        for(std::size_t k = 1; k < distinct.size(); k++)
        {
            if(distinct.size() - 1 <= most ||
               (k * most) / (distinct.size() - 1) != ((k - 1) * most) / (distinct.size() - 1))
            {
                cuts.push_back(distinct[k]);
            }
        }
        return cuts;
    }

    /** Returns parent + 1 as a multiword integer, or false if it overflows. */
    static bool successor(const Parent& parent, Parent& next)
    {
        next = parent;
        for(std::size_t word = 0; word < W; word++)
        {
            if(++next[word] != 0)
            {
                return true;
            }
        }
        return false;
    }

    /** Returns the splitters that divide the bucket [low, high) with `total` parents, or the two that isolate its one parent. */
    static std::vector<Parent> refine_bucket(const StringList& list,
                                             const int num_orbitals,
                                             const int kind,
                                             const int num_changed,
                                             const std::vector<std::int64_t>& counts,
                                             const std::size_t num_buckets,
                                             const std::size_t bucket,
                                             const Parent* low,
                                             const Parent* high,
                                             const std::int64_t total)
    {
        const std::size_t num_strings = static_cast<std::size_t>(list.num_strings);
        const std::int64_t stride = std::max<std::int64_t>(
            (total + std::int64_t(kSampleParents) - 1) / std::int64_t(kSampleParents), 1);
        std::vector<std::vector<Parent>> picked(kBuildBlocks);
        std::vector<std::int64_t> first_ordinal(kBuildBlocks + 1, 0);
        for(std::size_t block = 0; block < kBuildBlocks; block++)
        {
            first_ordinal[block + 1] = first_ordinal[block] + counts[block * num_buckets + bucket];
        }
#pragma omp parallel for schedule(static)
        for(std::size_t block = 0; block < kBuildBlocks; block++)
        {
            std::int64_t ordinal = first_ordinal[block];
            for(std::size_t id = block_first(num_strings, block);
                id < block_first(num_strings, block + 1);
                id++)
            {
                for_each_changed_parent<W>(list.strings + id * W,
                                           num_orbitals,
                                           kind,
                                           num_changed,
                                           [&](const Parent& parent, const int, const int) {
                                               if(in_bounds(parent, low, high))
                                               {
                                                   if(ordinal % stride == 0)
                                                   {
                                                       picked[block].push_back(parent);
                                                   }
                                                   ordinal++;
                                               }
                                           });
            }
        }
        std::vector<Parent> sample;
        for(const auto& part : picked)
        {
            sample.insert(sample.end(), part.begin(), part.end());
        }
        std::sort(sample.begin(), sample.end(), [](const Parent& a, const Parent& b) {
            return parent_less(a, b);
        });
        std::vector<Parent> cuts = cut_values(sample, kSplitterBuckets - 1);
        if(!cuts.empty())
        {
            return cuts;
        }

        // The sample is the whole bucket here, because a parent has fewer than kMostPerParent strings.
        // One parent value fills the bucket: isolate it between two splitters.
        std::vector<Parent> isolate;
        if(!sample.empty())
        {
            Parent next;
            if(low == nullptr || *low != sample.front())
            {
                isolate.push_back(sample.front());
            }
            if(successor(sample.front(), next) && (high == nullptr || next != *high))
            {
                isolate.push_back(next);
            }
        }
        return isolate;
    }

    /** Returns the number of strings that share one parent: C(n + c, c) for the union, C(m - n + c, c) otherwise. */
    static double strings_per_parent(const std::size_t electrons,
                                     const int num_orbitals,
                                     const int kind,
                                     const int num_changed)
    {
        const double top = kind == kUnion ? double(electrons) : double(num_orbitals) - double(electrons);
        double count = 1;
        for(int k = 1; k <= num_changed; k++)
        {
            count = count * (top + k) / k;
        }
        return count;
    }

    static std::vector<Parent> choose_splitters(const StringList& list,
                                                const int num_orbitals,
                                                const int kind,
                                                const int num_changed,
                                                const std::size_t parents_per_string,
                                                const std::size_t limit,
                                                std::vector<std::int64_t>& counts)
    {
        const std::size_t total = static_cast<std::size_t>(list.num_strings) * parents_per_string;
        const std::vector<Parent> sample =
            sample_parents(list, num_orbitals, kind, num_changed, parents_per_string);
        std::vector<Parent> splitters = cut_values(sample, kSplitterBuckets - 1);
        const std::size_t rounds =
            3 + static_cast<std::size_t>(std::ceil(std::log(double(total) / double(limit)) /
                                                   std::log(double(kSplitterBuckets))));
        for(std::size_t round = 0; round <= rounds; round++)
        {
            counts = count_buckets(list, num_orbitals, kind, num_changed, splitters);
            const std::size_t num_buckets = splitters.size() + 1;
            std::vector<Parent> added;
            for(std::size_t bucket = 0; bucket < num_buckets; bucket++)
            {
                std::int64_t sum = 0;
                for(std::size_t block = 0; block < kBuildBlocks; block++)
                {
                    sum += counts[block * num_buckets + bucket];
                }
                if(sum <= static_cast<std::int64_t>(limit))
                {
                    continue;
                }
                const Parent* low = bucket == 0 ? nullptr : &splitters[bucket - 1];
                const Parent* high = bucket + 1 == num_buckets ? nullptr : &splitters[bucket];
                Parent after;
                if(low != nullptr && high != nullptr && successor(*low, after) && after == *high)
                {
                    continue; // The bucket is one parent value.
                }
                const std::vector<Parent> cuts = refine_bucket(list,
                                                               num_orbitals,
                                                               kind,
                                                               num_changed,
                                                               counts,
                                                               num_buckets,
                                                               bucket,
                                                               low,
                                                               high,
                                                               sum);
                added.insert(added.end(), cuts.begin(), cuts.end());
            }
            if(added.empty())
            {
                return splitters;
            }
            splitters.insert(splitters.end(), added.begin(), added.end());
            std::sort(splitters.begin(), splitters.end(), [](const Parent& a, const Parent& b) {
                return parent_less(a, b);
            });
            splitters.erase(std::unique(splitters.begin(), splitters.end()), splitters.end());
        }
        throw std::runtime_error("The parent ranges of the bitmap index did not converge");
    }

    static void build_table(const StringList& list,
                            const int num_orbitals,
                            const int kind,
                            const int num_changed,
                            const StringBitmap& bitmap,
                            ParentTable& table,
                            const std::int64_t build_bytes,
                            std::array<std::int64_t, 2>& ranges_info,
                            std::vector<std::int32_t>* parents_of_string = nullptr)
    {
        const std::size_t num_strings = static_cast<std::size_t>(list.num_strings);
        std::size_t parents_per_string = 0;
        for_each_parent<W>(
            list.strings, num_orbitals, kind, num_changed, [&](const std::array<Word, W>&) {
                parents_per_string++;
            });
        if(parents_per_string == 0)
        {
            return;
        }
        if(num_strings > std::numeric_limits<std::int32_t>::max() / parents_per_string)
        {
            throw std::overflow_error(
                "The determinants have too many strings for the bitmap index");
        }
        if(parents_per_string > std::numeric_limits<std::uint16_t>::max())
        {
            throw std::overflow_error("A string has too many parents for the bitmap index");
        }

        std::size_t electrons = 0;
        for(std::size_t word = 0; word < W; word++)
        {
            electrons += static_cast<std::size_t>(__builtin_popcountll(list.strings[word]));
        }
        if(strings_per_parent(electrons, num_orbitals, kind, num_changed) >= kMostPerParent)
        {
            throw std::overflow_error("A parent of the bitmap index has too many strings");
        }

        const std::size_t total = num_strings * parents_per_string;
        const std::size_t limit =
            build_bytes > 0
                ? std::max<std::size_t>(
                      static_cast<std::size_t>(build_bytes) / (2 * sizeof(ParentEntry)), 1)
                : 0;
        if(parents_of_string != nullptr)
        {
            parents_of_string->assign(total, -1);
        }
        std::vector<Parent> splitters;
        std::vector<std::int64_t> counts;
        if(limit != 0 && total > limit)
        {
            splitters = choose_splitters(
                list, num_orbitals, kind, num_changed, parents_per_string, limit, counts);
        }
        const std::size_t num_buckets = splitters.size() + 1;
        if(splitters.empty())
        {
            counts.assign(kBuildBlocks, 0);
            for(std::size_t block = 0; block < kBuildBlocks; block++)
            {
                counts[block] = static_cast<std::int64_t>(
                    (block_first(num_strings, block + 1) - block_first(num_strings, block)) *
                    parents_per_string);
            }
        }

        std::vector<std::int64_t> totals(num_buckets, 0);
        for(std::size_t block = 0; block < kBuildBlocks; block++)
        {
            for(std::size_t bucket = 0; bucket < num_buckets; bucket++)
            {
                totals[bucket] += counts[block * num_buckets + bucket];
            }
        }
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        for(std::size_t bucket = 0, size = 0; bucket < num_buckets; bucket++)
        {
            if(ranges.empty() || size + static_cast<std::size_t>(totals[bucket]) > limit)
            {
                ranges.emplace_back(bucket, bucket);
                size = 0;
            }
            ranges.back().second = bucket;
            size += static_cast<std::size_t>(totals[bucket]);
        }

        ranges_info[0] = static_cast<std::int64_t>(ranges.size());
        std::vector<ParentEntry> entries;
        for(const auto& range : ranges)
        {
            const Parent* low = range.first == 0 ? nullptr : &splitters[range.first - 1];
            const Parent* high = range.second + 1 == num_buckets ? nullptr : &splitters[range.second];
            std::vector<std::size_t> offset(kBuildBlocks + 1, 0);
            for(std::size_t block = 0; block < kBuildBlocks; block++)
            {
                std::size_t mine = 0;
                for(std::size_t bucket = range.first; bucket <= range.second; bucket++)
                {
                    mine += static_cast<std::size_t>(counts[block * num_buckets + bucket]);
                }
                offset[block + 1] = offset[block] + mine;
            }
            entries.resize(offset[kBuildBlocks]);
            ranges_info[1] = std::max(ranges_info[1], static_cast<std::int64_t>(entries.size()));
            std::vector<std::size_t> seen(kBuildBlocks, 0);
#pragma omp parallel for schedule(static)
            for(std::size_t block = 0; block < kBuildBlocks; block++)
            {
                std::size_t position = offset[block];
                std::size_t found = 0;
                for(std::size_t id = block_first(num_strings, block);
                    id < block_first(num_strings, block + 1);
                    id++)
                {
                    std::size_t slot = 0;
                    for_each_changed_parent<W>(
                        list.strings + id * W,
                        num_orbitals,
                        kind,
                        num_changed,
                        [&](const Parent& parent, const int first, const int second) {
                            if(in_bounds(parent, low, high))
                            {
                                if(position < offset[block + 1])
                                {
                                    entries[position] = {parent,
                                                         static_cast<std::int32_t>(id),
                                                         static_cast<std::uint16_t>(slot),
                                                         changed_orbitals(parent, first, second)};
                                    position++;
                                }
                                found++;
                            }
                            slot++;
                        });
                }
                seen[block] = found;
            }
            for(std::size_t block = 0; block < kBuildBlocks; block++)
            {
                if(seen[block] != offset[block + 1] - offset[block])
                {
                    throw std::logic_error(
                        "A block of the parent table found a different number of entries than it counted");
                }
            }
            parallel_sort(entries, [](const ParentEntry& a, const ParentEntry& b) {
                return a.parent != b.parent ? parent_less(a.parent, b.parent) : a.string < b.string;
            });
            append_range(entries, bitmap, table, parents_per_string, parents_of_string);
        }
    }

    static void append_range(const std::vector<ParentEntry>& entries,
                             const StringBitmap& bitmap,
                             ParentTable& table,
                             const std::size_t parents_per_string,
                             std::vector<std::int32_t>* parents_of_string)
    {
        for(std::size_t first = 0, last = 0; first < entries.size(); first = last)
        {
            while(last < entries.size() && entries[last].parent == entries[first].parent)
            {
                last++;
            }
            if(last - first < 2)
            {
                continue;
            }

            const std::int32_t parent = static_cast<std::int32_t>(table.num_words.size());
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
                if(parents_of_string != nullptr)
                {
                    (*parents_of_string)[id * parents_per_string + entries[k].slot] = parent;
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
