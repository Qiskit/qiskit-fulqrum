/**
 * This code is part of Fulqrum.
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

/**
 * A dynamically sized bitset that can replace ``boost::dynamic_bitset``.
 *
 * The storage layout matches Boost:
 *  - bit ``i`` lives in block ``i / bits_per_block`` at position ``i % bits_per_block``,
 *  - ``m_bits`` is public, so code can read and write whole blocks directly,
 *  - the unused high bits of the last block are always zero.
 *
 * Code that writes to ``m_bits`` directly must keep the last invariant.
 *
 * The string form puts the highest bit first, like Boost: ``DynamicBitset<>("011")`` has
 * bits 0 and 1 set. ``to_string()`` is a free function, found by ADL, as in Boost.
 */

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

template <typename Block = std::size_t>
class DynamicBitset
{
    static_assert(std::is_unsigned<Block>::value, "Block must be an unsigned integer type.");
    static_assert(sizeof(Block) <= sizeof(unsigned long long), "Block is wider than 64 bits.");

public:
    using block_type = Block;
    using size_type = std::size_t;

    static constexpr size_type bits_per_block = sizeof(Block) * CHAR_BIT;
    static constexpr size_type npos = static_cast<size_type>(-1);

    /**
     * Proxy that stands for one bit of a non-const bitset.
     */
    class reference
    {
    public:
        reference& operator=(const bool value)
        {
            owner_->set(pos_, value);
            return *this;
        }

        reference& operator=(const reference& other)
        {
            return *this = static_cast<bool>(other);
        }

        reference& operator|=(const bool value)
        {
            if(value)
                owner_->set(pos_);
            return *this;
        }

        reference& operator&=(const bool value)
        {
            if(!value)
                owner_->reset(pos_);
            return *this;
        }

        reference& operator^=(const bool value)
        {
            if(value)
                owner_->flip(pos_);
            return *this;
        }

        reference& operator-=(const bool value)
        {
            if(value)
                owner_->reset(pos_);
            return *this;
        }

        operator bool() const
        {
            return owner_->test(pos_);
        }

        bool operator~() const
        {
            return !owner_->test(pos_);
        }

        reference& flip()
        {
            owner_->flip(pos_);
            return *this;
        }

    private:
        friend class DynamicBitset;

        reference(DynamicBitset& owner, const size_type pos) : owner_(&owner), pos_(pos) {}

        DynamicBitset* owner_;
        size_type pos_;
    };

    using const_reference = bool;

    // The blocks of the bitset, lowest bits first. Public on purpose, see the file comment.
    std::vector<Block> m_bits;

    /**
     * Creates an empty bitset.
     */
    DynamicBitset() = default;

    /**
     * Creates a bitset of a given size from the low bits of an integer.
     *
     * @param num_bits The number of bits.
     * @param value The initial value of the low bits. Higher bits start as zero.
     */
    explicit DynamicBitset(const size_type num_bits, const unsigned long value = 0)
        : m_bits(blocks_for(num_bits), Block(0)), m_num_bits(num_bits)
    {
        constexpr size_type value_bits = sizeof(unsigned long) * CHAR_BIT;
        size_type shift = 0;
        for(size_type block = 0; block < m_bits.size() && shift < value_bits; block++)
        {
            m_bits[block] = static_cast<Block>(value >> shift);
            shift += bits_per_block;
        }
        trim();
    }

    /**
     * Creates a bitset from a string of '0' and '1', highest bit first.
     *
     * @param text The source string.
     * @param pos The first character to read.
     * @param count The maximum number of characters to read.
     * @param num_bits The number of bits, or npos to use the number of characters read.
     * @throws std::out_of_range If pos is past the end of the string.
     * @throws std::invalid_argument If a character is not '0' or '1'.
     */
    explicit DynamicBitset(const std::string& text,
                           const size_type pos = 0,
                           const size_type count = npos,
                           const size_type num_bits = npos)
    {
        if(pos > text.size())
            throw std::out_of_range("DynamicBitset: string position is out of range.");
        const size_type length = std::min(count, text.size() - pos);
        m_num_bits = num_bits == npos ? length : num_bits;
        m_bits.assign(blocks_for(m_num_bits), Block(0));
        const size_type used = std::min(length, m_num_bits);
        for(size_type bit = 0; bit < used; bit++)
        {
            const char c = text[pos + length - 1 - bit];
            if(c == '1')
                m_bits[bit / bits_per_block] |= Block(Block(1) << (bit % bits_per_block));
            else if(c != '0')
                throw std::invalid_argument("DynamicBitset: string has a character other than "
                                            "'0' or '1'.");
        }
    }

    /**
     * Returns the number of bits.
     */
    size_type size() const noexcept
    {
        return m_num_bits;
    }

    /**
     * Returns the number of blocks that hold the bits.
     */
    size_type num_blocks() const noexcept
    {
        return m_bits.size();
    }

    /**
     * Tells whether the bitset has no bits at all. Use none() to test for no set bits.
     */
    bool empty() const noexcept
    {
        return m_num_bits == 0;
    }

    /**
     * Changes the number of bits. New bits get the given value.
     *
     * @param num_bits The new number of bits.
     * @param value The value of new bits.
     */
    void resize(const size_type num_bits, const bool value = false)
    {
        const size_type old_bits = m_num_bits;
        m_bits.resize(blocks_for(num_bits), value ? ~Block(0) : Block(0));
        if(value && old_bits < num_bits && old_bits % bits_per_block != 0)
        {
            m_bits[old_bits / bits_per_block] |= Block(~Block(0) << (old_bits % bits_per_block));
        }
        m_num_bits = num_bits;
        trim();
    }

    /**
     * Removes all bits.
     */
    void clear() noexcept
    {
        m_bits.clear();
        m_num_bits = 0;
    }

    /**
     * Adds one bit at the high end.
     */
    void push_back(const bool value)
    {
        if(m_num_bits % bits_per_block == 0)
            m_bits.push_back(Block(0));
        m_num_bits++;
        if(value)
            set(m_num_bits - 1);
    }

    void swap(DynamicBitset& other) noexcept
    {
        m_bits.swap(other.m_bits);
        std::swap(m_num_bits, other.m_num_bits);
    }

    /**
     * Reserves room for a number of bits.
     */
    void reserve(const size_type num_bits)
    {
        m_bits.reserve(blocks_for(num_bits));
    }

    /**
     * Sets all bits.
     */
    DynamicBitset& set()
    {
        std::fill(m_bits.begin(), m_bits.end(), ~Block(0));
        trim();
        return *this;
    }

    /**
     * Sets or clears one bit.
     */
    DynamicBitset& set(const size_type pos, const bool value = true)
    {
        assert(pos < m_num_bits);
        const Block mask = bit_mask(pos);
        if(value)
            m_bits[pos / bits_per_block] |= mask;
        else
            m_bits[pos / bits_per_block] &= static_cast<Block>(~mask);
        return *this;
    }

    /**
     * Clears all bits.
     */
    DynamicBitset& reset()
    {
        std::fill(m_bits.begin(), m_bits.end(), Block(0));
        return *this;
    }

    DynamicBitset& reset(const size_type pos)
    {
        return set(pos, false);
    }

    /**
     * Flips all bits.
     */
    DynamicBitset& flip()
    {
        for(Block& block : m_bits)
            block = static_cast<Block>(~block);
        trim();
        return *this;
    }

    DynamicBitset& flip(const size_type pos)
    {
        assert(pos < m_num_bits);
        m_bits[pos / bits_per_block] ^= bit_mask(pos);
        return *this;
    }

    bool test(const size_type pos) const
    {
        assert(pos < m_num_bits);
        return (m_bits[pos / bits_per_block] & bit_mask(pos)) != 0;
    }

    /**
     * Sets one bit and returns its previous value.
     */
    bool test_set(const size_type pos, const bool value = true)
    {
        const bool old = test(pos);
        if(old != value)
            set(pos, value);
        return old;
    }

    bool all() const
    {
        if(m_num_bits == 0)
            return true;
        const size_type full_blocks = m_num_bits / bits_per_block;
        for(size_type block = 0; block < full_blocks; block++)
        {
            if(m_bits[block] != ~Block(0))
                return false;
        }
        const size_type tail = m_num_bits % bits_per_block;
        return tail == 0 || m_bits.back() == Block((Block(1) << tail) - 1);
    }

    bool any() const
    {
        for(const Block block : m_bits)
        {
            if(block != 0)
                return true;
        }
        return false;
    }

    bool none() const
    {
        return !any();
    }

    /**
     * Returns the number of set bits.
     */
    size_type count() const noexcept
    {
        const size_type num = m_bits.size();
        if(num == 0)
            return 0;

        const Block* data = m_bits.data();
        if(num == 1)
            return static_cast<size_type>(__builtin_popcountll(data[0]));
        if(num == 2)
            return static_cast<size_type>(__builtin_popcountll(data[0]) +
                                          __builtin_popcountll(data[1]));

        size_type total0 = 0;
        size_type total1 = 0;
        size_type total2 = 0;
        size_type total3 = 0;

        size_type i = 0;
        for(; i + 3 < num; i += 4)
        {
            total0 += static_cast<size_type>(__builtin_popcountll(data[i]));
            total1 += static_cast<size_type>(__builtin_popcountll(data[i + 1]));
            total2 += static_cast<size_type>(__builtin_popcountll(data[i + 2]));
            total3 += static_cast<size_type>(__builtin_popcountll(data[i + 3]));
        }

        size_type total = (total0 + total1) + (total2 + total3);
        for(; i < num; ++i)
        {
            total += static_cast<size_type>(__builtin_popcountll(data[i]));
        }
        return total;
    }

    /**
     * Returns the lowest set bit, or npos if none is set.
     */
    size_type find_first() const
    {
        return find_from_block(0);
    }

    /**
     * Returns the lowest set bit above pos, or npos if none is set.
     */
    size_type find_next(size_type pos) const
    {
        ++pos;
        if(pos >= m_num_bits)
            return npos;
        const size_type block = pos / bits_per_block;
        const size_type shift = pos % bits_per_block;
        const Block masked = static_cast<Block>(m_bits[block] & Block(~Block(0) << shift));
        if(masked != 0)
            return block * bits_per_block + lowest_bit(masked);
        return find_from_block(block + 1);
    }

    /**
     * Calls a function with the index of every set bit, in increasing order.
     *
     * This is 3 to 5 times faster than looping with find_first() and find_next(), because it
     * drains each block directly. Prefer it when you visit all set bits.
     *
     * @param func A callable that takes the bit index as a size_type.
     */
    template <typename Func>
    void for_each_set(Func&& func) const
    {
        const Block* blocks = m_bits.data();
        const size_type num = m_bits.size();
        for(size_type block = 0; block < num; block++)
        {
            Block word = blocks[block];
            while(word != 0)
            {
                func(block * bits_per_block + lowest_bit(word));
                word &= static_cast<Block>(word - 1);
            }
        }
    }

    reference operator[](const size_type pos)
    {
        assert(pos < m_num_bits);
        return reference(*this, pos);
    }

    bool operator[](const size_type pos) const
    {
        return test(pos);
    }

    DynamicBitset& operator&=(const DynamicBitset& other)
    {
        assert(m_num_bits == other.m_num_bits);
        for(size_type block = 0; block < m_bits.size(); block++)
            m_bits[block] &= other.m_bits[block];
        return *this;
    }

    DynamicBitset& operator|=(const DynamicBitset& other)
    {
        assert(m_num_bits == other.m_num_bits);
        for(size_type block = 0; block < m_bits.size(); block++)
            m_bits[block] |= other.m_bits[block];
        return *this;
    }

    DynamicBitset& operator^=(const DynamicBitset& other)
    {
        assert(m_num_bits == other.m_num_bits);
        for(size_type block = 0; block < m_bits.size(); block++)
            m_bits[block] ^= other.m_bits[block];
        return *this;
    }

    /**
     * Clears the bits that are set in the other bitset.
     */
    DynamicBitset& operator-=(const DynamicBitset& other)
    {
        assert(m_num_bits == other.m_num_bits);
        for(size_type block = 0; block < m_bits.size(); block++)
            m_bits[block] &= static_cast<Block>(~other.m_bits[block]);
        return *this;
    }

    /**
     * Moves every bit to a higher position. Bits shifted out are lost.
     */
    DynamicBitset& operator<<=(const size_type shift)
    {
        if(shift == 0)
            return *this;
        if(shift >= m_num_bits)
            return reset();
        const size_type word_shift = shift / bits_per_block;
        const size_type bit_shift = shift % bits_per_block;
        for(size_type block = m_bits.size(); block-- > word_shift;)
        {
            Block value = static_cast<Block>(m_bits[block - word_shift] << bit_shift);
            if(bit_shift != 0 && block > word_shift)
            {
                value |= static_cast<Block>(m_bits[block - word_shift - 1] >>
                                            (bits_per_block - bit_shift));
            }
            m_bits[block] = value;
        }
        std::fill(m_bits.begin(), m_bits.begin() + static_cast<std::ptrdiff_t>(word_shift), Block(0));
        trim();
        return *this;
    }

    /**
     * Moves every bit to a lower position. Bits shifted out are lost.
     */
    DynamicBitset& operator>>=(const size_type shift)
    {
        if(shift == 0)
            return *this;
        if(shift >= m_num_bits)
            return reset();
        const size_type word_shift = shift / bits_per_block;
        const size_type bit_shift = shift % bits_per_block;
        const size_type blocks = m_bits.size();
        for(size_type block = 0; block + word_shift < blocks; block++)
        {
            Block value = static_cast<Block>(m_bits[block + word_shift] >> bit_shift);
            if(bit_shift != 0 && block + word_shift + 1 < blocks)
            {
                value |= static_cast<Block>(m_bits[block + word_shift + 1]
                                            << (bits_per_block - bit_shift));
            }
            m_bits[block] = value;
        }
        std::fill(m_bits.begin() + static_cast<std::ptrdiff_t>(blocks - word_shift),
                  m_bits.end(),
                  Block(0));
        return *this;
    }

    DynamicBitset operator~() const
    {
        DynamicBitset out(*this);
        out.flip();
        return out;
    }

    DynamicBitset operator<<(const size_type shift) const
    {
        DynamicBitset out(*this);
        out <<= shift;
        return out;
    }

    DynamicBitset operator>>(const size_type shift) const
    {
        DynamicBitset out(*this);
        out >>= shift;
        return out;
    }

    /**
     * Tells whether every set bit of this bitset is set in the other one.
     */
    bool is_subset_of(const DynamicBitset& other) const
    {
        assert(m_num_bits == other.m_num_bits);
        for(size_type block = 0; block < m_bits.size(); block++)
        {
            if((m_bits[block] & static_cast<Block>(~other.m_bits[block])) != 0)
                return false;
        }
        return true;
    }

    bool is_proper_subset_of(const DynamicBitset& other) const
    {
        return is_subset_of(other) && *this != other;
    }

    /**
     * Tells whether the two bitsets share a set bit.
     */
    bool intersects(const DynamicBitset& other) const
    {
        const size_type common = std::min(m_bits.size(), other.m_bits.size());
        for(size_type block = 0; block < common; block++)
        {
            if((m_bits[block] & other.m_bits[block]) != 0)
                return true;
        }
        return false;
    }

    /**
     * Converts to an unsigned long.
     *
     * @throws std::overflow_error If a set bit does not fit.
     */
    unsigned long to_ulong() const
    {
        constexpr size_type value_bits = sizeof(unsigned long) * CHAR_BIT;
        unsigned long value = 0;
        for(size_type block = 0; block < m_bits.size(); block++)
        {
            if(m_bits[block] == 0)
                continue;
            const size_type shift = block * bits_per_block;
            if(shift >= value_bits ||
               (value_bits - shift < bits_per_block && (m_bits[block] >> (value_bits - shift)) != 0))
            {
                throw std::overflow_error("DynamicBitset: value does not fit in unsigned long.");
            }
            value |= static_cast<unsigned long>(m_bits[block]) << shift;
        }
        return value;
    }

    friend bool operator==(const DynamicBitset& a, const DynamicBitset& b)
    {
        return a.m_num_bits == b.m_num_bits && a.m_bits == b.m_bits;
    }

    friend bool operator!=(const DynamicBitset& a, const DynamicBitset& b)
    {
        return !(a == b);
    }

    /**
     * Orders bitsets as unsigned numbers. Bitsets of different sizes compare by value,
     * with the shorter one extended by zeros.
     */
    friend bool operator<(const DynamicBitset& a, const DynamicBitset& b)
    {
        const size_type blocks = std::max(a.m_bits.size(), b.m_bits.size());
        for(size_type block = blocks; block-- > 0;)
        {
            const Block x = block < a.m_bits.size() ? a.m_bits[block] : Block(0);
            const Block y = block < b.m_bits.size() ? b.m_bits[block] : Block(0);
            if(x != y)
                return x < y;
        }
        return false;
    }

    friend bool operator>(const DynamicBitset& a, const DynamicBitset& b)
    {
        return b < a;
    }

    friend bool operator<=(const DynamicBitset& a, const DynamicBitset& b)
    {
        return !(b < a);
    }

    friend bool operator>=(const DynamicBitset& a, const DynamicBitset& b)
    {
        return !(a < b);
    }

    friend DynamicBitset operator&(DynamicBitset a, const DynamicBitset& b)
    {
        a &= b;
        return a;
    }

    friend DynamicBitset operator|(DynamicBitset a, const DynamicBitset& b)
    {
        a |= b;
        return a;
    }

    friend DynamicBitset operator^(DynamicBitset a, const DynamicBitset& b)
    {
        a ^= b;
        return a;
    }

    friend DynamicBitset operator-(DynamicBitset a, const DynamicBitset& b)
    {
        a -= b;
        return a;
    }

    /**
     * Writes the bits as characters, highest bit first.
     */
    friend std::ostream& operator<<(std::ostream& out, const DynamicBitset& bits)
    {
        std::string text;
        text.reserve(bits.m_num_bits);
        for(size_type bit = bits.m_num_bits; bit-- > 0;)
            text.push_back(bits.test(bit) ? '1' : '0');
        return out << text;
    }

private:
    static size_type blocks_for(const size_type num_bits) noexcept
    {
        return num_bits / bits_per_block + (num_bits % bits_per_block != 0);
    }

    static Block bit_mask(const size_type pos) noexcept
    {
        return static_cast<Block>(Block(1) << (pos % bits_per_block));
    }

    static size_type lowest_bit(const Block block) noexcept
    {
        return static_cast<size_type>(__builtin_ctzll(block));
    }

    // Returns the lowest set bit at or above the given block, or npos.
    size_type find_from_block(size_type block) const
    {
        for(; block < m_bits.size(); block++)
        {
            if(m_bits[block] != 0)
                return block * bits_per_block + lowest_bit(m_bits[block]);
        }
        return npos;
    }

    // Clears the unused high bits of the last block.
    void trim() noexcept
    {
        const size_type tail = m_num_bits % bits_per_block;
        if(tail != 0 && !m_bits.empty())
            m_bits.back() &= static_cast<Block>((Block(1) << tail) - 1);
    }

    size_type m_num_bits = 0;
};

template <typename Block>
constexpr typename DynamicBitset<Block>::size_type DynamicBitset<Block>::bits_per_block;

template <typename Block>
constexpr typename DynamicBitset<Block>::size_type DynamicBitset<Block>::npos;

/**
 * Writes the bits to a string, highest bit first. The same call as ``boost::to_string``.
 *
 * @param bits The bitset.
 * @param text The output string. The function replaces its content.
 */
template <typename Block>
inline void to_string(const DynamicBitset<Block>& bits, std::string& text)
{
    text.assign(bits.size(), '0');
    for(std::size_t bit = 0; bit < bits.size(); bit++)
    {
        if(bits.test(bit))
            text[bits.size() - 1 - bit] = '1';
    }
}

template <typename Block>
inline void swap(DynamicBitset<Block>& a, DynamicBitset<Block>& b) noexcept
{
    a.swap(b);
}

namespace std
{
/**
 * Hashes the size and all blocks of a bitset.
 */
template <typename Block>
struct hash<DynamicBitset<Block>>
{
    std::size_t operator()(const DynamicBitset<Block>& bits) const noexcept
    {
        std::uint64_t value = 0x9e3779b97f4a7c15ULL ^ bits.size();
        for(const Block block : bits.m_bits)
        {
            value ^= static_cast<std::uint64_t>(block);
            value ^= value >> 30;
            value *= 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 27;
            value *= 0x94d049bb133111ebULL;
            value ^= value >> 31;
        }
        return static_cast<std::size_t>(value);
    }
};
} // namespace std
