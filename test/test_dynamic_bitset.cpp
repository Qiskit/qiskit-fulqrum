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
#ifndef BOOST_DYNAMIC_BITSET_DONT_USE_FRIENDS
#    define BOOST_DYNAMIC_BITSET_DONT_USE_FRIENDS
#endif
#include "doctest.h"
#include "../fulqrum/core/src/dynamic_bitset.hpp"
#include <boost/dynamic_bitset.hpp>
#include <random>
#include <sstream>
#include <unordered_set>

using Bits = DynamicBitset<std::size_t, std::size_t>; // need 2nd size_t arg here since default is width_t
using BoostBits = boost::dynamic_bitset<std::size_t>;

namespace
{
std::string boost_text(const BoostBits& bits)
{
    std::string text;
    boost::to_string(bits, text);
    return text;
}

std::string text_of(const Bits& bits)
{
    std::string text;
    to_string(bits, text);
    return text;
}

// Builds the same random content in both classes.
std::pair<Bits, BoostBits> random_pair(const std::size_t width, std::mt19937_64& engine)
{
    Bits mine(width);
    BoostBits ref(width);
    for(std::size_t bit = 0; bit < width; bit++)
    {
        const bool value = engine() % 3 == 0;
        mine[bit] = value;
        ref[bit] = value;
    }
    return {mine, ref};
}
} // namespace

TEST_CASE("DynamicBitset construction and string conversion")
{
    CHECK(Bits().size() == 0);
    CHECK(Bits().empty());
    CHECK(Bits().num_blocks() == 0);
    CHECK(Bits().none());
    CHECK(Bits().all());

    Bits from_int(10, 0x2a5);
    CHECK(from_int.size() == 10);
    CHECK(from_int.to_ulong() == 0x2a5);
    Bits truncated(4, 0xff);
    CHECK(truncated.to_ulong() == 0xf);
    CHECK(truncated.all());

    const Bits text("10100");
    CHECK(text.size() == 5);
    CHECK(text.test(2));
    CHECK(text.test(4));
    CHECK(!text.test(0));
    CHECK(text_of(text) == "10100");
    CHECK(text == Bits(std::string("10100")));
    CHECK(Bits(std::string("xx101"), 2, 3) == Bits(std::string("101")));
    CHECK(Bits(std::string("101"), 0, Bits::npos, 8).to_ulong() == 5);
    CHECK_THROWS_AS(Bits(std::string("10a")), std::invalid_argument);
    CHECK_THROWS_AS(Bits(std::string("10"), 3), std::out_of_range);

    std::ostringstream stream;
    stream << text;
    CHECK(stream.str() == "10100");
}

TEST_CASE("DynamicBitset single bit operations across block boundaries")
{
    for(const std::size_t width : {1, 63, 64, 65, 127, 128, 129, 200})
    {
        Bits bits(width);
        CHECK(bits.num_blocks() == (width + 63) / 64);
        CHECK(bits.none());
        for(std::size_t pos : {std::size_t(0), width / 2, width - 1})
        {
            bits.set(pos);
            CHECK(bits.test(pos));
            CHECK(bits[pos]);
            bits.flip(pos);
            CHECK(!bits.test(pos));
            bits.flip(pos);
            bits.reset(pos);
            CHECK(!bits.test(pos));
        }
        bits.set();
        CHECK(bits.all());
        CHECK(bits.count() == width);
        CHECK(bits.m_bits.back() == (width % 64 == 0 ? ~std::size_t(0)
                                                     : (std::size_t(1) << (width % 64)) - 1));
        bits.flip();
        CHECK(bits.none());
        bits.set(width - 1);
        CHECK(bits.find_first() == width - 1);
        CHECK(bits.find_next(width - 1) == Bits::npos);
    }
}

TEST_CASE("DynamicBitset reference proxy")
{
    Bits bits(70);
    bits[69] = true;
    bits[1] |= true;
    bits[1] ^= true;
    CHECK(!bits[1]);
    bits[2] = bits[69];
    CHECK(bits[2]);
    bits[2] &= false;
    CHECK(!bits[2]);
    CHECK(~bits[2]);
    bits[3].flip();
    CHECK(bits.test(3));
    CHECK(bits.count() == 2);
}

TEST_CASE("DynamicBitset resize, push_back and clear")
{
    Bits bits(std::string("101"));
    bits.resize(70);
    CHECK(bits.size() == 70);
    CHECK(bits.count() == 2);
    bits.resize(2);
    CHECK(bits.to_ulong() == 1);
    CHECK(bits.m_bits.size() == 1);
    CHECK(bits.m_bits[0] == 1);

    Bits ones(3);
    ones.set();
    ones.resize(130, true);
    CHECK(ones.all());
    CHECK(ones.count() == 130);
    ones.resize(65, false);
    CHECK(ones.count() == 65);

    Bits grown;
    for(std::size_t i = 0; i < 130; i++)
        grown.push_back(i % 5 == 0);
    CHECK(grown.size() == 130);
    CHECK(grown.count() == 26);
    CHECK(grown.test(125));
    CHECK(!grown.test(126));

    grown.clear();
    CHECK(grown.empty());
    CHECK(grown.num_blocks() == 0);
}

TEST_CASE("DynamicBitset find_first and find_next iterate all set bits")
{
    Bits bits(200);
    const std::vector<std::size_t> expected = {0, 5, 63, 64, 100, 127, 128, 199};
    for(const std::size_t pos : expected)
        bits.set(pos);
    std::vector<std::size_t> found;
    for(std::size_t pos = bits.find_first(); pos != Bits::npos; pos = bits.find_next(pos))
        found.push_back(pos);
    CHECK(found == expected);
    CHECK(Bits(0).find_first() == Bits::npos);
    CHECK(Bits(10).find_first() == Bits::npos);

    std::vector<std::size_t> visited;
    bits.for_each_set([&](const std::size_t pos) { visited.push_back(pos); });
    CHECK(visited == expected);
    std::size_t calls = 0;
    Bits(0).for_each_set([&](std::size_t) { calls++; });
    Bits(100).for_each_set([&](std::size_t) { calls++; });
    CHECK(calls == 0);
}

TEST_CASE("DynamicBitset logic operators, shifts and subset tests")
{
    const Bits a(std::string("1100"));
    const Bits b(std::string("1010"));
    CHECK((a & b) == Bits(std::string("1000")));
    CHECK((a | b) == Bits(std::string("1110")));
    CHECK((a ^ b) == Bits(std::string("0110")));
    CHECK((a - b) == Bits(std::string("0100")));
    CHECK(~a == Bits(std::string("0011")));
    CHECK(a.is_subset_of(Bits(std::string("1110"))));
    CHECK(!a.is_subset_of(b));
    CHECK(a.is_proper_subset_of(Bits(std::string("1110"))));
    CHECK(!a.is_proper_subset_of(a));
    CHECK(a.intersects(b));
    CHECK(!a.intersects(Bits(std::string("0011"))));

    Bits wide(130);
    wide.set(0);
    wide.set(63);
    wide.set(129);
    CHECK((wide << 1).test(1));
    CHECK((wide << 1).test(64));
    CHECK((wide << 1).count() == 2); // bit 129 is lost
    CHECK((wide >> 1).test(62));
    CHECK((wide >> 1).test(128));
    CHECK((wide >> 1).count() == 2); // bit 0 is lost
    CHECK((wide << 64).test(64));
    CHECK((wide << 64).test(127));
    CHECK((wide >> 64).test(65));
    CHECK((wide << 130).none());
    CHECK((wide >> 200).none());
    CHECK((wide << 0) == wide);
}

TEST_CASE("DynamicBitset comparison, hashing and swap")
{
    CHECK(Bits(std::string("011")) < Bits(std::string("100")));
    CHECK(Bits(std::string("100")) > Bits(std::string("011")));
    CHECK(Bits(std::string("100")) <= Bits(std::string("100")));
    CHECK(Bits(std::string("100")) >= Bits(std::string("100")));
    CHECK(Bits(std::string("100")) != Bits(std::string("0100")));

    std::unordered_set<Bits> set;
    set.insert(Bits(std::string("101")));
    set.insert(Bits(std::string("101")));
    set.insert(Bits(std::string("0101")));
    CHECK(set.size() == 2);

    Bits x(std::string("1"));
    Bits y(std::string("0110"));
    swap(x, y);
    CHECK(x.size() == 4);
    CHECK(y.size() == 1);
    CHECK(y.test(0));
}

TEST_CASE("DynamicBitset to_ulong rejects values that do not fit")
{
    Bits bits(100);
    bits.set(5);
    CHECK(bits.to_ulong() == 32);
    bits.set(80);
    CHECK_THROWS_AS(bits.to_ulong(), std::overflow_error);
}

TEST_CASE("DynamicBitset matches boost::dynamic_bitset on random data")
{
    std::mt19937_64 engine(12345);
    for(const std::size_t width : {1, 7, 63, 64, 65, 100, 128, 190, 256, 300})
    {
        for(int trial = 0; trial < 20; trial++)
        {
            auto [a, boost_a] = random_pair(width, engine);
            auto [b, boost_b] = random_pair(width, engine);

            CHECK(text_of(a) == boost_text(boost_a));
            CHECK(a.num_blocks() == boost_a.num_blocks());
            CHECK(a.m_bits == boost_a.m_bits);
            CHECK(a.count() == boost_a.count());
            CHECK(a.any() == boost_a.any());
            CHECK(a.none() == boost_a.none());
            CHECK(a.all() == boost_a.all());
            CHECK(a.find_first() == boost_a.find_first());
            const std::size_t pos = engine() % width;
            CHECK(a.find_next(pos) == boost_a.find_next(pos));
            CHECK((a < b) == (boost_a < boost_b));
            CHECK((a == b) == (boost_a == boost_b));
            CHECK((a & b).m_bits == (boost_a & boost_b).m_bits);
            CHECK((a | b).m_bits == (boost_a | boost_b).m_bits);
            CHECK((a ^ b).m_bits == (boost_a ^ boost_b).m_bits);
            CHECK((a - b).m_bits == (boost_a - boost_b).m_bits);
            CHECK((~a).m_bits == (~boost_a).m_bits);
            CHECK(a.is_subset_of(b) == boost_a.is_subset_of(boost_b));
            CHECK(a.intersects(b) == boost_a.intersects(boost_b));
            const std::size_t shift = engine() % (width + 2);
            CHECK((a << shift).m_bits == (boost_a << shift).m_bits);
            CHECK((a >> shift).m_bits == (boost_a >> shift).m_bits);
            CHECK(Bits(text_of(a)) == a);

            a.flip(pos);
            boost_a.flip(pos);
            CHECK(a.m_bits == boost_a.m_bits);
            const std::size_t grown = width + engine() % 150;
            a.resize(grown, true);
            boost_a.resize(grown, true);
            CHECK(a.m_bits == boost_a.m_bits);
            CHECK(a.size() == boost_a.size());
        }
    }
}
