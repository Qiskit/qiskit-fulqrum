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

namespace fq::full_strs
{

// The class of a clique: the spin of the string that changes and how many strings change. The values
// index the operator tables and the device kernels.
enum CliqueClass : int
{
    kAlphaSingle = 0,
    kAlphaDouble = 1,
    kBetaSingle = 2,
    kBetaDouble = 3,
    kMixed = 4,
    kNumClasses = 5
};

} // namespace fq::full_strs
