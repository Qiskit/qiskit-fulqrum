# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


"""Label-batched grouped (LBG) and residual small-clique (RSL) plans for mixed-spin matvecs."""

from dataclasses import dataclass

import numpy as np

SEGMENT_WORDS = 128
UNIFORM_MIN = 16
RSL_ROWS_PER_JOB = 4
MAX_ROWS = 65535


@dataclass
class LbgBucket:
    bucket: int
    first: int
    count: int
    panel_row: int
    out_stride: int
    per_launch: int


@dataclass
class RslGroup:
    members_per_clique: int
    block_first: object
    block_count: object
    members: object
    coef_table: object
    num_blocks: int
    per_launch: int


@dataclass
class LbgPlan:
    edge_words: object
    segment_begin: object
    segment_end: object
    segment_pair: object
    num_segments: int
    panel_columns: int
    buckets: tuple
    rsl: tuple
    rsl_panel_rows: int
    scratch_doubles: int
    stats: dict


def retile(edge_words, group_offsets, group_pairs, tile_group_offsets, tile_rows):
    """Merge per-tile beta-pair edge groups into global groups sorted by (pair, row)."""
    if len(edge_words) >= 4096 and all(
        array.dtype == np.int32 and array.flags.c_contiguous
        for array in (group_offsets, group_pairs, tile_group_offsets)
    ):
        from .tile_tables import retile_sorted

        result = retile_sorted(
            np.ascontiguousarray(edge_words, dtype=np.uint64),
            group_offsets,
            group_pairs,
            tile_group_offsets,
            tile_rows,
        )

        if result is not None:
            return result

    words = edge_words.astype(np.uint64)
    goff = group_offsets.astype(np.int64)
    gpair = group_pairs.astype(np.int64)
    toff = tile_group_offsets.astype(np.int64)

    gtile = np.repeat(np.arange(len(toff) - 1), np.diff(toff))
    gsize = np.diff(goff)
    etile = np.repeat(gtile, gsize)
    epair = np.repeat(gpair, gsize)

    # Convert tile-local row indices (bits 32..47) into global output row indices.
    erow = etile * int(tile_rows) + (
        (words >> np.uint64(32)) & np.uint64(0xFFFF)
    ).astype(np.int64)

    if len(erow) and int(erow.max()) > MAX_ROWS:
        raise ValueError(
            f"LBG needs at most {MAX_ROWS + 1} output rows (16-bit row field)"
        )

    sort_key = (epair.astype(np.uint64) << np.uint64(16)) | erow.astype(np.uint64)
    order = np.argsort(sort_key)
    out = (words & ~(np.uint64(0xFFFF) << np.uint64(32))) | (
        erow.astype(np.uint64) << np.uint64(32)
    )
    sort_key_s = sort_key[order]
    out, epair = out[order], epair[order]

    if len(sort_key_s) >= 2 and np.any(sort_key_s[1:] == sort_key_s[:-1]):
        raise ValueError("LBG needs distinct rows inside a beta-pair group")

    if len(epair):
        starts = np.flatnonzero(np.r_[True, epair[1:] != epair[:-1]])
    else:
        starts = np.zeros(0, np.int64)

    goff_n = np.r_[starts, len(epair)].astype(np.int64)
    return out, goff_n, epair[starts].astype(np.int32)


def segments(goff, gpair, seg=SEGMENT_WORDS):
    """Split variable-length beta-pair groups into fixed-size GPU work segments."""
    lengths = np.diff(goff)
    per = (lengths + seg - 1) // seg
    group = np.repeat(np.arange(len(gpair)), per)
    k = np.arange(len(group)) - np.repeat(np.cumsum(per) - per, per)
    begin = goff[group] + k * seg
    end = np.minimum(begin + seg, goff[group + 1])
    return begin.astype(np.int32), end.astype(np.int32), gpair[group].astype(np.int32)


def small_cliques(
    alpha_strings,
    residual_off,
    residual_lengths,
    residual_pack,
    residual_order,
    num_alpha,
):
    """Group residual edges into 2-to-5-member cliques, split into uniform and pooled blocks."""
    from .aabb_parents import _residual_sell, choose_parent_plan, unpack_sell  # noqa: PLC0415

    rows, words = unpack_sell(residual_off, residual_lengths, residual_pack)

    if residual_order is not None:
        rows = residual_order[rows]

    srt = np.argsort(rows, kind="stable")
    off, lengths, pack = _residual_sell(rows[srt], words[srt], len(alpha_strings))
    plan = choose_parent_plan(
        np.asarray(alpha_strings, dtype=np.uint64),
        off,
        lengths,
        pack,
        num_alpha,
        2,
        kind="auto",
    )

    if plan["stats"]["residual_edges"]:
        raise ValueError(
            f"RSL needs the residual to be complete cliques; {plan['stats']['residual_edges']} edges "
            "are left over"
        )

    ptr = plan["parent_ptr"].astype(np.int64)
    mem = plan["members"]
    sizes = np.diff(ptr)

    if len(sizes) and (sizes.min() < 2 or sizes.max() > 5):
        raise ValueError("RSL needs residual cliques of 2 to 5 members")

    out = {}

    if len(sizes) == 0:
        return out

    orbs_all = ((mem >> np.uint64(32)) & np.uint64(0xFF)).astype(np.uint64)

    for m in range(2, 6):
        mask = sizes == m

        if not np.any(mask):
            continue

        p_idx = np.flatnonzero(mask)
        starts_m = ptr[p_idx]
        idx = starts_m[:, None] + np.arange(m, dtype=np.int64)[None, :]
        mems_m = mem[idx]
        orbs_m = orbs_all[idx]

        # Pack the m orbital indices into a single uint64 signature so cliques
        # sharing the same orbitals can be batched into uniform 32-clique blocks.
        keys = np.zeros(len(p_idx), dtype=np.uint64)

        for col in range(m):
            keys = (keys << np.uint64(8)) | orbs_m[:, col]

        order = np.argsort(keys, kind="stable")
        keys_s = keys[order]
        mems_s = mems_m[order]
        grp_starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
        grp_ends = np.r_[grp_starts[1:], len(keys_s)]
        grp_lens = grp_ends - grp_starts

        u_firsts, u_counts, u_chunks = [], [], []
        u_base = 0
        pool_chunks = []

        for gs, ge, gl in zip(grp_starts, grp_ends, grp_lens):
            if gl < UNIFORM_MIN:
                pool_chunks.append(mems_s[gs:ge])
            else:
                for s in range(0, int(gl), 32):
                    u_firsts.append(u_base + s)
                    u_counts.append(min(32, int(gl) - s))

                u_chunks.append(mems_s[gs:ge])
                u_base += int(gl)

        if u_chunks:
            out[(m, False)] = (
                np.asarray(u_firsts, np.int32),
                np.asarray(u_counts, np.int32),
                np.ascontiguousarray(np.concatenate(u_chunks, axis=0).reshape(-1)),
            )

        if pool_chunks:
            pooled = np.ascontiguousarray(
                np.concatenate(pool_chunks, axis=0).reshape(-1)
            )
            n_cl = pooled.size // m
            p_firsts = np.arange(0, n_cl, 32, dtype=np.int32)
            p_counts = np.minimum(32, n_cl - p_firsts).astype(np.int32)
            out[(m, True)] = (p_firsts, p_counts, pooled)

    return out


def mixed_table(bf, bc, mem, m, coefficients_by_pair, orbitals):
    """Build the host coefficient table for pooled (mixed-signature) RSL blocks."""
    orb = ((mem >> np.uint64(32)) & np.uint64(0xFF)).astype(np.int64).reshape(-1, m)
    ii, jj = np.triu_indices(m, 1)
    offs = np.zeros((len(bf), m * (m - 1) // 2, 32), np.int64)
    valid = np.zeros((len(bf), 1, 32), bool)

    for bi in range(len(bf)):
        c = int(bc[bi])
        o = orb[bf[bi] : bf[bi] + c]
        offs[bi, :, :c] = (o[:, ii] * orbitals + o[:, jj]).T
        valid[bi, 0, :c] = True

    table = coefficients_by_pair[:, offs] * valid[None]
    return np.ascontiguousarray(table.transpose(1, 0, 2, 3))


def _mixed_table_device(first, count, members, width, coefficients, orbitals):
    """Build the device coefficient table for pooled (mixed-signature) RSL blocks."""
    import cupy

    from .kernel_launch import rsl_coefficients

    coefficients = cupy.ascontiguousarray(coefficients, dtype=cupy.float64)
    pairs = coefficients.size // (orbitals * orbitals)
    table = cupy.empty(
        (len(first), pairs, width * (width - 1) // 2, 32), dtype=cupy.float64
    )
    rsl_coefficients(
        first.data.ptr,
        count.data.ptr,
        members.data.ptr,
        coefficients.data.ptr,
        width,
        orbitals,
        pairs,
        len(first),
        table.data.ptr,
        cupy.cuda.get_current_stream().ptr,
    )
    return table


def build_plan(
    cross,
    panel_row,
    n_rows,
    n_src_rows,
    n_src_cols,
    budget_bytes,
    alpha_strings,
    num_alpha,
    with_rsl=True,
    rsl_cache=None,
):
    """Construct the device LBG and optional RSL launch plan within ``budget_bytes``."""
    import cupy  # noqa: PLC0415

    if cross.transposed:
        raise ValueError("LBG is for sources that are not transposed")

    host = {
        k: cupy.asnumpy(getattr(cross, k))
        for k in ("edge_words", "group_offsets", "group_pairs", "tile_group_offsets")
    }
    words, goff, gpair = retile(
        host["edge_words"],
        host["group_offsets"],
        host["group_pairs"],
        host["tile_group_offsets"],
        cross.tile_rows,
    )
    sb, se, sp = segments(goff, gpair)
    columns = int((words & np.uint64(0xFFFFFFFF)).max()) + 1 if len(words) else 0

    start = cross.bucket_start
    per_parent = []

    for b in range(len(start) - 1):
        nmax = 8 + 4 * b
        out_stride = 8 * ((nmax + 7) // 8)
        per_parent.append((columns * panel_row(b) + n_rows * out_stride, out_stride))

    budget = budget_bytes // 8
    buckets = []

    for b in range(len(start) - 1):
        count = int(start[b + 1]) - int(start[b])

        if count == 0:
            continue

        doubles, out_stride = per_parent[b]
        per = count if not budget else max(1, min(count, budget // doubles))
        buckets.append(
            LbgBucket(b, int(start[b]), count, panel_row(b), out_stride, per)
        )

    lbg_doubles = max(
        (bk.per_launch * per_parent[bk.bucket][0] for bk in buckets), default=0
    )
    rsl, rsl_doubles, stats = (
        [],
        0,
        dict(lbg_words=int(len(words)), segments=int(len(sb)), columns=columns),
    )

    if with_rsl and cross.residual_edges:
        try:
            tasks = cupy.asnumpy(cross.tasks).reshape(-1, 3)

            if not np.array_equal(tasks[:, 0], np.arange(len(tasks))):
                raise ValueError("RSL needs one residual task per output row, in order")

            if rsl_cache is not None and "entries" in rsl_cache:
                cached_entries = rsl_cache["entries"]

                if "error" in rsl_cache:
                    raise ValueError(rsl_cache["error"])
            else:
                if cross.residual_order is None:
                    residual_order = None
                else:
                    residual_order = cupy.asnumpy(cross.residual_order)

                groups = small_cliques(
                    alpha_strings,
                    cupy.asnumpy(cross.residual_off),
                    cupy.asnumpy(cross.residual_lengths),
                    cupy.asnumpy(cross.residual_pack),
                    residual_order,
                    num_alpha,
                )
                cached_entries = []

                if groups:
                    orbitals = int(cross.orbitals)

                    for (m, mixed), (bf, bc, mem) in sorted(groups.items()):
                        first, count, members = (
                            cupy.asarray(bf),
                            cupy.asarray(bc),
                            cupy.asarray(mem),
                        )

                        if mixed:
                            table = _mixed_table_device(
                                first, count, members, m, cross.coefficients, orbitals
                            )
                        else:
                            table = None

                        cached_entries.append(
                            (
                                m,
                                first,
                                count,
                                members,
                                table,
                                len(bf),
                            )
                        )

                if rsl_cache is not None:
                    rsl_cache["entries"] = cached_entries

            for m, d_bf, d_bc, d_mem, table, num_blocks in cached_entries:
                per_block = n_src_rows * m * 32

                if not budget:
                    per = num_blocks
                else:
                    per = max(1, min(num_blocks, budget // per_block))

                rsl.append(RslGroup(m, d_bf, d_bc, d_mem, table, num_blocks, per))
                rsl_doubles = max(rsl_doubles, per * per_block)

            if rsl:
                rsl_blocks = {}

                for g in rsl:
                    if g.coef_table is not None:
                        tag = "x"
                    else:
                        tag = "u"

                    rsl_blocks[f"{g.members_per_clique}{tag}"] = g.num_blocks

                stats.update(
                    rsl_blocks=rsl_blocks,
                    rsl_table_mb=sum(
                        g.coef_table.nbytes for g in rsl if g.coef_table is not None
                    )
                    / 2**20,
                )
        except ValueError as error:
            if rsl_cache is not None and "entries" not in rsl_cache:
                rsl_cache["entries"] = []
                rsl_cache["error"] = str(error)

            stats["rsl_unavailable"] = str(error)[:120]

    stats.update(
        lbg_launches=sum(-(-bk.count // bk.per_launch) for bk in buckets),
        rsl_launches=sum(-(-g.num_blocks // g.per_launch) for g in rsl),
    )
    return LbgPlan(
        cupy.asarray(words),
        cupy.asarray(sb),
        cupy.asarray(se),
        cupy.asarray(sp),
        int(len(sb)),
        columns,
        tuple(buckets),
        tuple(rsl),
        int(n_src_rows),
        max(lbg_doubles, rsl_doubles),
        stats,
    )
