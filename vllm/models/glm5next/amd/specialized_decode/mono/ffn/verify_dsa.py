# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: B023, SIM102
# Adapted from the stage closures of kernel.py in this package.
"""Sparse-attention stages of an MTP verify step (`tpr` rows a request) of the
Flash layer kernel, where they differ from the plain launch's. They are traced
inside the kernel body of `kernel.py`, which hands them the names they use from
there (`c`)."""

from functools import partial

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.glm5next.amd.specialized_decode.mono.arch import GFX942
from vllm.models.glm5next.amd.specialized_decode.mono.config import (
    EPS,
    FP8_MAX,
    HIDDEN,
    INDEX_DIM,
    INDEX_EPS,
    INDEX_HEADS,
    KPOOL,
    KV_LORA,
    NOPE_DIM,
    Q_LORA,
    TOPK_POOLS,
    TOPK_TOKENS,
    V_DIM,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
    N_QKV,
    N_QKV_FP8,
    POOLS_PER_TASK,
    QB_TILE,
    QKV_TILE,
    ROW_POOL_SLOT,
    ROW_POS,
    ROW_SLOT,
    ROW_TAIL_SLOT,
    UK_TILE,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
    row_groups,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_rows import (
    each_row_group,
    oproj,
    row_of,
    rows_at_once,
    run_row_groups,
    stage_rows,
)
from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
    BLOCKS,
    CM_DEV,
    THREADS,
    WAVES,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import exp as _exp
from vllm.models.glm5next.amd.specialized_decode.mono.ops import (
    fp8_pack4,
    mfma_f8f8_k128,
    read_lane_i32,
    traced,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsq as _rsq
from vllm.models.glm5next.amd.specialized_decode.mono.ops import rsrc as _rsrc
from vllm.models.glm5next.amd.specialized_decode.mono.ops import uniform as _uniform
from vllm.models.glm5next.amd.specialized_decode.mono.ops import xred as _xred

# the kernel-body names these stages take from `c`
DSA_NAMES = (
    "IDX_BT INDEX_K_MAX INDEX_Q_MAX IQW_SCALE IQ_KP KVX MAXP MH O8 QB8 QB_ROWS QKV8 "
    "QR S SEL_BINS SEL_CAP SEL_CHUNK SEL_ITEMS X_WORDS base bf16_round block_sum "
    "div emit_out fwht128 get2_many getf_many keys kv_fp8 lane ld_bf16 ld_f32 "
    "ld_i32 lds_ld lds_st mb misc n_sel outs poll poll_issue proj_unit put put2 "
    "put_bf red row_word stamp start start_at tid tpr ue8m0_quant unit_rm v4f wave "
    "xs"
)
XW = HIDDEN // 2
QW8 = INDEX_DIM // 4  # words of one head's FP8 query


@traced
def dsa_cache(c, tv, t32):
    """KV RMSNorm -> MLA cache; index k LayerNorm; kpool update: one task a
    request, its rows in position order."""
    INDEX_K_MAX, KVX, S = c["INDEX_K_MAX"], c["KVX"], c["S"]
    bf16_round, block_sum, div = c["bf16_round"], c["block_sum"], c["div"]
    fwht128, getf_many, kv_fp8 = c["fwht128"], c["getf_many"], c["kv_fp8"]
    lane, ld_bf16, ld_f32, lds_ld = c["lane"], c["ld_bf16"], c["ld_f32"], c["lds_ld"]
    lds_st, mb, misc, put = c["lds_st"], c["mb"], c["misc"], c["put"]
    row_word, stamp, start, tid = c["row_word"], c["stamp"], c["start"], c["tid"]
    tpr, ue8m0_quant, wave, xs = c["tpr"], c["ue8m0_quant"], c["wave"], c["xs"]
    NREQ = S // tpr
    # kpool tail ring slots a request: vLLM's ``Glm5NextTailCache`` size for
    # tpr - 1 draft tokens
    TAIL_RING = KPOOL * (1 << ((KPOOL + tpr - 1 + KPOOL - 1) // KPOOL - 1).bit_length())
    KVB = t32["kv_block_tokens"]
    KVE = tv["kv_block_elems"]
    IPB = t32["idx_block_pools"]
    IBB = t32["idx_block_bytes"]
    TAIL_BLK = t32["tail_block_elems"]
    TAIL_GATE = t32["tail_gate_elems"]
    TAIL_BLOCKS = t32["tail_blocks"]
    r_gkv = _rsrc(tv["g_kv"])
    r_lnw, r_lnb = _rsrc(tv["ln_w"]), _rsrc(tv["ln_b"])
    r_ape = _rsrc(tv["ape"])
    # a request's rows in position order: a draft that completes a pool
    # takes the earlier drafts' (k, gate) from this task, older tokens from
    # the ring; its own then goes to ring slot pos % TAIL_RING
    for tq in range(start("cache"), NREQ, BLOCKS):
        s0 = fx.Int32(tq) * tpr
        kns, grs = [], []
        # every row's inputs come from earlier stages: one wait for all
        d = fx.min(tid, INDEX_DIM - 1)
        pre = getf_many(
            [(mb("kva"), (s0 + j) * KV_LORA + tid) for j in range(tpr)]
            + [(mb("ik"), (s0 + j) * INDEX_DIM + d) for j in range(tpr)]
            + [(mb("ig"), (s0 + j) * INDEX_DIM + d) for j in range(tpr)]
        )
        for jr in range_constexpr(tpr):
            s = s0 + jr
            stamp("cache")
            pos = row_word(s, ROW_POS)
            slot = row_word(s, ROW_SLOT)
            pslot = row_word(s, ROW_POOL_SLOT)
            tslot = row_word(s, ROW_TAIL_SLOT)
            g = ld_bf16(r_gkv, tid)
            lk = tid < INDEX_DIM
            lnw, lnb = ld_f32(r_lnw, d), ld_f32(r_lnb, d)
            kv, kraw, graw = pre[jr], pre[tpr + jr], pre[2 * tpr + jr]
            rstd = _rsq(block_sum(kv * kv) * (1.0 / KV_LORA) + EPS)
            row_off = fx.Int64(slot // KVB) * KVE + fx.Int64((slot % KVB) * KV_LORA)
            if const_expr(kv_fp8):
                # vLLM's write: the bf16 normed row / k_scale, to e4m3
                # (round to nearest even, saturating at 448), four a thread
                lds_st(xs, KVX + tid, bf16_round(kv * rstd * g))
                gpu.barrier()
                ks = ld_f32(_rsrc(tv["k_scale"]), 0)
                e4 = [
                    fx.min(
                        fx.max(div(lds_ld(xs, KVX + tid * 4 + i), ks), -FP8_MAX),
                        FP8_MAX,
                    )
                    for i in range(4)
                ]
                if (slot >= 0) & (tid < KV_LORA // 4):
                    bo.buffer_store(
                        fp8_pack4(*e4), _rsrc(tv["kv_cache"] + row_off), tid
                    )
            else:
                if slot >= 0:
                    bo.buffer_store(
                        fx.Float32(kv * rstd * g).to(fx.BFloat16),
                        _rsrc(tv["kv_cache"] + row_off * fx.Int64(2)),
                        tid,
                    )
            mean = block_sum(lk.select(kraw, fx.Float32(0.0))) * (1.0 / INDEX_DIM)
            cen = lk.select(kraw - mean, fx.Float32(0.0))
            var = block_sum(cen * cen) * (1.0 / INDEX_DIM)
            kn = bf16_round(cen * _rsq(var + INDEX_EPS) * lnw + lnb)
            kns.append(kn)
            grs.append(graw)
            ppos = fx.max(pos, 0)
            phase = ppos % KPOOL
            tblk = fx.max(tslot, 0) // TAIL_RING
            tail_ok = tslot >= 0
            if const_expr(GFX942):
                # as vLLM: a slot outside the tail cache reads block 0 and
                # stashes nothing
                tail_ok = tail_ok & (tblk < TAIL_BLOCKS)
                tblk = tail_ok.select(tblk, fx.Int32(0))
            # vLLM's caches can be views of pools past 4 GB: a 64-bit base
            r_tail = _rsrc(
                tv["tail_cache"] + fx.Int64(tblk) * fx.Int64(TAIL_BLK) * fx.Int64(2)
            )
            complete = (pos >= 0) & (pslot >= 0) & (phase == KPOOL - 1)
            if complete:
                if lk:
                    sj, kj = [], []
                    for i in range_constexpr(KPOOL - 1):
                        back = KPOOL - 1 - i
                        if const_expr(jr - back >= 0):
                            sj.append(grs[jr - back])
                            kj.append(kns[jr - back])
                        else:
                            ring = ((ppos - back) % TAIL_RING) * INDEX_DIM + d
                            sj.append(ld_bf16(r_tail, ring + TAIL_GATE))
                            kj.append(ld_bf16(r_tail, ring))
                    sj.append(graw)
                    kj.append(kn)
                    sj = [
                        sj[i] + ld_f32(r_ape, i * INDEX_DIM + d) for i in range(KPOOL)
                    ]
                    mx = sj[0]
                    for i in range_constexpr(1, KPOOL):
                        mx = fx.max(mx, sj[i])
                    num = fx.Float32(0.0)
                    den = fx.Float32(0.0)
                    for i in range_constexpr(KPOOL):
                        p = _exp(sj[i] - mx)
                        den = den + p
                        num = num + kj[i] * p
                    lds_st(xs, d, bf16_round(div(num, den)))
                gpu.barrier()
                if wave == 0:
                    x0, x1 = fwht128(lds_ld(xs, lane), lds_ld(xs, lane + 64))
                    q0, q1, kscale = ue8m0_quant(
                        bf16_round(x0), bf16_round(x1), INDEX_K_MAX
                    )
                    lds_st(xs, INDEX_DIM + lane, q0)
                    lds_st(xs, INDEX_DIM + lane + 64, q1)
                    if lane == 0:
                        lds_st(misc, 0, kscale)
                gpu.barrier()
                r_icache = _rsrc(
                    tv["idx_cache"] + fx.Int64(pslot // IPB) * fx.Int64(IBB)
                )
                poff = pslot % IPB
                if tid < INDEX_DIM // 4:
                    d4 = tid * 4
                    word = fp8_pack4(
                        *[lds_ld(xs, INDEX_DIM + d4 + j) for j in range(4)]
                    )
                    # 16-pool x 16-byte tiles (a block holds 16 n pools)
                    byte = (
                        (poff // 16) * (16 * INDEX_DIM)
                        + (d4 // 16) * 256
                        + (poff % 16) * 16
                        + d4 % 16
                    )
                    bo.buffer_store(word, r_icache, byte // 4)
                if tid == 0:
                    bo.buffer_store(
                        lds_ld(misc, 0),
                        r_icache,
                        IPB * INDEX_DIM // 4 + poff,
                    )
            if (pos >= 0) & tail_ok & lk:
                e = (ppos % TAIL_RING) * INDEX_DIM + d
                bo.buffer_store(kn.to(fx.BFloat16), r_tail, e)
                bo.buffer_store(graw.to(fx.BFloat16), r_tail, e + TAIL_GATE)
            # a verify step's later rows take the earlier rows' (k, gate)
            # from registers, not the caches: release once after the
            # request's last row, not after each
            if const_expr(jr == tpr - 1):
                fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="agent")
                gpu.barrier()
                if tid == 0:
                    for j in range_constexpr(tpr):
                        put(mb("kv_ready"), s0 + j, fx.Int32(1))


@traced
def dsa_iscore(c, tv, t32):
    """Pool scores of a verify step's rows, the way gfx942's plain launch
    scores when a row has at most a task a workgroup (`dsa_iscore_rows`): a
    workgroup reads its tile of every row before the queries arrive. Here
    for any model length (a workgroup takes its tile of every 65,536 pools in
    turn) and any width (`ISC_AT_ONCE` rows at a time, each group's tiles on
    other workgroups)."""
    IDX_BT, MAXP, QR, S, X_WORDS = c["IDX_BT"], c["MAXP"], c["QR"], c["S"], c["X_WORDS"]
    base, lane, ld_f32, ld_i32 = c["base"], c["lane"], c["ld_f32"], c["ld_i32"]
    lds_ld, lds_st, mb, poll = c["lds_ld"], c["lds_st"], c["mb"], c["poll"]
    put, row_word, stamp, start_at = c["put"], c["row_word"], c["stamp"], c["start_at"]
    tid, v4f, wave, xs = c["tid"], c["v4f"], c["wave"], c["xs"]
    # rows the scorer takes at once: their queries in X, their pools in registers
    ISC_AT_ONCE = min(S, 6, X_WORDS // (QR + INDEX_HEADS))
    IPB = t32["idx_block_pools"]
    IBB = t32["idx_block_bytes"]
    r_ibt = _rsrc(tv["idx_block_table"])
    g4, e_w = lane // 16, lane % 16
    NQW = QR // THREADS
    tile0 = start_at(base["uk"])
    sets = row_groups(S, ISC_AT_ONCE)
    for gi in range_constexpr(len(sets)):
        first, count = sets[gi]
        # a group's tiles go to other workgroups than the group before's: a
        # history of fewer tiles than workgroups leaves the rest idle
        mine = tile0
        if const_expr(gi > 0):
            mine = (tile0 + gi * (BLOCKS // len(sets))) & (BLOCKS - 1)
        for j in range_constexpr(-(-MAXP // (POOLS_PER_TASK * BLOCKS))):
            tile = mine if j == 0 else mine + j * BLOCKS
            rows = []
            for s in range_constexpr(first, first + count):
                pos = row_word(s, ROW_POS)
                n_pools = (pos >= TOPK_TOKENS).select((pos + 1) // KPOOL, fx.Int32(0))
                rows.append(
                    (
                        n_pools,
                        tile,
                        tile * POOLS_PER_TASK < n_pools,
                        row_word(s, IDX_BT),
                    )
                )
            any_live = rows[0][2]
            for s in range_constexpr(1, count):
                any_live = any_live | rows[s][2]
            if any_live:
                stamp("iscore")
                groups = []
                for s in range_constexpr(first, first + count):
                    n_pools, tile, live, bt = rows[s - first]
                    for half in range_constexpr(POOLS_PER_TASK // (16 * WAVES)):
                        p0 = tile * POOLS_PER_TASK + (half * WAVES + wave) * 16
                        bw = ld_i32(
                            r_ibt,
                            live.select(
                                bt * t32["idx_bt_stride"]
                                + fx.min(p0, n_pools - 1) // IPB,
                                fx.Int32(0),
                            ),
                        )
                        groups.append((s, p0, bw))
                # the pools this launch completed are in the cache
                poll([(mb("kv_ready"), s, 1) for s in range(first, first + count)])
                fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="agent")
                loaded = []
                for s, p0, bw in groups:
                    n_pools, live = rows[s - first][0], rows[s - first][2]
                    r_blk = bo.create_buffer_resource_from_addr(
                        tv["idx_cache"] + fx.Int64(_uniform(bw)) * fx.Int64(IBB),
                        num_records_bytes=live.select(IBB, fx.Int32(0)),
                    )
                    po = fx.min(p0 + e_w, n_pools - 1) % IPB
                    b0 = (po // 16) * (16 * INDEX_DIM) + (2 * g4) * 256 + (po % 16) * 16
                    kw = [
                        fx.Vector(
                            bo.buffer_load(r_blk, bb // 4, vec_width=4, dtype=T.i32)
                        )
                        for bb in (b0, b0 + 256)
                    ]
                    pw = p0 + 4 * g4 + e_w
                    ksc = ld_f32(
                        r_blk, IPB * INDEX_DIM // 4 + fx.min(pw, n_pools - 1) % IPB
                    )
                    loaded.append((s, pw, kw, ksc))
                # FP8 queries -> LDS words n * QR + h * QW8 .. of the group's
                # row n, weights after them
                for s in range_constexpr(first, first + count):
                    if rows[s - first][2]:
                        got = poll(
                            [
                                (mb("iq8"), s * QR + tid + i * THREADS, 1)
                                for i in range(NQW)
                            ]
                            + [
                                (
                                    mb("iqw"),
                                    s * INDEX_HEADS + fx.min(tid, INDEX_HEADS - 1),
                                    1,
                                )
                            ]
                        )
                        for i in range_constexpr(NQW):
                            lds_st(
                                xs,
                                (s - first) * QR + tid + i * THREADS,
                                got[i][0].bitcast(fx.Float32),
                            )
                        if tid < INDEX_HEADS:
                            lds_st(
                                xs,
                                ISC_AT_ONCE * QR + (s - first) * INDEX_HEADS + tid,
                                got[NQW][0].bitcast(fx.Float32),
                            )
                gpu.barrier()
                for s, pw, kw, ksc in loaded:
                    a = fx.Vector.from_elements(
                        [kw[h][e] for h in range(2) for e in range(4)], fx.Int32
                    )
                    parts = [fx.Float32(0.0) for _ in range(4)]
                    for hh in range_constexpr(INDEX_HEADS // 16):
                        hq = hh * 16 + e_w
                        qb = [
                            fx.Vector(
                                fx.ptr_load(
                                    xs + ((s - first) * QR + hq * QW8 + 8 * g4 + 4 * h),
                                    result_type=v4f,
                                )
                            ).bitcast(fx.Int32)
                            for h in range(2)
                        ]
                        b = fx.Vector.from_elements(
                            [qb[h][e] for h in range(2) for e in range(4)],
                            fx.Int32,
                        )
                        dot = mfma_f8f8_k128(a, b, fx.Vector.filled(4, 0.0, fx.Float32))
                        w_h = lds_ld(
                            xs, ISC_AT_ONCE * QR + (s - first) * INDEX_HEADS + hq
                        )
                        for e in range_constexpr(4):
                            parts[e] = parts[e] + fx.max(dot[e], fx.Float32(0.0)) * w_h
                    for off in (1, 2, 4, 8):
                        parts = [_xred(v, off, lambda x, y: x + y) for v in parts]
                    val = parts[0]
                    for e in range_constexpr(1, 4):
                        val = (e_w == e).select(parts[e], val)
                    if (e_w < 4) & (pw < rows[s - first][0]):
                        put(mb("iscores"), s * MAXP + pw, val * ksc)
                gpu.barrier()


@traced
def dsa_qkv_fp8(c, tv, t32):
    """q_a | kv_a (FP8 or bf16): one task a 16-row tile, the step's rows in
    groups."""
    QKV8, bf16_round, mb, n_sel = c["QKV8"], c["bf16_round"], c["mb"], c["n_sel"]
    proj_unit, put, stamp, start = c["proj_unit"], c["put"], c["stamp"], c["start"]
    wave = c["wave"]
    FRONT_ROWS = rows_at_once(c, HIDDEN)
    r_wqkv, r_sqkv = _rsrc(tv["w_qkv"]), _rsrc(tv["s_qkv"])
    QKV_CPW = HIDDEN // (128 if QKV8 else 64) // WAVES
    for t in range(start("qkv_a"), N_QKV_FP8, BLOCKS):
        t = fx.Int32(t)
        stamp("qkv_a")
        row0 = t * QKV_TILE

        def u8(kb):
            return proj_unit(
                QKV8,
                r_wqkv,
                r_sqkv,
                row0,
                wave * QKV_CPW + kb,
                HIDDEN,
                Q_LORA + KV_LORA,
                n_sel(FRONT_ROWS) * XW,
            )

        pre = [u8(kb) for kb in range(4)]

        def emit_qkv(rl, n, v):
            row = row0 + rl
            v = bf16_round(v)
            if row < Q_LORA:
                put(mb("qa"), n * Q_LORA + row, v)
            else:
                put(mb("kva"), n * KV_LORA + row - Q_LORA, v)

        run_row_groups(
            c,
            FRONT_ROWS,
            lambda first, count: stage_rows(c, mb("a_in"), HIDDEN, first, count),
            u8,
            QKV_CPW,
            4,
            pre,
            emit_qkv,
        )
        gpu.barrier()


@traced
def dsa_qkv_bf16(c, tv, t32):
    """The indexer's wk | weights_proj | kpool gate (bf16): one task a 16-row tile,
    the step's rows in groups."""
    base, bf16_round, mb, n_sel = c["base"], c["bf16_round"], c["mb"], c["n_sel"]
    put, stamp, start_at, unit_rm = c["put"], c["stamp"], c["start_at"], c["unit_rm"]
    wave = c["wave"]
    FRONT_ROWS = rows_at_once(c, HIDDEN)
    N_IK = (INDEX_DIM + INDEX_HEADS) // QKV_TILE
    IDX_CPW = HIDDEN // 64 // WAVES
    for tb in range(start_at(base["qkv_a"] + N_QKV_FP8), N_QKV - N_QKV_FP8, BLOCKS):
        tb = fx.Int32(tb)
        stamp("qkv_a")
        in_ik = tb < N_IK
        r_wb = _rsrc(in_ik.select(tv["w_idx"], tv["w_gate"]))
        lrow0 = in_ik.select(tb, tb - N_IK) * QKV_TILE
        nrows = in_ik.select(fx.Int32(INDEX_DIM + INDEX_HEADS), fx.Int32(INDEX_DIM))

        def ub(kb):
            kc = wave * IDX_CPW + kb
            b_word = n_sel(FRONT_ROWS) * XW + kc * 32
            return unit_rm(r_wb, lrow0, kc, HIDDEN, nrows, b_word)

        pre = [ub(kb) for kb in range(4)]

        def emit_idx(rl, n, v):
            row = tb * QKV_TILE + rl
            if row < INDEX_DIM:
                put(mb("ik"), n * INDEX_DIM + row, bf16_round(v))
            elif row < INDEX_DIM + INDEX_HEADS:
                put(mb("iw"), n * INDEX_HEADS + row - INDEX_DIM, v)
            else:
                put(
                    mb("ig"),
                    n * INDEX_DIM + row - INDEX_DIM - INDEX_HEADS,
                    bf16_round(v),
                )

        run_row_groups(
            c,
            FRONT_ROWS,
            lambda first, count: stage_rows(c, mb("a_in"), HIDDEN, first, count),
            ub,
            IDX_CPW,
            4,
            pre,
            emit_idx,
        )
        gpu.barrier()


@traced
def dsa_q_b(c, tv, t32):
    """q_b (FP8 or bf16): two 16-row tiles a task, the step's rows in groups."""
    QB8, QB_ROWS, S, emit_out = c["QB8"], c["QB_ROWS"], c["S"], c["emit_out"]
    lds_ld, mb, n_sel, outs = c["lds_ld"], c["mb"], c["n_sel"], c["outs"]
    proj_unit, put_bf, stamp = c["proj_unit"], c["put_bf"], c["stamp"]
    start, tid, wave = c["start"], c["tid"], c["wave"]
    QA_ROWS = rows_at_once(c, Q_LORA)
    r_wqb, r_sqb = _rsrc(tv["w_qb"]), _rsrc(tv["s_qb"])
    QB_CPW = Q_LORA // (128 if QB8 else 64) // (WAVES // 2)
    for t in range(start("q_b"), QB_ROWS // QB_TILE, BLOCKS):
        t = fx.Int32(t)
        stamp("q_b")
        row0 = t * QB_TILE + (wave // 4) * 16

        def u_qb(kb):
            return proj_unit(
                QB8,
                r_wqb,
                r_sqb,
                row0,
                (wave % 4) * QB_CPW + kb,
                Q_LORA,
                QB_ROWS,
                n_sel(QA_ROWS) * (Q_LORA // 2),
            )

        QB_AHEAD = min(QB_CPW, 4)
        pre = [u_qb(kb) for kb in range(QB_AHEAD)]
        run_row_groups(
            c,
            QA_ROWS,
            lambda first, count: stage_rows(c, mb("q_an"), Q_LORA, first, count),
            u_qb,
            QB_CPW,
            QB_AHEAD,
            pre,
            emit_out(QB_TILE),
            2,
        )
        gpu.barrier()
        if tid < S * QB_TILE // 4:
            s = tid // (QB_TILE // 4)
            r = (tid % (QB_TILE // 4)) * 4
            put_bf(
                mb("q_nope"),
                s * QB_ROWS + t * QB_TILE + r,
                [lds_ld(outs, s * QB_TILE + r + j) for j in range(4)],
            )
        gpu.barrier()


@traced
def index_q_finish(c, head, acc, first, count):
    """Rows first .. first + count - 1 of a head, their products in `acc`."""
    INDEX_Q_MAX, IQW_SCALE = c["INDEX_Q_MAX"], c["IQW_SCALE"]
    bf16_round, fwht128, getf_many = c["bf16_round"], c["fwht128"], c["getf_many"]
    lane, lds_ld, lds_st, mb = c["lane"], c["lds_ld"], c["lds_st"], c["mb"]
    put, tid, ue8m0_quant, wave = c["put"], c["tid"], c["ue8m0_quant"], c["wave"]
    xs = c["xs"]
    gpu.barrier()
    # C[r][n] sits in lane n + 16 (r // 4), element r % 4
    if lane % 16 < count:
        for e in range_constexpr(4):
            lds_st(
                xs,
                (lane % 16) * INDEX_DIM + wave * 16 + 4 * (lane // 16) + e,
                bf16_round(acc[e]),
            )
    gpu.barrier()
    # a wave a row, WAVES rows at a time
    for n0 in range_constexpr(0, count, WAVES):
        n = wave if n0 == 0 else n0 + wave
        if n < count:
            x0, x1 = fwht128(
                lds_ld(xs, n * INDEX_DIM + lane),
                lds_ld(xs, n * INDEX_DIM + lane + 64),
            )
            q0, q1, qscale = ue8m0_quant(bf16_round(x0), bf16_round(x1), INDEX_Q_MAX)
            lds_st(xs, (count + n) * INDEX_DIM + lane, q0)
            lds_st(xs, (count + n) * INDEX_DIM + lane + 64, q1)
            w_h = getf_many([(mb("iw"), row_of(first, n) * INDEX_HEADS + head)])[0]
            if lane == 0:
                put(
                    mb("iqw"),
                    row_of(first, n) * INDEX_HEADS + head,
                    w_h * qscale * IQW_SCALE,
                )
    gpu.barrier()
    if tid < count * INDEX_DIM // 4:
        s = tid // (INDEX_DIM // 4)
        j = tid % (INDEX_DIM // 4)
        q8 = (count + s) * INDEX_DIM + 4 * j
        put(
            mb("iq8"),
            (row_of(first, s) * INDEX_HEADS + head) * (INDEX_DIM // 4) + j,
            fp8_pack4(*[lds_ld(xs, q8 + i) for i in range(4)]),
        )
    gpu.barrier()


@traced
def dsa_index_q(c, tv, t32):
    """Index q (bf16, a K part of a head a task): wq_b, Hadamard, ue8m0 FP8 and
    the head weight, the step's rows in groups."""
    IQ_KP, get2_many, lane, mb = c["IQ_KP"], c["get2_many"], c["lane"], c["mb"]
    n_sel, put2, stamp, start = c["n_sel"], c["put2"], c["stamp"], c["start"]
    unit_rm, wave = c["unit_rm"], c["wave"]
    QA_ROWS = rows_at_once(c, Q_LORA)
    r_wiq = _rsrc(tv["w_iq"])
    IQ_CPW = Q_LORA // 64 // IQ_KP
    for t in range(start("index_q"), INDEX_HEADS * IQ_KP, BLOCKS):
        head = fx.Int32(t) if IQ_KP == 1 else fx.Int32(t) // IQ_KP
        kp = 0 if IQ_KP == 1 else fx.Int32(t) % IQ_KP
        kc0 = 0 if IQ_KP == 1 else kp * IQ_CPW
        stamp("index_q")
        row0 = head * INDEX_DIM + wave * 16

        def u_iq(kb):
            return unit_rm(
                r_wiq,
                row0,
                kc0 + kb,
                Q_LORA,
                INDEX_HEADS * INDEX_DIM,
                n_sel(QA_ROWS) * (Q_LORA // 2) + (kc0 + kb) * 32,
            )

        pre = [u_iq(kb) for kb in range(4)]

        def finish(first, count, acc):
            if const_expr(IQ_KP == 1):
                index_q_finish(c, head, acc, first, count)
                return
            # K parts 1.. hand their partials to part 0, which adds them in order
            part = (
                (row_of(first, n_sel(count)) * INDEX_HEADS + head)
                * (IQ_KP - 1)
                * INDEX_DIM
                + wave * 16
                + 4 * (lane // 16)
            )
            if kp > 0:
                if lane % 16 < count:
                    at = part + (kp - 1) * INDEX_DIM
                    put2(mb("iq_part"), at, acc[0], acc[1])
                    put2(mb("iq_part"), at + 2, acc[2], acc[3])
            if kp == 0:
                got = get2_many(
                    [
                        (mb("iq_part"), part + k * INDEX_DIM + 2 * j)
                        for k in range(IQ_KP - 1)
                        for j in range(2)
                    ]
                )
                for k in range_constexpr(IQ_KP - 1):
                    acc = [acc[e] + got[2 * k + e // 2][e % 2] for e in range(4)]
                index_q_finish(c, head, acc, first, count)

        each_row_group(
            c,
            QA_ROWS,
            lambda first, count: stage_rows(c, mb("q_an"), Q_LORA, first, count),
            u_iq,
            IQ_CPW,
            4,
            pre,
            finish,
        )


@traced
def dsa_uk(c, tv, t32):
    """Absorbed query q_lat = W_UK^T q_nope: 128 latent rows a task, the step's
    rows in groups."""
    MH, QB_ROWS, lane, lds_st = c["MH"], c["QB_ROWS"], c["lane"], c["lds_st"]
    mb, n_sel, poll, put_bf = c["mb"], c["n_sel"], c["poll"], c["put_bf"]
    stamp, start, tid, unit_rm = c["stamp"], c["start"], c["tid"], c["unit_rm"]
    wave, xs = c["wave"], c["xs"]
    r_wuk = _rsrc(tv["w_uk"])
    UK_CPW = NOPE_DIM // 64
    UK_PER_HEAD = KV_LORA // UK_TILE
    UK_ROWS = rows_at_once(c, NOPE_DIM)
    for t in range(start("uk"), MH * UK_PER_HEAD, BLOCKS):
        t = fx.Int32(t)
        stamp("uk")
        head = t // UK_PER_HEAD
        row0 = t * UK_TILE + wave * 16

        def u_uk(kb):
            return unit_rm(
                r_wuk,
                row0,
                kb,
                NOPE_DIM,
                MH * KV_LORA,
                n_sel(UK_ROWS) * (NOPE_DIM // 2) + kb * 32,
            )

        pre = [u_uk(kb) for kb in range(UK_CPW)]

        def stage_q_nope(first, count):
            NQN = count * NOPE_DIM // 4
            for i in range_constexpr((NQN + THREADS - 1) // THREADS):
                q = tid if i == 0 else tid + i * THREADS
                if q < NQN:
                    n = q // (NOPE_DIM // 4)
                    k4 = (q % (NOPE_DIM // 4)) * 4
                    v = poll(
                        [
                            (
                                mb("q_nope"),
                                (row_of(first, n) * QB_ROWS + head * NOPE_DIM + k4)
                                // 2,
                                2,
                            )
                        ]
                    )[0]
                    for j in range_constexpr(2):
                        lds_st(
                            xs,
                            n * (NOPE_DIM // 2) + k4 // 2 + j,
                            v[j].bitcast(fx.Float32),
                        )

        def put_q_lat(first, count, acc):
            if lane % 16 < count:
                put_bf(
                    mb("q_lat"),
                    (row_of(first, lane % 16) * MH + head) * KV_LORA
                    + (t % UK_PER_HEAD) * UK_TILE
                    + wave * 16
                    + 4 * (lane // 16),
                    [acc[e] for e in range(4)],
                )

        each_row_group(c, UK_ROWS, stage_q_nope, u_uk, UK_CPW, UK_CPW, pre, put_q_lat)
        gpu.barrier()


@traced
def dsa_oproj(c, tv, t32):
    """o_proj (FP8 or bf16) partial -> every peer, the step's rows in groups."""
    MH, O8, n_sel, proj_unit = c["MH"], c["O8"], c["n_sel"], c["proj_unit"]
    r_wo, r_so = _rsrc(tv["w_o"]), _rsrc(tv["s_o"])
    OK = MH * V_DIM
    O8_CPW = OK // (128 if O8 else 64) // WAVES
    oproj(
        c,
        lambda row0, kc: proj_unit(
            O8,
            r_wo,
            r_so,
            row0,
            kc,
            OK,
            HIDDEN,
            n_sel(rows_at_once(c, OK)) * (OK // 2),
        ),
        OK,
        O8_CPW,
        min(4, O8_CPW),
    )


@traced
def dsa_iselect(c, tv, t32):
    """Top-512 pools of a row (one CTA a row), then the 2048 attended tokens:
    the pools' tokens and the row's tail tokens past the last complete pool;
    when there is a tail, the last positions of the last selected pool (one of
    the lowest-scored) make room for it. The plain launch's select with its
    candidates in the histogram's words of X, which the threshold bin no longer
    needs."""
    MAXP, S, SEL_BINS, SEL_CAP = c["MAXP"], c["S"], c["SEL_BINS"], c["SEL_CAP"]
    SEL_CHUNK, SEL_ITEMS, keys = c["SEL_CHUNK"], c["SEL_ITEMS"], c["keys"]
    lane, lds_ld, lds_st, mb = c["lane"], c["lds_ld"], c["lds_st"], c["mb"]
    poll, poll_issue, put, red = c["poll"], c["poll_issue"], c["put"], c["red"]
    row_word, stamp, start, tid = c["row_word"], c["stamp"], c["start"], c["tid"]
    wave, xs = c["wave"], c["xs"]
    hist = fx.recast_iter(fx.Int32, xs)
    r_scores = _rsrc(mb("iscores"))
    r_sel = _rsrc(mb("tok_sel"))

    def radix_key(bits):
        return (bits >= 0).select(bits ^ fx.Int32(-(2**31)), ~bits)

    def select_digit(shift, prefix, remain):
        digit = 255 - fx.min(tid, 255)
        cnt = (tid < 256).select(lds_ld(keys, digit), fx.Int32(0))
        inclusive = fx.coop.warp_inclusive_scan(cnt, fx.ReductionOp.ADD, width=64)
        wave_total = read_lane_i32(inclusive, 63)
        if (wave < 4) & (lane == 63):
            lds_st(keys, 256 + wave, wave_total)
        gpu.barrier()
        before_wave = fx.Int32(0)
        for w in range_constexpr(4):
            before_wave = before_wave + (wave > w).select(
                lds_ld(keys, 256 + w), fx.Int32(0)
            )
        above = before_wave + inclusive - cnt
        hit = (tid < 256) & (above < remain) & (above + cnt >= remain)
        gpu.barrier()
        if hit:
            lds_st(keys, 256, fx.Int32(prefix | (fx.Uint32(digit) << shift)))
            lds_st(keys, 257, remain - above)
        gpu.barrier()
        return fx.Uint32(lds_ld(keys, 256)), lds_ld(keys, 257)

    for t in range(start("iselect"), S, BLOCKS):
        s = fx.Int32(t)
        stamp("iselect")
        pos = row_word(s, ROW_POS)
        if pos >= TOPK_TOKENS:
            bound = (pos + 1) // KPOOL
            count = fx.Int32(TOPK_POOLS)
            n_chunks = (bound + SEL_CHUNK - 1) // SEL_CHUNK

            def chunk_items(chunk):
                return [
                    chunk * SEL_CHUNK + tid * SEL_ITEMS + j
                    for j in range_constexpr(SEL_ITEMS)
                ]

            def load_keys(items):
                """Keys of consecutive item pairs, two (value, tag) pairs a load."""
                out = []
                for j in range_constexpr(0, len(items), 2):
                    w = fx.Vector(
                        bo.buffer_load(
                            r_scores,
                            (s * MAXP + fx.min(items[j], MAXP - 2)) * 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    out += [
                        fx.Uint32(radix_key(w[0])),
                        fx.Uint32(radix_key(w[2])),
                    ]
                return out

            def key_specs(items):
                return [
                    (mb("iscores"), s * MAXP + fx.min(i, bound - 1), 1) for i in items
                ]

            def load_raw(items):
                return [
                    fx.Vector(
                        bo.buffer_load(
                            r_scores,
                            (s * MAXP + fx.min(items[j], MAXP - 2)) * 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for j in range(0, len(items), 2)
                ]

            def raw_keys(ws):
                return [fx.Uint32(radix_key(w[e])) for w in ws for e in (0, 2)]

            def clear_hist():
                for b in range_constexpr(SEL_BINS // THREADS):
                    lds_st(hist, tid + b * THREADS, fx.Int32(0))
                gpu.barrier()

            def select_wide(shift, prefix, remain):
                """The 12-bit digit at `shift` holding the remain-th largest
                key: (prefix with it, keys still needed, keys in that bin)."""
                per = SEL_BINS // THREADS
                cs = [lds_ld(hist, SEL_BINS - 1 - (tid * per + j)) for j in range(per)]
                local = cs[0]
                for n in cs[1:]:
                    local = local + n
                inclusive = fx.coop.warp_inclusive_scan(
                    local, fx.ReductionOp.ADD, width=64
                )
                wave_total = read_lane_i32(inclusive, 63)
                if lane == 63:
                    lds_st(keys, 256 + wave, wave_total)
                gpu.barrier()
                running = inclusive - local
                for w in range_constexpr(WAVES):
                    running = running + (wave > w).select(
                        lds_ld(keys, 256 + w), fx.Int32(0)
                    )
                for j in range_constexpr(per):
                    digit = SEL_BINS - 1 - (tid * per + j)
                    hit = (running < remain) & (running + cs[j] >= remain)
                    if hit:
                        lds_st(
                            keys,
                            280,
                            fx.Int32(prefix | (fx.Uint32(digit) << shift)),
                        )
                        lds_st(keys, 281, remain - running)
                        lds_st(keys, 282, cs[j])
                    running = running + cs[j]
                gpu.barrier()
                return (
                    fx.Uint32(lds_ld(keys, 280)),
                    lds_ld(keys, 281),
                    lds_ld(keys, 282),
                )

            def scan_pair(first_flags, second_flags, parity):
                """Exclusive block offsets of two flag lists in one scan
                (running bases double-buffered by `parity`)."""
                local = fx.Int32(0)
                local_offsets = []
                for a, b in zip(first_flags, second_flags):
                    local_offsets.append(local)
                    local = (
                        local
                        + a.select(fx.Int32(1), fx.Int32(0))
                        + b.select(fx.Int32(1 << 16), fx.Int32(0))
                    )
                inclusive = fx.coop.warp_inclusive_scan(
                    local, fx.ReductionOp.ADD, width=64
                )
                slot = 256 + parity * WAVES
                if lane == 63:
                    lds_st(keys, slot + wave, read_lane_i32(inclusive, 63))
                gpu.barrier()
                before = fx.Int32(0)
                total = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    wave_count = lds_ld(keys, slot + w)
                    before = before + (wave > w).select(wave_count, fx.Int32(0))
                    total = total + wave_count
                thread_base = before + inclusive - local
                base_a = lds_ld(keys, 272 + parity * 2)
                base_b = lds_ld(keys, 273 + parity * 2)
                offs = [thread_base + o for o in local_offsets]
                n_a = total & fx.Int32(0xFFFF)
                n_b = total >> 16
                if tid == 0:
                    lds_st(keys, 272 + (1 - parity) * 2, base_a + n_a)
                    lds_st(keys, 273 + (1 - parity) * 2, base_b + n_b)
                return (
                    [base_a + (o & fx.Int32(0xFFFF)) for o in offs],
                    [base_b + (o >> 16) for o in offs],
                )

            def set_bases(a, b):
                if tid == 0:
                    lds_st(keys, 272, a)
                    lds_st(keys, 273, b)
                gpu.barrier()

            def gather(chunk, valid, item_keys, values, threshold, out_gt, remain):
                """Keys above `threshold` append to red from the running
                base; the first `remain` ties fill red[out_gt:]."""
                gt = [v & (k > threshold) for v, k in zip(valid, item_keys)]
                eq = [v & (k == threshold) for v, k in zip(valid, item_keys)]
                gt_offsets, eq_offsets = scan_pair(gt, eq, chunk & 1)
                for j in range_constexpr(len(values)):
                    if gt[j]:
                        lds_st(red, gt_offsets[j], values[j].bitcast(fx.Float32))
                    if eq[j] & (eq_offsets[j] < remain):
                        lds_st(
                            red,
                            out_gt + eq_offsets[j],
                            values[j].bitcast(fx.Float32),
                        )

            def publish_all():
                """red[0 .. 512) holds the pools; write the row's tokens."""
                gpu.barrier()
                tail_n = (pos + 1) - bound * KPOOL
                keep = TOPK_TOKENS - tail_n
                for b in range_constexpr(TOPK_TOKENS // THREADS):
                    j = tid + b * THREADS
                    pool = lds_ld(red, j // KPOOL).bitcast(fx.Int32)
                    tok = (j < keep).select(
                        pool * KPOOL + j % KPOOL, bound * KPOOL + (j - keep)
                    )
                    bo.buffer_store(
                        tok,
                        r_sel,
                        s * TOPK_TOKENS + j,
                        cache_modifier=CM_DEV,
                    )

            def candidates(level, prefix, remain, n_cand):
                """Keys above the `level` bin go to red, the bin's to X over the
                histogram."""
                set_bases(fx.Int32(0), fx.Int32(0))

                def cand_chunk(chunk, items, item_keys):
                    high = [
                        (i < bound) & ((k >> level) > (prefix >> level))
                        for i, k in zip(items, item_keys)
                    ]
                    same = [
                        (i < bound) & ((k >> level) == (prefix >> level))
                        for i, k in zip(items, item_keys)
                    ]
                    win_offsets, cand_offsets = scan_pair(high, same, chunk & 1)
                    for j in range_constexpr(SEL_ITEMS):
                        if high[j]:
                            lds_st(
                                red,
                                win_offsets[j],
                                items[j].bitcast(fx.Float32),
                            )
                        at = cand_offsets[j] * 2
                        if same[j]:
                            lds_st(xs, at, item_keys[j].bitcast(fx.Float32))
                            lds_st(xs, at + 1, items[j].bitcast(fx.Float32))

                nxt = load_raw(chunk_items(fx.Int32(0)))
                for chunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                    chunk = fx.Int32(chunk)
                    item_keys = raw_keys(nxt)
                    nxt = load_raw(chunk_items(chunk + 1))
                    cand_chunk(chunk, chunk_items(chunk), item_keys)
                gpu.barrier()
                n_win = count - remain

                def cand_pass(shift, mask, prefix, remain):
                    if tid < 256:
                        lds_st(keys, tid, fx.Int32(0))
                    gpu.barrier()
                    for ci in range(tid, n_cand, fx.Int32(THREADS)):
                        key = fx.Uint32(lds_ld(xs, fx.Int32(ci) * 2).bitcast(fx.Int32))
                        if (key & fx.Uint32(mask)) == prefix:
                            digit = fx.Int32((key >> shift) & fx.Uint32(255))
                            fx.atomic_add(
                                keys + digit,
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                    gpu.barrier()
                    return select_digit(shift, prefix, remain)

                if const_expr(level == 20):
                    prefix, remain = cand_pass(12, 0xFFF00000, prefix, remain)
                    prefix, remain = cand_pass(4, 0xFFFFF000, prefix, remain)
                    prefix, remain = cand_pass(0, 0xFFFFFFF0, prefix, remain)
                else:
                    prefix, remain = cand_pass(0, 0xFFFFFF00, prefix, remain)
                set_bases(n_win, fx.Int32(0))
                out_gt = count - remain
                n_cand_chunks = (n_cand + SEL_CHUNK - 1) // SEL_CHUNK
                for chunk in range(fx.Int32(0), n_cand_chunks, fx.Int32(1)):
                    chunk = fx.Int32(chunk)
                    idx = chunk_items(chunk)
                    safe = [fx.min(ci, n_cand - 1) for ci in idx]
                    gather(
                        chunk,
                        [ci < n_cand for ci in idx],
                        [
                            fx.Uint32(lds_ld(xs, ci * 2).bitcast(fx.Int32))
                            for ci in safe
                        ],
                        [lds_ld(xs, ci * 2 + 1).bitcast(fx.Int32) for ci in safe],
                        prefix,
                        out_gt,
                        remain,
                    )
                publish_all()

            def full_radix():
                """Byte-wise radix over every key, when the threshold bin
                overflows LDS."""

                def radix_pass(shift, prefix_mask, prefix, remain):
                    if tid < 256:
                        lds_st(keys, tid, fx.Int32(0))
                    gpu.barrier()
                    for chunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                        items = chunk_items(fx.Int32(chunk))
                        item_keys = load_keys(items)
                        for j in range_constexpr(SEL_ITEMS):
                            key = item_keys[j]
                            if (items[j] < bound) & (
                                (key & fx.Uint32(prefix_mask)) == prefix
                            ):
                                digit = fx.Int32((key >> shift) & fx.Uint32(255))
                                fx.atomic_add(
                                    keys + digit,
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                    gpu.barrier()
                    return select_digit(shift, prefix, remain)

                prefix, remain = radix_pass(24, 0, fx.Uint32(0), count)
                prefix, remain = radix_pass(16, 0xFF000000, prefix, remain)
                prefix, remain = radix_pass(8, 0xFFFF0000, prefix, remain)
                prefix, remain = radix_pass(0, 0xFFFFFF00, prefix, remain)
                set_bases(fx.Int32(0), fx.Int32(0))
                out_gt = count - remain
                for chunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                    chunk = fx.Int32(chunk)
                    items = chunk_items(chunk)
                    gather(
                        chunk,
                        [i < bound for i in items],
                        load_keys(items),
                        items,
                        prefix,
                        out_gt,
                        remain,
                    )
                publish_all()

            def lane_items(chunk):
                return [
                    chunk * SEL_CHUNK + j * THREADS + tid
                    for j in range_constexpr(SEL_ITEMS)
                ]

            clear_hist()
            # the next chunk's scores load while this one is counted
            nxt = poll_issue(key_specs(lane_items(fx.Int32(0))))
            for chunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                items = lane_items(fx.Int32(chunk))
                vals = poll(key_specs(items), first=nxt)
                nxt = poll_issue(key_specs(lane_items(fx.Int32(chunk) + 1)))
                for j in range_constexpr(SEL_ITEMS):
                    if items[j] < bound:
                        fx.atomic_add(
                            hist + fx.Int32(fx.Uint32(radix_key(vals[j][0])) >> 20),
                            fx.Int32(1),
                            syncscope="workgroup",
                        )
            gpu.barrier()
            p12, r12, c12 = select_wide(20, fx.Uint32(0), count)
            if c12 <= SEL_CAP:
                candidates(20, p12, r12, c12)
            if c12 > SEL_CAP:
                clear_hist()
                for chunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                    items = chunk_items(fx.Int32(chunk))
                    item_keys = load_keys(items)
                    for j in range_constexpr(SEL_ITEMS):
                        k = item_keys[j]
                        if (items[j] < bound) & ((k >> 20) == (p12 >> 20)):
                            fx.atomic_add(
                                hist + fx.Int32((k >> 8) & fx.Uint32(0xFFF)),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                gpu.barrier()
                p24, r24, c24 = select_wide(8, p12, r12)
                if c24 <= SEL_CAP:
                    candidates(8, p24, r24, c24)
                if c24 > SEL_CAP:
                    full_radix()
            fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="agent")
            gpu.barrier()
            if tid == 0:
                put(mb("tok_ready"), s, fx.Int32(1))


def cache(c):
    """A verify step's cache stage, for the plain launch's `dsa_cache`."""
    return partial(dsa_cache, c)


def projections(c):
    """A wide launch's projection stages (`verify_layout`), for the plain launch's
    `dsa_qkv_fp8`, `dsa_qkv_bf16`, `dsa_q_b`, `dsa_index_q`, `dsa_uk` and
    `dsa_oproj`: their tasks with the step's rows in groups (`verify_rows`)."""
    stages = dsa_qkv_fp8, dsa_qkv_bf16, dsa_q_b, dsa_index_q, dsa_uk, dsa_oproj
    return [partial(stage, c) for stage in stages]


def pools(c):
    """A wide launch's pool scoring and pool select, for the plain launch's
    `dsa_iscore` and `dsa_iselect`."""
    return partial(dsa_iscore, c), partial(dsa_iselect, c)
