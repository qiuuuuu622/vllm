# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert parallelism load balancer (EPLB) for vLLM.

This module implements the core rearrangement algorithm.

The rearrangement algorithm is adapted from
[DeepSeek EPLB](https://github.com/deepseek-ai/eplb).

Please find at [#12](https://github.com/deepseek-ai/EPLB/issues/12) an example
on how the EPLB algorithm works.
"""

import numpy as np
import torch

from vllm import envs

from .abstract import AbstractEplbPolicy, EplbStats


class DefaultEplbPolicy(AbstractEplbPolicy):
    @classmethod
    def balanced_packing(
        cls, weight: np.ndarray, num_packs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack n weighted objects to m packs, such that each bin contains exactly
        n/m objects and the weights of all packs are as balanced as possible.

        Args:
            weight: [X, n], the weight of each item
            num_packs: number of packs

        Returns:
            pack_index: [X, n], the pack index of each item
            rank_in_pack: [X, n], the rank of the item in the pack

        """
        num_layers, num_groups = weight.shape
        assert num_groups % num_packs == 0
        groups_per_pack = num_groups // num_packs

        if groups_per_pack == 1:
            pack_index = np.tile(np.arange(num_groups, dtype=np.int64), (num_layers, 1))
            rank_in_pack = np.zeros_like(pack_index, dtype=np.int64)
            return pack_index, rank_in_pack

        # Sort and get indices in descending order
        indices = np.argsort(-weight, axis=-1)

        pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
        rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)

        pack_weights = np.zeros((num_layers, num_packs), dtype=np.float64)
        pack_items = np.zeros((num_layers, num_packs), dtype=np.int64)

        # Run the packing algorithm
        for layer_idx in range(num_layers):
            weights_row = pack_weights[layer_idx]
            items_row = pack_items[layer_idx]

            for group in indices[layer_idx]:
                # Pick the lightest pack; full packs are masked out by inf.
                pack = int(np.argmin(weights_row))

                pack_index[layer_idx, group] = pack
                rank_in_pack[layer_idx, group] = items_row[pack]
                weights_row[pack] += weight[layer_idx, group]
                items_row[pack] += 1
                if items_row[pack] == groups_per_pack:
                    # Mark as unavailable for future selections.
                    weights_row[pack] = np.inf

        return pack_index, rank_in_pack

    @classmethod
    def _balanced_packing_capacities(
        cls, weight: np.ndarray, capacities: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack `n` weighted objects into `len(capacities)` bins with exact
        per-bin capacities summing to `n` (supports uneven Draft waves e.g.
        `(4, 3)` for `E_local=7`)."""
        num_layers, num_groups = weight.shape
        num_packs = len(capacities)
        assert num_packs >= 2 and sum(capacities) == num_groups
        if len(set(capacities)) == 1:
            return cls.balanced_packing(weight, num_packs)

        indices = np.argsort(-weight, axis=-1)
        pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
        rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)
        pack_weights = np.zeros((num_layers, num_packs), dtype=np.float64)
        pack_items = np.zeros((num_layers, num_packs), dtype=np.int64)

        for layer_idx in range(num_layers):
            weights_row = pack_weights[layer_idx]
            items_row = pack_items[layer_idx]
            for group in indices[layer_idx]:
                pack = int(np.argmin(weights_row))
                pack_index[layer_idx, group] = pack
                rank_in_pack[layer_idx, group] = items_row[pack]
                weights_row[pack] += weight[layer_idx, group]
                items_row[pack] += 1
                if items_row[pack] == capacities[pack]:
                    weights_row[pack] = np.inf

        return pack_index, rank_in_pack

    @classmethod
    def pack_waves_minmax(
        cls,
        tokens_per_phy: np.ndarray,
        pphy2phy: np.ndarray,
        num_layers: int,
        num_nodes: int,
        num_gpus: int,
        wave_caps: tuple[int, ...],
        *,
        target_shares_3w: tuple[float, float, float] = (0.29, 0.39, 0.32),
        max_cross_gpu_iters: int = 40,
    ) -> np.ndarray:
        """Cross-GPU wave-level min-max packing with Reverse-LPT shaping
        (``Cold-W0 / Hot-W1 / Cool-W2`` for uniform 3-wave pipelines).

        Operates on Step-3 post-GPU-packing assignments ``pphy2phy`` of shape
        ``[num_layers * num_nodes, phy_per_node]`` and returns an updated
        ``pphy2phy`` of identical shape that:
        1. Preserves every node's exact multiset of physical experts (strictly
           intra-node bijection, zero cross-node leakage).
        2. Preserves ``wave_caps`` slot layout (e.g. ``6+6+6``) and never
           increases any layer's max per-GPU total load above Step-3's
           ``orig_max_gpu``.
        3. For uniform 3-wave pipelines (``wave_caps = (c, c, c)``, ``c >= 2``),
           routes each GPU's hottest experts into the fully overlapped middle
           wave ``W1`` while flattening exposed head ``W0`` (dispatch) and tail
           ``W2`` (combine) across all ``num_gpus`` GPUs.
        4. Minimizes the cross-GPU weighted critical-path wave peak sum
           ``sum_w crit_w[w] * max_r L(r, w)`` via deterministic intra-GPU and
           intra-node cross-GPU 1-swaps.
        """
        num_waves = len(wave_caps)
        phy_per_gpu = sum(wave_caps)
        gpus_per_node = num_gpus // num_nodes
        if num_waves < 2 or phy_per_gpu <= 1 or num_gpus <= 0:
            return pphy2phy

        starts = np.zeros(num_waves, dtype=np.int64)
        acc = 0
        for wi, wc in enumerate(wave_caps):
            starts[wi] = acc
            acc += wc
        ends = starts + np.array(wave_caps, dtype=np.int64)

        p2p_all = pphy2phy.reshape(num_layers, num_gpus, phy_per_gpu).copy()
        w_all = (
            np.take_along_axis(tokens_per_phy, pphy2phy, axis=1)
            .reshape(num_layers, num_gpus, phy_per_gpu)
            .astype(np.float64, copy=True)
        )

        is_uniform_3w = (
            num_waves == 3 and len(set(wave_caps)) == 1 and wave_caps[0] >= 2
        )
        if is_uniform_3w:
            base_shares = np.array(target_shares_3w, dtype=np.float64)
            base_shares /= base_shares.sum()
            # Route hottest experts to W1 (middle) -> W2 (tail) -> W0 (head)
            wave_prio = (1, 2, 0)
            # Emphasize exposed W0 dispatch and W2 combine peaks
            crit_w = np.array([1.25, 1.0, 1.15], dtype=np.float64)
        else:
            base_shares = np.array(wave_caps, dtype=np.float64) / float(phy_per_gpu)
            wave_prio = tuple(range(num_waves))
            crit_w = np.ones(num_waves, dtype=np.float64)

        def _top3_for_col(
            col: np.ndarray,
        ) -> tuple[float, int, float, int, float]:
            """Return (max1, idx1, max2, idx2, max3) in O(R) without allocations."""
            m1 = m2 = m3 = -1.0
            i1 = i2 = -1
            for r_idx in range(col.shape[0]):
                v = float(col[r_idx])
                if v > m1:
                    m3 = m2
                    m2, i2 = m1, i1
                    m1, i1 = v, r_idx
                elif v > m2:
                    m3 = m2
                    m2, i2 = v, r_idx
                elif v > m3:
                    m3 = v
            return m1, i1, m2, i2, m3

        def _other_max_excl1(
            top3: tuple[float, int, float, int, float], excl: int
        ) -> float:
            m1, i1, m2, _, _ = top3
            return m2 if excl == i1 else m1

        def _other_max_excl2(
            top3: tuple[float, int, float, int, float], e1: int, e2: int
        ) -> float:
            m1, i1, m2, i2, m3 = top3
            if i1 != e1 and i1 != e2:
                return m1
            if i2 != e1 and i2 != e2:
                return m2
            return m3

        for layer_idx in range(num_layers):
            wl = w_all[layer_idx]
            pl = p2p_all[layer_idx]
            gpu_totals = wl.sum(axis=1)
            mean_gpu = float(gpu_totals.mean())
            if mean_gpu <= 0.0:
                continue
            orig_max_gpu = float(gpu_totals.max())
            eps = 1e-9 * max(mean_gpu, 1.0)

            # Adaptive target shares when a single super-hot expert exceeds
            # base_shares[1] * mean_gpu so W1 absorbs the spike cleanly.
            shares = base_shares.copy()
            if is_uniform_3w:
                max_single = float(wl.max())
                if max_single > shares[1] * mean_gpu:
                    w1_t = min(0.50, max_single / mean_gpu + 0.03)
                    rem = 1.0 - w1_t
                    shares = np.array([rem * 0.47, w1_t, rem * 0.53], dtype=np.float64)
            targets = shares * mean_gpu

            # Step 1: Deterministic Reverse-LPT per GPU targeting global targets
            new_wl = np.empty_like(wl)
            new_pl = np.empty_like(pl)
            wave_loads = np.zeros((num_gpus, num_waves), dtype=np.float64)
            for r in range(num_gpus):
                order = np.argsort(-wl[r], kind="stable")
                w_sum = np.zeros(num_waves, dtype=np.float64)
                w_cnt = np.zeros(num_waves, dtype=np.int64)
                for idx in order:
                    wt = float(wl[r, idx])
                    best_w = -1
                    best_score = np.inf
                    for w in wave_prio:
                        if w_cnt[w] >= wave_caps[w]:
                            continue
                        sc = (w_sum[w] + wt) / max(float(targets[w]), 1e-12)
                        if sc < best_score - 1e-12:
                            best_score = sc
                            best_w = w
                    pos = int(starts[best_w] + w_cnt[best_w])
                    new_wl[r, pos] = wt
                    new_pl[r, pos] = pl[r, idx]
                    w_sum[best_w] += wt
                    w_cnt[best_w] += 1
                wave_loads[r] = w_sum

            # Step 2: Fast vectorized intra-GPU 1-swap pulling waves toward
            # global cluster targets (asymmetric penalty on above-target peaks).
            for r in range(num_gpus):
                w_sum = wave_loads[r]
                row_w = new_wl[r]
                row_p = new_pl[r]
                for _ in range(12):
                    best_delta = -eps
                    best_swap: tuple[int, int, int, int] | None = None
                    for wa in range(num_waves):
                        sa, ea = int(starts[wa]), int(ends[wa])
                        da = float(w_sum[wa] - targets[wa])
                        cwa = float(crit_w[wa])
                        pa = cwa * (2.0 if da > 0.0 else 1.0)
                        slice_a = row_w[sa:ea]
                        for wb in range(wa + 1, num_waves):
                            sb, eb = int(starts[wb]), int(ends[wb])
                            db = float(w_sum[wb] - targets[wb])
                            cwb = float(crit_w[wb])
                            pb = cwb * (2.0 if db > 0.0 else 1.0)
                            old_c = pa * da * da + pb * db * db
                            diff = slice_a[:, None] - row_w[None, sb:eb]
                            nda = da - diff
                            ndb = db + diff
                            npa = np.where(nda > 0.0, cwa * 2.0, cwa)
                            npb = np.where(ndb > 0.0, cwb * 2.0, cwb)
                            delta_mat = (npa * nda * nda + npb * ndb * ndb) - old_c
                            fidx = int(np.argmin(delta_mat))
                            dmin = float(delta_mat.ravel()[fidx])
                            if dmin < best_delta:
                                best_delta = dmin
                                ia, ib = divmod(fidx, wave_caps[wb])
                                best_swap = (wa, wb, sa + ia, sb + ib)
                    if best_swap is None:
                        break
                    wa, wb, i1, i2 = best_swap
                    v1, v2 = float(row_w[i1]), float(row_w[i2])
                    row_w[i1], row_w[i2] = v2, v1
                    p1, p2 = int(row_p[i1]), int(row_p[i2])
                    row_p[i1], row_p[i2] = p2, p1
                    w_sum[wa] += v2 - v1
                    w_sum[wb] += v1 - v2

            # Step 3: Cross-GPU wave-level min-max optimization using O(1) top-3
            # peak tracking (zero per-swap mask allocations).
            gpu_sums = wave_loads.sum(axis=1)
            min_gain = 1e-7 * mean_gpu
            for _ in range(max_cross_gpu_iters):
                top3_by_w = [_top3_for_col(wave_loads[:, w]) for w in range(num_waves)]
                w_max_vec = np.array([t[0] for t in top3_by_w], dtype=np.float64)
                w_mean_vec = np.maximum(wave_loads.mean(axis=0), 1e-12)
                imbalance_score = crit_w * (w_max_vec / w_mean_vec)

                improved = False
                for w_star_np in np.argsort(-imbalance_score, kind="stable"):
                    w_star = int(w_star_np)
                    cur_max, r_max, _, _, _ = top3_by_w[w_star]
                    if r_max < 0:
                        continue
                    s_w, e_w = int(starts[w_star]), int(ends[w_star])
                    slice_rmax = new_wl[r_max, s_w:e_w]
                    cw_star = float(crit_w[w_star])
                    other_max_w1_single = (
                        _other_max_excl1(top3_by_w[w_star], r_max)
                        if num_gpus > 1
                        else 0.0
                    )

                    best_gain = min_gain
                    best_action: tuple | None = None

                    # (a) Intra-GPU peak shaving on straggler GPU r_max
                    for w2 in range(num_waves):
                        if w2 == w_star:
                            continue
                        s2, e2 = int(starts[w2]), int(ends[w2])
                        diff = slice_rmax[:, None] - new_wl[r_max, None, s2:e2]
                        new_w1 = cur_max - diff
                        new_w2 = float(wave_loads[r_max, w2]) + diff
                        other_max_w2 = (
                            _other_max_excl1(top3_by_w[w2], r_max)
                            if num_gpus > 1
                            else 0.0
                        )
                        new_gmax1 = np.maximum(other_max_w1_single, new_w1)
                        new_gmax2 = np.maximum(other_max_w2, new_w2)
                        gain = cw_star * (cur_max - new_gmax1) + float(crit_w[w2]) * (
                            float(w_max_vec[w2]) - new_gmax2
                        )
                        if is_uniform_3w and w_star == 1 and w2 == 0:
                            gain = np.where(new_w2 <= new_w1, gain, -1.0)
                        fidx = int(np.argmax(gain))
                        gval = float(gain.ravel()[fidx])
                        if gval > best_gain:
                            best_gain = gval
                            ia, ib = divmod(fidx, wave_caps[w2])
                            best_action = (
                                "intra",
                                r_max,
                                w_star,
                                w2,
                                s_w + ia,
                                s2 + ib,
                            )

                    # (b) Intra-node cross-GPU 1-swap (keeps locality & orig_max_gpu)
                    if gpus_per_node > 1:
                        node_id = r_max // gpus_per_node
                        n_lo = node_id * gpus_per_node
                        n_hi = n_lo + gpus_per_node
                        g1_cur = float(gpu_sums[r_max])
                        for r2 in range(n_lo, n_hi):
                            if r2 == r_max:
                                continue
                            g2_cur = float(gpu_sums[r2])
                            rest_max_w1 = (
                                _other_max_excl2(top3_by_w[w_star], r_max, r2)
                                if num_gpus > 2
                                else 0.0
                            )
                            r2_w1_val = float(wave_loads[r2, w_star])
                            for w2 in range(num_waves):
                                s2, e2 = int(starts[w2]), int(ends[w2])
                                diff = slice_rmax[:, None] - new_wl[r2, None, s2:e2]
                                valid = (
                                    (diff > eps)
                                    & (g1_cur - diff <= orig_max_gpu + eps)
                                    & (g2_cur + diff <= orig_max_gpu + eps)
                                )
                                if not np.any(valid):
                                    continue
                                new_w1 = cur_max - diff
                                new_w2 = float(wave_loads[r2, w2]) + diff
                                if w2 == w_star:
                                    new_gmax1 = np.maximum(
                                        rest_max_w1, np.maximum(new_w1, new_w2)
                                    )
                                    gain = cw_star * (cur_max - new_gmax1)
                                else:
                                    rest_max_w2 = (
                                        _other_max_excl2(top3_by_w[w2], r_max, r2)
                                        if num_gpus > 2
                                        else 0.0
                                    )
                                    other_w1 = max(rest_max_w1, r2_w1_val)
                                    other_w2 = max(
                                        rest_max_w2, float(wave_loads[r_max, w2])
                                    )
                                    new_gmax1 = np.maximum(other_w1, new_w1)
                                    new_gmax2 = np.maximum(other_w2, new_w2)
                                    gain = cw_star * (cur_max - new_gmax1) + float(
                                        crit_w[w2]
                                    ) * (float(w_max_vec[w2]) - new_gmax2)
                                    if is_uniform_3w and w2 == 0:
                                        valid &= (
                                            new_w2 <= float(wave_loads[r2, 1]) + eps
                                        )
                                scores = np.where(valid, gain, -1.0)
                                fidx = int(np.argmax(scores))
                                gval = float(scores.ravel()[fidx])
                                if gval > best_gain:
                                    best_gain = gval
                                    ia, ib = divmod(fidx, wave_caps[w2])
                                    best_action = (
                                        "cross",
                                        r_max,
                                        r2,
                                        w_star,
                                        w2,
                                        s_w + ia,
                                        s2 + ib,
                                    )

                    if best_action is not None:
                        if best_action[0] == "intra":
                            _, r, wa, wb, i1, i2 = best_action
                            v1, v2 = float(new_wl[r, i1]), float(new_wl[r, i2])
                            new_wl[r, i1], new_wl[r, i2] = v2, v1
                            p1, p2 = int(new_pl[r, i1]), int(new_pl[r, i2])
                            new_pl[r, i1], new_pl[r, i2] = p2, p1
                            wave_loads[r, wa] += v2 - v1
                            wave_loads[r, wb] += v1 - v2
                        else:
                            _, r1, r2, wa, wb, i1, i2 = best_action
                            v1, v2 = float(new_wl[r1, i1]), float(new_wl[r2, i2])
                            new_wl[r1, i1], new_wl[r2, i2] = v2, v1
                            p1, p2 = int(new_pl[r1, i1]), int(new_pl[r2, i2])
                            new_pl[r1, i1], new_pl[r2, i2] = p2, p1
                            wave_loads[r1, wa] += v2 - v1
                            wave_loads[r2, wb] += v1 - v2
                            gpu_sums[r1] += v2 - v1
                            gpu_sums[r2] += v1 - v2
                        improved = True
                        break
                if not improved:
                    break

            p2p_all[layer_idx] = new_pl

        return p2p_all.reshape(pphy2phy.shape)

    @classmethod
    def replicate_experts(
        cls, weight: np.ndarray, num_phy: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replicate `num_log` experts to `num_phy` replicas, such that the maximum
        load of all replicas is minimized.

        Args:
            weight: [X, num_log]
            num_phy: total number of experts after replication

        Returns:
            phy2log: [X, num_phy], logical expert id of each physical expert
            logcnt: [X, num_log], number of replicas for each logical expert

        """
        n, num_log = weight.shape
        num_redundant = num_phy - num_log
        assert num_redundant >= 0
        phy2log = np.tile(np.arange(num_phy, dtype=np.int64), (n, 1))
        logcnt = np.ones((n, num_log), dtype=np.int64)
        arangen = np.arange(n, dtype=np.int64)
        for i in range(num_log, num_phy):
            redundant_indices = np.argmax(weight / logcnt, axis=-1)
            phy2log[:, i] = redundant_indices
            logcnt[arangen, redundant_indices] += 1
        return phy2log, logcnt

    @staticmethod
    def _greedy_max_weight_assignment(score: np.ndarray) -> np.ndarray:
        """Deterministic greedy fallback when SciPy is unavailable."""
        n = score.shape[0]
        if n <= 1:
            return np.arange(n, dtype=np.int64)
        order = sorted(
            ((int(score[i, j]), -i, -j, i, j) for i in range(n) for j in range(n)),
            reverse=True,
        )
        perm = np.full(n, -1, dtype=np.int64)
        used_new = np.zeros(n, dtype=bool)
        assigned = 0
        for _, _, _, old_i, new_j in order:
            if perm[old_i] == -1 and not used_new[new_j]:
                perm[old_i] = new_j
                used_new[new_j] = True
                assigned += 1
                if assigned == n:
                    break
        return perm

    @classmethod
    def _solve_max_weight_assignment(cls, score: np.ndarray) -> np.ndarray:
        """Return `perm` where `perm[old_idx] = new_idx` maximizes total score."""
        n = score.shape[0]
        if n <= 1:
            return np.arange(n, dtype=np.int64)
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            return cls._greedy_max_weight_assignment(score)
        row_ind, col_ind = linear_sum_assignment(-score)
        perm = np.empty(n, dtype=np.int64)
        perm[row_ind] = col_ind
        return perm

    @staticmethod
    def _overlap_score_matrix(
        old_bins: np.ndarray,
        new_bins: np.ndarray,
        *,
        prefer_unique: bool,
    ) -> np.ndarray:
        """Compute `(n, n)` overlap score between `old_bins[i]` and `new_bins[j]`.

        Each bin holds logical expert IDs (`< 0` ignored). When `prefer_unique`
        is True, maximizes unique-expert overlap first (minimizing remote P2P
        receives) and breaks ties with multiset slot overlap (minimizing local
        HBM copies). Otherwise maximizes multiset expert-replica overlap.
        """
        n = old_bins.shape[0]
        if old_bins.size == 0 or new_bins.size == 0:
            return np.zeros((n, n), dtype=np.int64)
        max_id = max(int(old_bins.max()), int(new_bins.max()))
        if max_id < 0:
            return np.zeros((n, n), dtype=np.int64)

        num_experts = max_id + 1
        old_cnt = np.zeros((n, num_experts), dtype=np.int64)
        new_cnt = np.zeros((n, num_experts), dtype=np.int64)
        for i in range(n):
            valid_old = old_bins[i][old_bins[i] >= 0]
            if valid_old.size:
                old_cnt[i] = np.bincount(valid_old, minlength=num_experts)
            valid_new = new_bins[i][new_bins[i] >= 0]
            if valid_new.size:
                new_cnt[i] = np.bincount(valid_new, minlength=num_experts)

        multiset = np.empty((n, n), dtype=np.int64)
        for i in range(n):
            multiset[i] = np.minimum(old_cnt[i], new_cnt).sum(axis=-1)

        if not prefer_unique:
            return multiset

        old_has = (old_cnt > 0).astype(np.int64)
        new_has = (new_cnt > 0).astype(np.int64)
        unique_overlap = old_has @ new_has.T
        slot_tie_scale = int(new_bins.shape[1]) + 1
        return unique_overlap * slot_tie_scale + multiset

    @classmethod
    def match_bins_min_migration(
        cls,
        phy2log: np.ndarray,
        old_phy2log: np.ndarray,
        num_nodes: int,
        num_gpus: int,
    ) -> np.ndarray:
        """Losslessly permute new node bins and within-node GPU bins to
        maximize expert-slot overlap against `old_phy2log`.

        Preserves per-node group locality, every GPU's exact expert multiset
        and wave layout, and the global per-GPU load balance.
        """
        if (
            old_phy2log.shape != phy2log.shape
            or num_gpus <= 1
            or num_nodes <= 0
            or num_gpus % num_nodes != 0
            or phy2log.shape[1] % num_gpus != 0
        ):
            return phy2log

        num_layers, num_phy = phy2log.shape
        gpus_per_node = num_gpus // num_nodes
        slots_per_gpu = num_phy // num_gpus
        slots_per_node = gpus_per_node * slots_per_gpu

        matched = np.empty_like(phy2log)
        for layer_idx in range(num_layers):
            old_nodes = old_phy2log[layer_idx].reshape(num_nodes, slots_per_node)
            new_nodes = phy2log[layer_idx].reshape(num_nodes, slots_per_node)
            if num_nodes > 1:
                node_score = cls._overlap_score_matrix(
                    old_nodes, new_nodes, prefer_unique=False
                )
                node_perm = cls._solve_max_weight_assignment(node_score)
                new_nodes = new_nodes[node_perm]

            out_layer = matched[layer_idx].reshape(
                num_nodes, gpus_per_node, slots_per_gpu
            )
            old_gpus_by_node = old_nodes.reshape(
                num_nodes, gpus_per_node, slots_per_gpu
            )
            new_gpus_by_node = new_nodes.reshape(
                num_nodes, gpus_per_node, slots_per_gpu
            )
            for node_idx in range(num_nodes):
                if gpus_per_node > 1:
                    gpu_score = cls._overlap_score_matrix(
                        old_gpus_by_node[node_idx],
                        new_gpus_by_node[node_idx],
                        prefer_unique=True,
                    )
                    gpu_perm = cls._solve_max_weight_assignment(gpu_score)
                    out_layer[node_idx] = new_gpus_by_node[node_idx][gpu_perm]
                else:
                    out_layer[node_idx] = new_gpus_by_node[node_idx]

        return matched

    @classmethod
    def _compute_wave_caps(
        cls,
        phy_experts_per_gpu: int,
        num_logical_experts: int,
    ) -> tuple[int, ...] | None:
        """Compute per-wave slot capacities when RDMA expert pipeline is active."""
        if not envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE or phy_experts_per_gpu < 2:
            return None
        num_waves = max(2, envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES)
        draft_pipe_mode = envs.VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE
        draft_pipe_on = draft_pipe_mode not in ("", "0", "false", "no", "off")
        allow_uneven_target = envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN
        is_draft_layer = phy_experts_per_gpu <= 8 and num_logical_experts <= 192
        uniform_ok = (
            phy_experts_per_gpu >= num_waves and phy_experts_per_gpu % num_waves == 0
        )
        if allow_uneven_target and not is_draft_layer and not uniform_ok:
            eff_waves = min(num_waves, phy_experts_per_gpu)
            q, r = divmod(phy_experts_per_gpu, eff_waves)
            if q >= 1:
                return tuple(q + (1 if i < r else 0) for i in range(eff_waves))
        elif draft_pipe_on and (not uniform_ok or is_draft_layer):
            d_waves = 3 if draft_pipe_mode == "3" else 2
            d_waves = min(d_waves, phy_experts_per_gpu)
            q, r = divmod(phy_experts_per_gpu, d_waves)
            return tuple(q + (1 if i < r else 0) for i in range(d_waves))
        elif uniform_ok:
            wave_size = phy_experts_per_gpu // num_waves
            return (wave_size,) * num_waves
        return None

    @classmethod
    def rebalance_experts_hierarchical(
        cls,
        weight: np.ndarray,
        num_physical_experts: int,
        num_groups: int,
        num_nodes: int,
        num_gpus: int,
        old_phy2log: np.ndarray | None = None,
    ) -> np.ndarray:
        """Parameters
            weight: [num_moe_layers, num_logical_experts]
            num_physical_experts: number of physical experts after replication
            num_groups: number of expert groups
            num_nodes: number of server nodes, where the intra-node network
                (e.g, NVLink) is faster
            num_gpus: number of GPUs, must be a multiple of `num_nodes`

        Returns:
            phy2log: [layers, num_replicas], the expert
                index of each replica

        """
        num_layers, num_logical_experts = weight.shape
        assert num_logical_experts % num_groups == 0
        group_size = num_logical_experts // num_groups
        assert num_groups % num_nodes == 0
        groups_per_node = num_groups // num_nodes
        assert num_gpus % num_nodes == 0
        assert num_physical_experts % num_gpus == 0
        phy_experts_per_gpu = num_physical_experts // num_gpus

        def inverse(perm: np.ndarray) -> np.ndarray:
            inv = np.empty_like(perm)
            row_idx = np.arange(perm.shape[0])[:, None]
            col_idx = np.arange(perm.shape[1], dtype=np.int64)
            inv[row_idx, perm] = col_idx
            return inv

        # Step 1: pack groups to nodes
        tokens_per_group = weight.reshape(num_layers, num_groups, group_size).sum(
            axis=-1
        )
        group_pack_index, group_rank_in_pack = cls.balanced_packing(
            tokens_per_group, num_nodes
        )
        # Map each logical expert into a node-local ordering based on packed groups.
        log2mlog = (
            (
                (group_pack_index * groups_per_node + group_rank_in_pack)[..., None]
                * group_size
            )
            + np.arange(group_size, dtype=np.int64)
        ).reshape(num_layers, num_logical_experts)
        mlog2log = inverse(log2mlog)

        # Step 2: construct redundant experts within nodes
        # Reorder weights into the node-local layout so replication is done per node.
        tokens_per_mlog = np.take_along_axis(weight, mlog2log, axis=1).reshape(
            -1, num_logical_experts // num_nodes
        )
        phy2mlog, mlogcnt = cls.replicate_experts(
            tokens_per_mlog, num_physical_experts // num_nodes
        )

        # Step 3: pack physical_experts to GPUs
        # Effective per-physical load = logical load divided by replica count.
        tokens_per_phy = np.take_along_axis(tokens_per_mlog / mlogcnt, phy2mlog, axis=1)
        pack_index, rank_in_pack = cls.balanced_packing(
            tokens_per_phy, num_gpus // num_nodes
        )
        phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
        pphy2phy = inverse(phy2pphy)
        wave_caps = cls._compute_wave_caps(phy_experts_per_gpu, num_logical_experts)
        if wave_caps is not None:
            if envs.VLLM_EPLB_WAVE_MINMAX:
                pphy2phy = cls.pack_waves_minmax(
                    tokens_per_phy,
                    pphy2phy,
                    num_layers=num_layers,
                    num_nodes=num_nodes,
                    num_gpus=num_gpus,
                    wave_caps=wave_caps,
                )
            else:
                # Capacity-aware N-bin LPT wave balancing: supports both uniform
                # waves (e.g. 6+6+6) and Draft uneven/2-wave (e.g. 4+3, 3+3).
                pphy_w = np.take_along_axis(tokens_per_phy, pphy2phy, axis=1).reshape(
                    -1, phy_experts_per_gpu
                )
                wave_idx, wave_slot = cls._balanced_packing_capacities(
                    pphy_w, wave_caps
                )
                wave_starts = np.zeros(len(wave_caps), dtype=np.int64)
                acc_start = 0
                for _wi, _wc in enumerate(wave_caps):
                    wave_starts[_wi] = acc_start
                    acc_start += _wc
                local_dest = wave_starts[wave_idx] + wave_slot
                local_inv = inverse(local_dest)
                pphy2phy = np.take_along_axis(
                    pphy2phy.reshape(-1, phy_experts_per_gpu), local_inv, axis=1
                ).reshape(pphy2phy.shape)

        # Reorder node-local logical indices into the post-packing physical order.
        pphy2mlog = np.take_along_axis(phy2mlog, pphy2phy, axis=1)
        pphy2mlog = (
            pphy2mlog.reshape(num_layers, num_nodes, -1)
            + np.arange(
                0,
                num_logical_experts,
                num_logical_experts // num_nodes,
                dtype=np.int64,
            )[None, :, None]
        ).reshape(num_layers, -1)
        # Map node-local logical indices back to global logical expert ids.
        pphy2log = np.take_along_axis(mlog2log, pphy2mlog, axis=1)
        if old_phy2log is not None and envs.VLLM_EPLB_MIN_MIGRATION_MATCH:
            pphy2log = cls.match_bins_min_migration(
                pphy2log, old_phy2log, num_nodes, num_gpus
            )
        return pphy2log

    @classmethod
    def preserve_intragpu_slots(
        cls,
        phy2log: np.ndarray,
        num_ranks: int,
        old_phy2log: np.ndarray,
    ) -> np.ndarray:
        """Reorder the new mapping per GPU so that experts that remain on the same GPU
        keep their previous slot positions when possible. Incoming experts to that GPU
        fill any remaining available slots. This is applied only when the number of GPUs
        is unchanged and the slots per GPU remain the same between
        the old and new mappings.
        """
        num_phy_experts = phy2log.shape[1]
        if num_ranks <= 0 or num_phy_experts % num_ranks != 0:
            return phy2log

        # Move to CPU and convert to NumPy for processing
        slots_per_gpu = num_phy_experts // num_ranks
        num_layers = phy2log.shape[0]

        post_phy2log = phy2log.copy()

        for gpu_idx in range(num_ranks):
            start = gpu_idx * slots_per_gpu
            end = start + slots_per_gpu
            # Experts across all layers for this GPU
            old_local = old_phy2log[:, start:end]  # [layers, slots]
            new_local = phy2log[:, start:end]  # [layers, slots]

            used_new_indices = np.zeros((num_layers, slots_per_gpu), dtype=bool)
            preserved_positions = np.zeros((num_layers, slots_per_gpu), dtype=bool)

            # First pass: preserve same-logical experts in their previous slots
            for slot_idx in range(slots_per_gpu):
                # matches: [layers, slots], True where new local experts have
                # the same logical value as the old from 'slot_idx' and not checked yet
                matches = (new_local == old_local[:, slot_idx][:, None]) & (
                    ~used_new_indices
                )
                has_any = matches.any(axis=1)
                if np.any(has_any):
                    first_idx = np.argmax(matches, axis=1)
                    layer_indices = np.nonzero(has_any)[0]
                    matched_new_positions = first_idx[layer_indices]
                    post_phy2log[layer_indices, start + slot_idx] = new_local[
                        layer_indices, matched_new_positions
                    ]
                    used_new_indices[layer_indices, matched_new_positions] = True
                    preserved_positions[layer_indices, slot_idx] = True

            # Second pass: fill remaining slots with remaining new experts
            remaining_mask = ~used_new_indices  # [layers, slots]
            fill_mask = ~preserved_positions  # [layers, slots]
            if remaining_mask.any() and fill_mask.any():
                idx_base = np.tile(np.arange(slots_per_gpu), (num_layers, 1))
                # Sentinel value for unavailable positions.
                large = slots_per_gpu + 1
                # Priorities: keep original index for available spots, set sentinel
                # for unavailable; lower is earlier.
                remaining_priority = np.where(remaining_mask, idx_base, large)
                fill_priority = np.where(fill_mask, idx_base, large)
                # Sort to get ordered indices of available src/dst positions per layer.
                remaining_indices = np.argsort(remaining_priority, axis=1)
                fill_indices = np.argsort(fill_priority, axis=1)
                # Fill count per layer (cannot exceed either side).
                remaining_counts = remaining_mask.sum(axis=1)
                fill_counts = fill_mask.sum(axis=1)
                take_counts = np.minimum(remaining_counts, fill_counts)
                # Assign remaining new experts to remaining slots per layer.
                for layer_idx in range(num_layers):
                    k = int(take_counts[layer_idx])
                    if k <= 0:
                        continue
                    src_pos = remaining_indices[layer_idx, :k]
                    dst_pos = fill_indices[layer_idx, :k]
                    post_phy2log[layer_idx, start + dst_pos] = new_local[
                        layer_idx, src_pos
                    ]

        return post_phy2log

    @classmethod
    def preserve_intragpu_slots_by_wave(
        cls,
        phy2log: np.ndarray,
        num_ranks: int,
        old_phy2log: np.ndarray,
        wave_caps: tuple[int, ...],
    ) -> np.ndarray:
        """Run `preserve_intragpu_slots` independently within each wave slice
        of every GPU so inter-wave load balance is preserved while avoiding
        unnecessary intra-wave HBM copies."""
        num_phy_experts = phy2log.shape[1]
        if (
            old_phy2log.shape != phy2log.shape
            or num_ranks <= 0
            or num_phy_experts % num_ranks != 0
        ):
            return phy2log
        slots_per_gpu = num_phy_experts // num_ranks
        if sum(wave_caps) != slots_per_gpu:
            return phy2log

        num_layers = phy2log.shape[0]
        old_view = old_phy2log.reshape(num_layers, num_ranks, slots_per_gpu)
        new_view = phy2log.reshape(num_layers, num_ranks, slots_per_gpu)
        out_view = np.empty_like(new_view)

        offset = 0
        for cap in wave_caps:
            end = offset + cap
            old_wave = old_view[:, :, offset:end].reshape(num_layers, num_ranks * cap)
            new_wave = new_view[:, :, offset:end].reshape(num_layers, num_ranks * cap)
            preserved_wave = cls.preserve_intragpu_slots(new_wave, num_ranks, old_wave)
            out_view[:, :, offset:end] = preserved_wave.reshape(
                num_layers, num_ranks, cap
            )
            offset = end

        return out_view.reshape(num_layers, num_phy_experts)

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Balance aggregate logical-expert loads and preserve local slots."""
        num_replicas = stats.num_replicas
        num_groups = stats.num_groups
        num_nodes = stats.num_nodes
        num_ranks = stats.num_gpus
        weight_np = stats.global_expert_load_window.float().cpu().numpy()
        old_phy2log_np = (
            old_global_expert_indices.cpu().numpy()
            if old_global_expert_indices is not None
            else None
        )

        if (
            envs.VLLM_EPLB_NODE_LOCALITY
            and num_nodes > 1
            and num_ranks % num_nodes == 0
        ):
            from ..node_locality import rebalance_experts_node_locality

            phy2log_np = rebalance_experts_node_locality(
                weight_np, num_replicas, num_nodes, num_ranks
            )
        elif num_groups % num_nodes == 0:
            # use hierarchical load-balance policy
            phy2log_np = self.rebalance_experts_hierarchical(
                weight_np,
                num_replicas,
                num_groups,
                num_nodes,
                num_ranks,
                old_phy2log=old_phy2log_np,
            )
        else:
            # use global load-balance policy
            phy2log_np = self.rebalance_experts_hierarchical(
                weight_np,
                num_replicas,
                1,
                1,
                num_ranks,
                old_phy2log=old_phy2log_np,
            )

        # Optional postprocessing to preserve slots for experts moving
        # within the same GPU. When RDMA expert pipeline is active, run
        # slot preservation independently within each wave slice so wave
        # load balance is preserved while slashing intra-GPU HBM copies.
        if old_phy2log_np is not None and old_phy2log_np.shape == phy2log_np.shape:
            if envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE:
                slots_per_gpu = num_replicas // num_ranks if num_ranks > 0 else 0
                wave_caps = self._compute_wave_caps(slots_per_gpu, weight_np.shape[1])
                if wave_caps is not None:
                    phy2log_np = self.preserve_intragpu_slots_by_wave(
                        phy2log_np, num_ranks, old_phy2log_np, wave_caps
                    )
            else:
                phy2log_np = self.preserve_intragpu_slots(
                    phy2log_np, num_ranks, old_phy2log_np
                )

        phy2log = torch.from_numpy(phy2log_np)
        return phy2log
