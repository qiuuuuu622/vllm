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
        draft_pipe_mode = (
            str(getattr(envs, "VLLM_D15_DRAFT_EXPERT_PIPELINE", "0")).strip().lower()
        )
        draft_pipe_on = draft_pipe_mode not in ("", "0", "false", "no", "off")
        allow_uneven_target = bool(
            getattr(envs, "VLLM_D24_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", False)
        )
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
            # Capacity-aware N-bin LPT wave balancing: supports both uniform
            # waves (e.g. 6+6+6) and D15 Draft uneven/2-wave (e.g. 4+3, 3+3).
            pphy_w = np.take_along_axis(tokens_per_phy, pphy2phy, axis=1).reshape(
                -1, phy_experts_per_gpu
            )
            wave_idx, wave_slot = cls._balanced_packing_capacities(pphy_w, wave_caps)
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
            envs.VLLM_D27_EPLB_NODE_LOCALITY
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
