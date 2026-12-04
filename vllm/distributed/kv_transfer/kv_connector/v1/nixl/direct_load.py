# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-side state of Mooncake direct-decode split loads in the NIXL pull worker.

The NIXL part of a split load reads only the blocks Mooncake does not cover.
P keeps the whole request's blocks until notified, so its notification is held
until the Mooncake part resolves:
- Mooncake succeeded: release the held notifications.
- Mooncake failed: pull the whole request from P instead; that pull carries the
  same notifications. Its completion is reported apart from the normal receive
  results, in place of the failed Mooncake load.
"""

from dataclasses import dataclass, replace

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import ReqId, ReqMeta


@dataclass(slots=True)
class _Hold:
    fallback: ReqMeta
    nixl_done: bool = False
    mooncake_ok: bool | None = None


class DirectLoadHolds:
    def __init__(self) -> None:
        self._holds: dict[ReqId, _Hold] = {}
        # Whole-request pulls in flight, and finished ones not yet collected.
        self.fallback_pulls: set[ReqId] = set()
        self._results = KVConnectorTransferResults()
        # Whole-request pulls to post once the NIXL part's post-processing ran.
        self.to_post: list[tuple[ReqId, ReqMeta]] = []

    def arm(self, req_id: ReqId, meta: ReqMeta) -> None:
        assert meta.remote is not None and meta.fallback_local_block_ids is not None
        # The read path rewrites the remote block ids in place: keep a copy.
        remote = replace(
            meta.remote, block_ids=tuple(list(g) for g in meta.remote.block_ids)
        )
        fallback = replace(
            meta,
            local_block_ids=meta.fallback_local_block_ids,
            local_physical_block_ids=meta.fallback_local_block_ids,
            local_num_computed_blocks=meta.fallback_local_num_computed_blocks,
            remote=remote,
            awaiting_kvs=True,
            region_blocks_to_zero=None,
            covered_sub_blocks=None,
            fallback_local_block_ids=None,
            fallback_local_num_computed_blocks=(),
        )
        self._holds[req_id] = _Hold(fallback)

    def holds(self, req_id: ReqId) -> bool:
        return req_id in self._holds

    def drop(self, req_id: ReqId, report: bool) -> None:
        """Forget a hold whose NIXL part failed (`report`) or was superseded."""
        hold = self._holds.pop(req_id, None)
        if report and hold is not None and hold.mooncake_ok is False:
            # The promised whole-request pull will not run.
            self.fallback_pulls.add(req_id)
            self.finish_fallbacks({req_id}, failed={req_id})

    def on_nixl_done(self, req_id: ReqId) -> tuple[bool, ReqMeta | None]:
        self._holds[req_id].nixl_done = True
        return self._settle(req_id)

    def resolve(self, req_id: ReqId, ok: bool) -> tuple[bool, ReqMeta | None] | None:
        """Record the Mooncake outcome; None if the request is not held."""
        if (hold := self._holds.get(req_id)) is None:
            return None
        hold.mooncake_ok = ok
        return self._settle(req_id)

    def _settle(self, req_id: ReqId) -> tuple[bool, ReqMeta | None]:
        """Returns `(settled, fallback)`: settled with no fallback releases the
        held notifications; a fallback is the whole-request pull to post."""
        hold = self._holds[req_id]
        if not hold.nixl_done or hold.mooncake_ok is None:
            return False, None
        del self._holds[req_id]
        if hold.mooncake_ok:
            return True, None
        self.fallback_pulls.add(req_id)
        return True, hold.fallback

    def finish_fallbacks(self, done: set[ReqId], failed: set[ReqId]) -> None:
        self.fallback_pulls -= done
        self._results.finished_recving |= done
        self._results.failed_recving |= failed & done

    def pop_results(self) -> KVConnectorTransferResults:
        results, self._results = self._results, KVConnectorTransferResults()
        return results
