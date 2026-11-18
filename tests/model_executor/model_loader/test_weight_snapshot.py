# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.model_executor.model_loader.weight_snapshot import (
    _SCHEMA,
    _aligned,
    _read_header,
)


def test_snapshot_rejects_a_truncated_rank_file(tmp_path):
    path = tmp_path / "checkpoint-rank0.bin"
    header = {"schema": _SCHEMA, "key": path.stem, "tensors": [{"nbytes": 19}]}
    raw = json.dumps(header).encode()
    data_offset = _aligned(8 + len(raw))
    with path.open("wb") as file:
        file.write(len(raw).to_bytes(8, "little"))
        file.write(raw)
        file.truncate(data_offset + _aligned(19))

    assert _read_header(path) == (header, data_offset)

    with path.open("r+b") as file:
        file.truncate(data_offset + 18)
    with pytest.raises(ValueError, match="Invalid weight snapshot length"):
        _read_header(path)
