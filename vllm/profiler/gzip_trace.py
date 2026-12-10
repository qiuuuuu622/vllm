# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gzip a saved profiler trace in a separate process.

`python -I gzip_trace.py TRACE` writes `TRACE.gz` atomically, then removes
`TRACE`; if compression stops early, the complete `TRACE` stays. Only the
standard library is imported, so the process starts without vLLM or torch.
"""

import contextlib
import gzip
import os
import shutil
import sys

# Level 6 gzips a 1.9 GB decode trace in 8 s instead of 23 s at level 9, for a
# 7% larger file.
_COMPRESS_LEVEL = 6
_CHUNK_BYTES = 1 << 20


def gzip_trace(path: str) -> None:
    tmp_path = f"{path}.gz.tmp"
    try:
        with (
            open(path, "rb") as src,
            gzip.open(tmp_path, "wb", compresslevel=_COMPRESS_LEVEL) as dst,
        ):
            shutil.copyfileobj(src, dst, _CHUNK_BYTES)
        os.replace(tmp_path, f"{path}.gz")
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp_path)
        raise
    os.remove(path)


if __name__ == "__main__":
    os.nice(10)
    gzip_trace(sys.argv[1])
