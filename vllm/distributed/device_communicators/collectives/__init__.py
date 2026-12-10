# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collective backends behind one interface and the selector choosing among them.

- `backend`: the `CollectiveBackend` protocol, the op and execution regime types.
- `all_reduce`: adapters over upstream's all-reduce resources, in chain order.
- `pcie`, `rocm`: the PCIe IPC and copy-engine ring, and the ROCm backends.
- `cost_model`: piecewise Hockney (alpha-beta) fits and their crossovers.
- `selector`: per-call choice by the tuned tables or a validated cost model.
- `calibration`: startup measurement and the on-disk cache of the fits.
"""
