# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm serve` CLI subcommand."""

import argparse
from unittest.mock import MagicMock, patch

import pytest

from vllm.entrypoints.cli.serve import run_headless


class _StopAfterEngineConfig(Exception):
    pass


def test_headless_imports_reasoning_parser_plugin_before_engine_config():
    plugin_path = "/tmp/custom_reasoning_parser.py"
    args = argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin=plugin_path,
    )
    engine_args = MagicMock()

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args",
            return_value=engine_args,
        ),
        patch(
            "vllm.reasoning.ReasoningParserManager.import_reasoning_parser"
        ) as import_plugin,
    ):

        def create_engine_config(**kwargs):
            import_plugin.assert_called_once_with(plugin_path)
            raise _StopAfterEngineConfig

        engine_args.create_engine_config.side_effect = create_engine_config

        with pytest.raises(_StopAfterEngineConfig):
            run_headless(args)


def _make_headless_args():
    return argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin="",
        headless_client_handshake_address=None,
    )


def _make_headless_vllm_config(*, dp_size: int, dp_local: int, dp_rank: int):
    cfg = MagicMock()
    cfg.parallel_config.data_parallel_size = dp_size
    cfg.parallel_config.data_parallel_size_local = dp_local
    cfg.parallel_config.data_parallel_rank = dp_rank
    cfg.parallel_config.node_rank_within_dp = 0
    cfg.parallel_config.data_parallel_master_ip = "127.0.0.1"
    cfg.parallel_config.data_parallel_rpc_port = 42517
    cfg.observability_config.otlp_traces_endpoint = None
    cfg.shutdown_timeout = 0
    return cfg


def test_headless_dp1_runs_engine_core_in_process():
    args = _make_headless_args()
    engine_args = MagicMock(data_parallel_hybrid_lb=False, disable_log_stats=False)
    vllm_config = _make_headless_vllm_config(dp_size=1, dp_local=1, dp_rank=0)
    engine_args.create_engine_config.return_value = vllm_config
    fake_executor = type("FakeExecutor", (), {})

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args",
            return_value=engine_args,
        ),
        patch("vllm.entrypoints.cli.serve.propagate_flash_late_interaction"),
        patch(
            "vllm.entrypoints.cli.serve.Executor.get_class",
            return_value=fake_executor,
        ),
        patch("vllm.entrypoints.cli.serve.CoreEngineProcManager") as proc_mgr,
        patch("vllm.v1.engine.core.EngineCoreProc.run_engine_core") as run_core,
    ):
        run_headless(args)

    proc_mgr.assert_not_called()
    run_core.assert_called_once_with(
        vllm_config=vllm_config,
        local_client=False,
        handshake_address="tcp://127.0.0.1:42517",
        executor_class=fake_executor,
        collect_stats=True,
        dp_rank=0,
        local_dp_rank=0,
        in_process=True,
    )


def test_headless_dp_multi_uses_core_engine_proc_manager():
    args = _make_headless_args()
    engine_args = MagicMock(data_parallel_hybrid_lb=False, disable_log_stats=False)
    vllm_config = _make_headless_vllm_config(dp_size=2, dp_local=1, dp_rank=1)
    engine_args.create_engine_config.return_value = vllm_config
    fake_executor = type("FakeExecutor", (), {})

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args",
            return_value=engine_args,
        ),
        patch("vllm.entrypoints.cli.serve.propagate_flash_late_interaction"),
        patch(
            "vllm.entrypoints.cli.serve.Executor.get_class",
            return_value=fake_executor,
        ),
        patch("vllm.entrypoints.cli.serve.CoreEngineProcManager") as proc_mgr,
        patch("vllm.v1.engine.core.EngineCoreProc.run_engine_core") as run_core,
    ):
        run_headless(args)

    run_core.assert_not_called()
    proc_mgr.assert_called_once()
    proc_mgr.return_value.monitor_engine_liveness.assert_called_once()
    proc_mgr.return_value.shutdown.assert_called_once_with(timeout=None)
