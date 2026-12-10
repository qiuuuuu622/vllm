# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `warm-pool` subcommand for the vLLM CLI."""

import argparse
import typing

from vllm.entrypoints.cli.types import CLISubcommand
from vllm.entrypoints.warm_pool_protocol import DEFAULT_SOCKET_PATH

if typing.TYPE_CHECKING:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = argparse.ArgumentParser

DESCRIPTION = (
    "Run a zero-VRAM warm-standby fork Zygote process pool daemon that "
    "pre-imports heavy Python/CUDA libraries before CUDA initialization and "
    "hands off CLI launches over a Unix domain socket."
)


def _add_warm_pool_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--socket",
        type=str,
        default=DEFAULT_SOCKET_PATH,
        help="Unix domain socket path to listen on.",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=1,
        help="Number of pre-forked idle standby worker processes (>= 1).",
    )
    parser.add_argument(
        "--preload-mode",
        choices=("deps-only", "full"),
        default="deps-only",
        help=(
            "'deps-only' pre-imports third-party dependencies only so edits to "
            "vllm/ are always loaded fresh; 'full' also pre-imports core vllm "
            "modules for frozen-image restarts."
        ),
    )
    parser.add_argument(
        "--health-port",
        type=int,
        default=None,
        help="Optional TCP port serving GET /health JSON status.",
    )
    parser.add_argument(
        "--extra-import",
        action="append",
        default=[],
        help="Additional Python module name to pre-import (repeatable).",
    )


class WarmPoolSubcommand(CLISubcommand):
    """The `warm-pool` subcommand for the vLLM CLI."""

    name = "warm-pool"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        from vllm.entrypoints.warm_pool import WarmPoolDaemon

        daemon = WarmPoolDaemon(
            socket_path=args.socket,
            pool_size=args.pool_size,
            preload_mode=args.preload_mode,
            health_port=args.health_port,
            extra_imports=tuple(args.extra_import),
        )
        daemon.serve_forever()

    def validate(self, args: argparse.Namespace) -> None:
        if args.pool_size < 1:
            raise ValueError(f"--pool-size must be >= 1, got {args.pool_size}")
        if args.health_port is not None and not (0 <= args.health_port <= 65535):
            raise ValueError(
                f"--health-port must be between 0 and 65535, got {args.health_port}"
            )

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        parser = subparsers.add_parser(
            self.name,
            help="Run a zero-VRAM warm-standby fork Zygote process pool.",
            description=DESCRIPTION,
            usage="vllm warm-pool [options]",
        )
        _add_warm_pool_args(parser)
        return parser


def run_warm_pool_cli(argv: list[str]) -> None:
    """Parse and run `vllm warm-pool` without importing heavy CLI subcommands."""
    cmd = WarmPoolSubcommand()
    parser = argparse.ArgumentParser(
        prog="vllm warm-pool",
        description=DESCRIPTION,
    )
    _add_warm_pool_args(parser)
    args = parser.parse_args(argv)
    cmd.validate(args)
    cmd.cmd(args)


def cmd_init() -> list[CLISubcommand]:
    return [WarmPoolSubcommand()]
