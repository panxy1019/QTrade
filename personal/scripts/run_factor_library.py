"""Register or evaluate the nine predeclared factors; no model/account actions."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from qtrade.research.factor_library_evaluation import evaluate_library, verify_library_archive
from qtrade.research.library_factors import LibraryFactorRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "evaluate", "verify"))
    parser.add_argument("--registry-database", type=Path)
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--benchmark-sha256")
    parser.add_argument("--ordered-factor-refs", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    if args.command == "register":
        if args.registry_database is None or args.source_revision is None:
            parser.error("register requires registry database and source revision")
        result = LibraryFactorRegistry(args.registry_database).register_library(
            source_revision=args.source_revision, now=datetime.now(UTC))
        print(json.dumps(list(result), sort_keys=True))
        return
    if any(value is None for value in (
        args.benchmark_root, args.benchmark_sha256, args.output_root,
    )):
        parser.error("evaluate/verify require benchmark root, physical hash and output root")
    if args.command == "verify":
        result = verify_library_archive(args.output_root, benchmark_root=args.benchmark_root,
                                         benchmark_sha256=args.benchmark_sha256)
    else:
        if any(value is None for value in (
            args.registry_database, args.ordered_factor_refs, args.source_revision,
        )):
            parser.error("evaluate also requires registry database, ordered refs, source revision")
        if args.ordered_factor_refs.stat().st_size > 32 * 1024:
            parser.error("ordered reference file exceeds bound")
        result = evaluate_library(
            benchmark_root=args.benchmark_root, benchmark_sha256=args.benchmark_sha256,
            registry=LibraryFactorRegistry(args.registry_database, read_only=True),
            ordered_factor_refs=json.loads(args.ordered_factor_refs.read_bytes()),
            output_root=args.output_root, source_revision=args.source_revision)
    print(json.dumps({key: result[key] for key in ("run_id", "state")}, sort_keys=True))


if __name__ == "__main__":
    main()
