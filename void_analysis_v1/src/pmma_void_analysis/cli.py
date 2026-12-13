from __future__ import annotations

import argparse
import json

from .config import OUTPUT_ROOT
from .manifest import write_input_hashes
from .pipeline import (
    aggregate_outputs,
    ensure_manifest,
    freeze_parameters,
    load_manifest,
    prepare_atom_type_mapping,
    run_formal,
    run_sensitivity,
    smoke_test,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Streaming periodic PMMA void analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("manifest")
    sub.add_parser("radius-map")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--condition")
    smoke.add_argument("--frame", type=int, default=0)
    sub.add_parser("sensitivity")
    sub.add_parser("freeze")
    sub.add_parser("formal")
    sub.add_parser("aggregate")
    sub.add_parser("hashes")
    sub.add_parser("all")
    args = parser.parse_args(argv)

    if args.command == "manifest":
        result = [item.__dict__ for item in ensure_manifest()]
    elif args.command == "radius-map":
        result = {"row_count": len(prepare_atom_type_mapping())}
    elif args.command == "smoke":
        result = smoke_test(args.condition, args.frame)
    elif args.command == "sensitivity":
        result = {"path": str(run_sensitivity())}
    elif args.command == "freeze":
        result = freeze_parameters()
    elif args.command == "formal":
        result = run_formal()
    elif args.command == "aggregate":
        result = aggregate_outputs()
    elif args.command == "hashes":
        result = {"path": str(write_input_hashes(load_manifest(), OUTPUT_ROOT))}
    else:
        manifest = ensure_manifest()
        prepare_atom_type_mapping(manifest)
        smoke_test()
        run_sensitivity(manifest)
        freeze_parameters()
        run_formal(manifest)
        result = aggregate_outputs(manifest)
        write_input_hashes(manifest, OUTPUT_ROOT)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=True))
    return 0

