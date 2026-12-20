"""Command line of V4.

.. code-block:: bash

    python -m dinoexplora_pilot.v4 run    --run-id v4-r1          # full workflow (resumes; exit 75 = wall time)
    python -m dinoexplora_pilot.v4 check  --run-id check-local    # synthetic fixture, check profile, CPU
    python -m dinoexplora_pilot.v4 report --run-id v4-r1          # regenerate tables and report; never trains
    python -m dinoexplora_pilot.v4 status --run-id v4-r1          # print the progress summary
    python -m dinoexplora_pilot.v4 preflight --run-id v4-r1       # read-only input and environment checks
"""

import argparse
import sys

from dinoexplora_pilot.v4.common import DEFAULT_V4_CONFIG, V4Error, load_v4_config, read_json, v4_roots


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch.

    .. code-block:: python

        main(["status", "--run-id", "v4-r1"])
    """
    parser = argparse.ArgumentParser(prog="python -m dinoexplora_pilot.v4")
    parser.add_argument("action", choices=["run", "check", "report", "status", "preflight"])
    parser.add_argument("--config", default=str(DEFAULT_V4_CONFIG))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stages", nargs="*", default=["all"], choices=["all", "ssl", "eval", "report"])
    parser.add_argument("--no-notebook", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action in ("run", "check"):
            from dinoexplora_pilot.v4.workflow import run

            return run(args.config, "production" if args.action == "run" else "check", args.run_id, args.stages)
        if args.action == "preflight":
            from dinoexplora_pilot.v4.workflow import preflight

            checks = preflight(args.config, args.run_id)
            for name, ok, detail in checks:
                print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}")
            return 0 if all(ok for _, ok, _ in checks) else 1
        if args.action == "status":
            cfg = load_v4_config(args.config)
            path = v4_roots(cfg).reports / args.run_id / "PROGRESS.md"
            print(path.read_text() if path.exists() else f"no progress file at {path}")
            return 0
        from dinoexplora_pilot.v4.report import write_report
        from dinoexplora_pilot.v4.workflow import stage_decision

        base = load_v4_config(args.config)
        roots = v4_roots(base)
        run_dir, runs_dir = roots.reports / args.run_id, roots.runs / args.run_id
        profile = read_json(run_dir / "run_manifest.json")["profile"]
        cfg = load_v4_config(args.config, profile)
        decision = stage_decision(cfg, run_dir, runs_dir, roots)
        write_report(cfg, run_dir, runs_dir, roots, decision, notebook=not args.no_notebook)
        print(f"report regenerated at {run_dir / 'REPORT.md'}: verdict {decision['verdict']}")
        return 0
    except V4Error as error:
        print(f"V4 FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
