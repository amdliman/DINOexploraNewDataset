"""Single V3 entry point: ``python -m dinoexplora_pilot.v3 ACTION --config configs/pilot_v3.yaml``.

Actions:

- ``fixtures``: CPU, seconds; the hand-computed metric fixtures.
- ``reevaluate``: Stage 1A, inside the Slurm A100 allocation only (``slurm/v3_stage01_reevaluate.sbatch``).
- ``rescore``: Stage 1B, CPU only, inside the allocation (``slurm/v3_stage01b_rescore.sbatch``).
- ``diagnose``: Stage 2A, inside the A100 allocation only (``slurm/v3_stage02_diagnose.sbatch``).
- ``represent``: Stage 2B, inside the A100 allocation only (``slurm/v3_stage02b_represent.sbatch``).
- ``readout``: Stage 3A, inside the A100 allocation only (``slurm/v3_stage03a_readout.sbatch``); exit status 3 is
  the imbalance-gate HOLD (resume with ``--imbalance-approval``).
- ``encoders``: Stage 3B, inside the A100 allocation only (``slurm/v3_stage03b_encoders.sbatch``).
- ``hybrid``: Stage 3C-1 and 3C-M, inside the A100 allocation only (``slurm/v3_stage03c_hybrid.sbatch``).
- ``replay``: Stage 3C replay r3, CPU only, inside the shared CPU allocation (``slurm/v3_stage03c_replay.sbatch``).
- ``encoder-a``: V3.10 frozen encoder learning curve and diagnostics (PI-run A100 allocation).
- ``probe``: Stage 3D (protocol 3D-F1), inside the A100 allocation only (``slurm/v3_stage03d_probe.sbatch``).

.. code-block:: python

    # CUDA_VISIBLE_DEVICES= python -m dinoexplora_pilot.v3 fixtures
"""

# Imports stay inside main(): the spawned scoring workers re-import this module.
import argparse
from collections.abc import Sequence

ACTIONS = ("fixtures", "reevaluate", "rescore", "diagnose", "represent", "readout", "encoders", "hybrid", "replay",
           "probe", "encoder-a")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the action and run it. Returns 0 if every check passed, 3 on the Stage 3A imbalance HOLD, else 1.

    .. code-block:: python

        main(["fixtures"])
    """
    parser = argparse.ArgumentParser(prog="python -m dinoexplora_pilot.v3", description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--config", default=None, help="default: configs/pilot_v3.yaml")
    parser.add_argument("--run-id", default=None,
                        help="reevaluate/rescore/diagnose/represent/readout/encoders/hybrid/replay/probe: "
                             "job_<Slurm job ID> (resume: the original ID)")
    parser.add_argument("--budget-minutes", type=float, default=None, help="reevaluate: scoring budget")
    parser.add_argument("--workers", type=int, default=None,
                        help="reevaluate/rescore/diagnose/represent/readout/encoders/hybrid/replay/probe: CPU "
                             "processes")
    parser.add_argument("--imbalance-approval", default=None,
                        help="readout: Iman's written approval of a HOLD imbalance gate (recorded verbatim)")
    args = parser.parse_args(argv)
    if args.action == "fixtures":
        from dinoexplora_pilot.v3.fixtures import run_fixtures

        table = run_fixtures()
        failed = table[table.status != "PASS"]
        print(failed.to_string() if len(failed) else f"{len(table)}/{len(table)} metric fixtures PASS")
        return 1 if len(failed) else 0
    from dinoexplora_pilot.v3.common import DEFAULT_V3_CONFIG, load_v3_config

    config = args.config or str(DEFAULT_V3_CONFIG)
    cfg = load_v3_config(config)
    if not args.run_id:
        parser.error(f"{args.action} needs --run-id job_<Slurm job ID>")
    if args.action == "encoder-a":
        from dinoexplora_pilot.v3.encoder_a import run

        return run(config, args.run_id, args.workers or 8)
    if args.action == "probe":
        from dinoexplora_pilot.v3.stage03d import probe

        return probe(config, args.run_id, args.workers or int(cfg["stage03d"]["workers"]))
    if args.action == "replay":
        from dinoexplora_pilot.v3.replay03c import replay

        return replay(config, args.run_id, args.workers or int(cfg["stage03c_replay"]["workers"]))
    if args.action == "hybrid":
        from dinoexplora_pilot.v3.stage03c import hybrid

        return hybrid(config, args.run_id, args.workers or int(cfg["stage03c"]["workers"]))
    if args.action == "encoders":
        from dinoexplora_pilot.v3.stage03b import encoders

        return encoders(config, args.run_id, args.workers or int(cfg["stage03b"]["workers"]))
    if args.action == "readout":
        from dinoexplora_pilot.v3.stage03a import readout

        return readout(config, args.run_id, args.workers or int(cfg["stage03a"]["workers"]), args.imbalance_approval)
    if args.action == "represent":
        from dinoexplora_pilot.v3.stage02b import represent

        return represent(config, args.run_id, args.workers or int(cfg["stage02b"]["workers"]))
    if args.action == "diagnose":
        from dinoexplora_pilot.v3.stage02 import diagnose

        return diagnose(config, args.run_id, args.workers or int(cfg["stage02"]["workers"]))
    if args.action == "rescore":
        from dinoexplora_pilot.v3.stage01b import rescore

        return rescore(config, args.run_id, args.workers or int(cfg["stage01b"]["workers"]))
    from dinoexplora_pilot.v3.stage01 import reevaluate

    st = cfg["stage01"]
    return reevaluate(config, args.run_id, args.budget_minutes or float(st["budget"]["scoring_minutes"]),
                      args.workers or int(st["workers"]))


if __name__ == "__main__":
    raise SystemExit(main())
