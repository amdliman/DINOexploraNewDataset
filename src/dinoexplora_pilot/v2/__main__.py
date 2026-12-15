"""Single V2 entry point: ``python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml``.

.. code-block:: python

    # /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 audit \\
    #     --config configs/pilot_v2.yaml
"""

import argparse
import json
from collections.abc import Sequence

from dinoexplora_pilot.v2.common import DEFAULT_V2_CONFIG

ACTIONS = ("audit", "controls", "probe", "plan_data", "generate", "prepare_probes", "verify_ssl", "compare", "resume")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the action and run it; print its summary as JSON. Returns 0 if every check passed, else 1.

    ``probe`` runs one phase (``--phase design`` or ``--phase snapshots --protocol <readout_protocol.json>``) and
    returns 0 if that phase's check passed (the other check is PENDING after a design run). ``plan_data`` returns 0 if
    V2-03A passed (V2-03B is PENDING until the smoke). ``generate`` runs on the GPU unless ``--backend cpu`` (dry runs).
    ``generate`` and ``prepare_probes`` act on the smoke unless ``--scope bulk``.
    ``compare`` and ``resume`` use the verified Stage 5 matrix and the frozen development readout.

    .. code-block:: python

        main(["audit", "--config", "configs/pilot_v2.yaml"])
    """
    parser = argparse.ArgumentParser(prog="python -m dinoexplora_pilot.v2", description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--config", default=str(DEFAULT_V2_CONFIG))
    parser.add_argument("--phase", choices=("design", "snapshots"), default="design", help="probe only")
    parser.add_argument("--protocol", default=None, help="probe snapshots: the design job's readout_protocol.json")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu", help="generate only (cpu: dry runs)")
    parser.add_argument("--scope", choices=("smoke", "bulk"), default="smoke", help="generate and prepare_probes")
    parser.add_argument("--run-id", default="stage05-core21-u500", help="Stage 5 comparison identity")
    parser.add_argument("--families", choices=(21, 63), type=int, default=21, help="SSL training families")
    parser.add_argument("--updates", choices=(500, 2000), type=int, default=500, help="SSL schedule horizon")
    parser.add_argument("--objective", choices=("both", "global", "global_patch"), default="both")
    parser.add_argument("--experiment", choices=("core", "orientation"), default="core")
    parser.add_argument("--minutes", type=float, help="Stage 5 soft wall budget in minutes")
    args = parser.parse_args(argv)
    if args.action in ("compare", "resume"):
        from dinoexplora_pilot.v2.stage05 import run_compare

        result = run_compare(args.config, args.action, args.run_id, args.families, args.updates,
                             args.objective, args.experiment, args.minutes)
        print(json.dumps(result, indent=2))
        return 0 if result["state"] in ("complete", "partial") else 1
    if args.action == "audit":
        from dinoexplora_pilot.v2.stage00 import run_audit

        result = run_audit(args.config)
    elif args.action == "controls":
        from dinoexplora_pilot.v2.stage01 import run_controls

        result = run_controls(args.config)
    elif args.action == "plan_data":
        from dinoexplora_pilot.v2.stage03 import run_plan_data

        result = run_plan_data(args.config)
        print(json.dumps(result, indent=2))
        return 0 if result["checks"]["V2-03A"] == "PASS" else 1
    elif args.action == "generate" and args.scope == "bulk":
        from dinoexplora_pilot.v2.stage03_bulk import run_generate_bulk

        result = run_generate_bulk(args.config, args.backend)
    elif args.action == "generate":
        from dinoexplora_pilot.v2.stage03 import run_generate

        result = run_generate(args.config, args.backend)
    elif args.action == "prepare_probes" and args.scope == "bulk":
        from dinoexplora_pilot.v2.stage03_bulk import run_prepare_bulk

        result = run_prepare_bulk(args.config)
    elif args.action == "prepare_probes":
        from dinoexplora_pilot.v2.stage03 import run_prepare_probes

        result = run_prepare_probes(args.config)
    elif args.action == "verify_ssl":
        from dinoexplora_pilot.v2.stage04 import run_verify_ssl

        result = run_verify_ssl(args.config)
    else:
        from dinoexplora_pilot.v2.stage02 import run_probe

        result = run_probe(args.config, args.phase, args.protocol)
        print(json.dumps(result, indent=2))
        return 0 if result["checks"][result["phase_check"]] == "PASS" else 1
    print(json.dumps(result, indent=2))
    return 0 if all(status == "PASS" for status in result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
