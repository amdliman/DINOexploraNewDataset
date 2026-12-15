"""Package command line. Each stage adds the action it first uses: ``plan`` (Stage 1), ``generate_smoke`` (Stage 2),
``audit_labels``, ``generate_pilot`` and ``prepare_probes`` (Stage 3), ``verify_views`` (Stage 4), ``verify_model``
(Stage 5), ``verify_detector`` and the informational ``probe_budget`` diagnostic (Stage 6), ``pilot_plan``,
``run_one_cycle``, ``resume``, ``locked_test`` and ``review_saved_run`` (Stage 7).

.. code-block:: bash

    cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
    /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot plan --config configs/pilot.yaml
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from dinoexplora_pilot.config import DEFAULT_CONFIG


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the action and run it; the exit code is 0 when every check the action writes passes.

    .. code-block:: python

        main(["plan", "--config", "configs/pilot.yaml"])
    """
    parser = argparse.ArgumentParser(prog="python -m dinoexplora_pilot", description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="Stage 1: freeze the cohort, split and display panels; print and save the "
                                           "split, eligibility and cost tables under reports/stage_01/")
    plan.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    smoke = actions.add_parser("generate_smoke", help="Stage 2 (GPU): sampler checks, smoke quartets of two training "
                                                      "specimens, archive parity, restart test and smoke manifest")
    smoke.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    audit = actions.add_parser("audit_labels", help="Stage 3 (CPU): legacy A7 fixtures and the optics, thermal and "
                                                    "noise label controls on the smoke data; tables, figures and "
                                                    "checks under reports/stage_03/")
    audit.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    pilot = actions.add_parser("generate_pilot", help="Stage 3 (GPU): one native field per held-out specimen across "
                                                      "the 3 alpha, archive training quartets and the clean manifest "
                                                      "under $PILOT/clean; evidence and S3-04 under reports/stage_03/")
    pilot.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    probes = actions.add_parser("prepare_probes", help="Stage 3 (CPU): A7 labels of every clean train/validation "
                                                       "frame and the train-only target weight under "
                                                       "$PILOT/labels; evidence, figures and S3-05 under "
                                                       "reports/stage_03/")
    probes.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    sampler = actions.add_parser("verify_views", help="Stage 4 (CPU): online view sampler on toy and real training "
                                                      "quartets, trainer-boundary faults, dose/count statistics and "
                                                      "the input-space comparison; evidence under reports/stage_04/")
    sampler.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    model = actions.add_parser("verify_model", help="Stage 5 (GPU): ExPLoRA student and EMA teacher at step zero, the "
                                                    "six-pair DINO and KoLeo loss against float64, one permitted and "
                                                    "one skipped update, schedules and the production preflight; "
                                                    "evidence under reports/stage_05/")
    model.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    model.add_argument("--device", default="cuda", help="cuda (the check); cpu gives PENDING rows (development only)")
    detector = actions.add_parser("verify_detector", help="Stage 6 (GPU): one-layer detector checks, decoding/matching/"
                                                          "AP fixtures, the pretrained head fit and its train and "
                                                          "validation baseline with complete Parquet exports; "
                                                          "evidence under reports/stage_06/")
    detector.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                          help="project configuration (configs/pilot.yaml)")
    detector.add_argument("--device", default="cuda", help="cuda (the check); cpu gives PENDING rows (development only)")
    budget = actions.add_parser("probe_budget", help="Stage 6 diagnostic (GPU, informational): fresh pretrained fits "
                                                     "at 5/20/50/100 epochs beside their mean training maps and the "
                                                     "pre-declared decision rule; evidence under "
                                                     "reports/stage_06_probe_budget/")
    budget.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project configuration (configs/pilot.yaml)")
    budget.add_argument("--device", default="cuda", help="cuda (the diagnostic); cpu gives PENDING (development only)")
    stage7_help = {
        "pilot_plan": ("Stage 7 (CPU): write the pilot's run_plan.json once (arms, paired seeds, horizon, milestones, "
                       "selection rule, metrics, contrasts, locked-test design), or check it against the committed "
                       "plan"),
        "run_one_cycle": ("Stage 7 (GPU): for each selected arm and seed, train the next SSL cycle from the last "
                          "committed boundary, commit latest, evaluate the milestone (fresh head, clean validation, "
                          "mean-map floor, patch change), rank, save best; outputs under pilot.runs_dir/<run_id>/ and "
                          "reports/stage_07/"),
        "resume": ("Stage 7 (GPU): as run_one_cycle, but refuses a run with no committed boundary; first reproduces "
                   "the committed boundary in this new process"),
        "locked_test": ("Stage 7 (GPU, once): refuses unless every run is final; writes selection_lock.json, then "
                        "opens the test split (A7 lists derived here) and scores pretrained and each run's "
                        "validation winner on identical clean test frames, with Parquet exports and seeded panels"),
        "review_saved_run": ("Stage 7 (CPU, read-only): rebuild reports/stage_07/ and its checks from the saved run "
                             "without writing to the run"),
    }
    for name, text in stage7_help.items():
        stage7 = actions.add_parser(name, help=text)
        stage7.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                            help="project configuration (configs/pilot.yaml)")
        stage7.add_argument("--run-id", default=None, help="run ID (default pilot.run_id)")
        stage7.add_argument("--device", default="cuda", help="cuda (the pilot); cpu only for development dry runs")
        stage7.add_argument("--arms", nargs="+", default=None, help="subset of the planned adapted arms (default all)")
        stage7.add_argument("--seeds", nargs="+", type=int, default=None,
                            help="subset of the planned SSL seeds (default all)")
    args = parser.parse_args(argv)

    if args.action == "plan":
        from dinoexplora_pilot.plan import run_plan

        return 0 if run_plan(args.config) else 1
    if args.action == "generate_smoke":
        from dinoexplora_pilot.smoke import run_smoke

        return 0 if run_smoke(args.config) else 1
    if args.action == "audit_labels":
        from dinoexplora_pilot.stage03 import run_audit

        return 0 if run_audit(args.config) else 1
    if args.action == "generate_pilot":
        from dinoexplora_pilot.pilot_data import run_generate_pilot

        return 0 if run_generate_pilot(args.config) else 1
    if args.action == "prepare_probes":
        from dinoexplora_pilot.pilot_data import run_prepare_probes

        return 0 if run_prepare_probes(args.config) else 1
    if args.action == "verify_views":
        from dinoexplora_pilot.stage04 import run_verify

        return 0 if run_verify(args.config) else 1
    if args.action == "verify_model":
        from dinoexplora_pilot.stage05 import run_verify as run_model_check

        return 0 if run_model_check(args.config, device=args.device) else 1
    if args.action == "verify_detector":
        from dinoexplora_pilot.stage06 import run_verify as run_detector_check

        return 0 if run_detector_check(args.config, device=args.device) else 1
    if args.action == "probe_budget":
        from dinoexplora_pilot.probe_budget import run_diagnostic

        return 0 if run_diagnostic(args.config, device=args.device) else 1
    if args.action in ("pilot_plan", "run_one_cycle", "resume", "locked_test", "review_saved_run"):
        from dinoexplora_pilot.pilot import run_action

        return 0 if run_action(args.config, args.action, run_id=args.run_id, device=args.device, arms=args.arms,
                               seeds=args.seeds) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
