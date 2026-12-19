"""Write and seal the Stage 3D freeze r1 records (protocol ``3D-F1``; V3.8, approved by Iman on 2026-12-18).

Writes ``matrix.json``, ``decision_rules.json``, ``receipt_schema.json`` and ``sources.json`` into
``reports/v3/stage_03d/freeze_r1`` next to the hand-written ``DESIGN.md`` and ``AMENDMENTS.md``, checks every rule
that appears in more than one file against the others, then writes ``SHA256SUMS`` and makes the folder read-only.
Metadata only: git objects, file digests and small JSON records; no array, label, checkpoint or prediction is read.
Refuses to run when the folder is already sealed.

.. code-block:: bash

    cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
    CUDA_VISIBLE_DEVICES= /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -I \
        verification/v3_stage03d_freeze_r1.py
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT = Path("/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset")
REPORTS = PROJECT / "reports" / "v3"
OUT = REPORTS / "stage_03d" / "freeze_r1"
PROTOCOL = "3D-F1"
REVISIONS = {"v3_7_scope": "500f6acf3fc1116d0c0e973b62d96696bad78932",
             "proposal_r1": "b0574c441adcad4446a3f0c7477c7a6f6615fc84",
             "v3_8_amendments": "c936576ee93f97eb09c0d9c7c931f5e03096335c"}
CONDITIONS = ("clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
PHYSICAL = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}
SEEDS = {"h0": {"probe_seed": 17, "order_seed": 29}, "h1": {"probe_seed": 19, "order_seed": 31}}
DOSE = 3776776.235382502
COUNT_SEED = 20261209
SNAPSHOTS = {
    "stage01a": ("stage_01/verified_job63282574", "bbaa7ee62814ec19bf683ed9597f03ab6bcdc0490ce8143bf13caef4f38c7766"),
    "stage03a": ("stage_03a/verified_job63381268", "ad3e837aaae0ca834113c710fd580dd17f0b86ed97191cc27930b93a828432b8"),
    "stage03c": ("stage_03c/verified_job63426720", "54f8595ae74b4be4edf4f3362ba4674e4bd81c82e12fa218852d4109b2d0757d"),
    "replay_r3": ("stage_03c_replay/verified_job63454506",
                  "13e1e75ed8fa2322f5cc8f8d2a4754eb23e79a6126e3f33d8aa8ec2494527ff8"),
    "freeze_r3": ("stage_03c/freeze_r3", "6d9713d3bf43812c444aa5f9e1ae1d40d94fa7d46207e93b490b630283a90863"),
}
# Reused IMG fits: seed -> (snapshot key, fit folder, replay r3 unit folder prefix).
IMG_REUSE = {"h0": ("stage03a", "IMG", "A_IMG_h0"), "h1": ("stage03c", "IMG_h1", "A_IMG_h1")}
PROMPTS = {"v3_8": "prompts/V3_8_Stage_3D_Implementation.md", "v3_7": "prompts/V3_7_Probe_Conditioned_IMG_Design.md",
           "master": "prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md"}
REUSED_CODE = ("src/dinoexplora_pilot/views.py", "src/dinoexplora_pilot/counting.py",
               "src/dinoexplora_pilot/v2/controls.py", "src/dinoexplora_pilot/v2/patch.py",
               "src/dinoexplora_pilot/v2/physical_transfer_data.py", "src/dinoexplora_pilot/probe.py",
               "src/dinoexplora_pilot/v3/readout.py", "src/dinoexplora_pilot/v3/stage03a.py",
               "src/dinoexplora_pilot/v3/stage03b.py", "src/dinoexplora_pilot/v3/stage03c.py",
               "src/dinoexplora_pilot/v3/replay03c.py", "src/dinoexplora_pilot/v3/scoring.py",
               "src/dinoexplora_pilot/v3/metrics.py", "src/dinoexplora_pilot/v3/stage01.py",
               "src/dinoexplora_pilot/v3/stage02.py")
HAND_WRITTEN = ("DESIGN.md", "AMENDMENTS.md")


def sha256_bytes(data: bytes) -> str:
    """SHA-256 of bytes.

    .. code-block:: python

        sha256_bytes(b"")
    """
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes.

    .. code-block:: python

        sha256_file(OUT / "DESIGN.md")
    """
    return sha256_bytes(Path(path).read_bytes())


def git(*args: str) -> bytes:
    """Output of a read-only git command in the project.

    .. code-block:: python

        git("rev-parse", "HEAD")
    """
    return subprocess.run(["git", "-C", str(PROJECT), *args], check=True, capture_output=True).stdout


def at(revision: str, rel: str) -> str:
    """SHA-256 of a file as committed at ``revision`` (immutable).

    .. code-block:: python

        at(REVISIONS["proposal_r1"], "V3_STAGE_STATUS.md")
    """
    return sha256_bytes(git("show", f"{revision}:{rel}"))


# ---------------------------------------------------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------------------------------------------------


def fit_name(arm: str, seed: str) -> str:
    """``<arm>_<seed>`` (the head folder name).

    .. code-block:: python

        fit_name("IMG-Angle", "h0")   # 'IMG-Angle_h0'
    """
    return f"{arm}_{seed}"


def build_partitions() -> list[dict[str, Any]]:
    """Every logical evaluation partition with the branches that include it.

    .. code-block:: python

        len(build_partitions())   # 62
    """
    out: list[dict[str, Any]] = []

    def add(arm: str, seed: str, cond: str, weights: str, kernel: str | None, branches: Sequence[str],
            source: str) -> None:
        out.append({"id": f"3D:{arm}:{seed}:{cond}", "arm": arm, "seed": seed, "condition": cond,
                    "weights": weights, "kernel": kernel, "branches": list(branches), "source": source,
                    "folder": f"{arm}_{seed}/{cond}"})

    for seed in SEEDS:
        for cond in CONDITIONS:
            add("IMG", seed, cond, fit_name("IMG", seed), None, ("B1", "B2", "B4"), "reused_after_parity")
    for seed in SEEDS:
        for cond in CONDITIONS:
            add("IMG-Fixed", seed, cond, fit_name("IMG-Fixed", seed), "fixed", ("B1", "B2", "B4"), "new_fit")
    for seed in SEEDS:
        for cond in CONDITIONS:
            add("IMG-Angle", seed, cond, fit_name("IMG-Angle", seed), "angle", ("B1", "B2"), "new_fit")
    for seed in SEEDS:
        add("D-cal", seed, "alpha105_E", fit_name("IMG-Angle", seed), "nominal", ("B1", "B2"), "swap")
    for seed in SEEDS:
        for cond in CONDITIONS:
            add("IMG-Matched", seed, cond, fit_name("IMG-Angle", seed), "matched", ("B2",), "swap")
    return out


CONTRASTS = {
    "C1": {"left": "IMG-Angle", "right": "IMG", "label": "IMG-Angle - IMG", "vs_img": True},
    "C2": {"left": "IMG-Fixed", "right": "IMG", "label": "IMG-Fixed - IMG", "vs_img": True},
    "C3": {"left": "IMG-Angle", "right": "IMG-Fixed", "label": "IMG-Angle - IMG-Fixed (angle increment)",
           "vs_img": False},
    "C4": {"left": "IMG-Matched", "right": "IMG", "label": "IMG-Matched - IMG (inference-time swap)", "vs_img": True},
    "C5": {"left": "IMG-Matched", "right": "IMG-Fixed", "label": "IMG-Matched - IMG-Fixed", "vs_img": False},
    "C6": {"left": "IMG-Matched", "right": "IMG-Angle", "label": "IMG-Matched - IMG-Angle", "vs_img": False},
    "D-cal": {"left": "D-cal", "right": "IMG-Angle", "label": "D-cal - IMG-Angle on alpha105_E (kernel sensitivity)",
              "vs_img": False, "conditions": ["alpha105_E"]},
}
BRANCHES = {
    "B0": {"order": 1, "enabled": True, "action": "stop_failure_record", "fits": [], "partitions": 0,
           "primary": None, "contrasts": [], "fit_check": None},
    "B3": {"order": 2, "enabled": False, "action": "stop_for_review", "fits": [], "partitions": 0, "primary": None,
           "contrasts": [], "fit_check": None,
           "note": "disabled: distinct Matched training inputs contradict the locked design; no six-fit expansion"},
    "B4": {"order": 3, "enabled": True, "action": "run", "fits": ["IMG-Fixed_h0", "IMG-Fixed_h1"], "partitions": 24,
           "primary": "C2", "contrasts": ["C2"], "fit_check": "IMG-Fixed_h0"},
    "B2": {"order": 4, "enabled": True, "action": "run",
           "fits": ["IMG-Fixed_h0", "IMG-Fixed_h1", "IMG-Angle_h0", "IMG-Angle_h1"], "partitions": 50,
           "primary": "C4", "contrasts": ["C4", "C1", "C2", "C3", "C5", "C6", "D-cal"], "fit_check": "IMG-Angle_h0"},
    "B1": {"order": 5, "enabled": True, "action": "run",
           "fits": ["IMG-Fixed_h0", "IMG-Fixed_h1", "IMG-Angle_h0", "IMG-Angle_h1"], "partitions": 38,
           "primary": "C1", "contrasts": ["C1", "C2", "C3", "D-cal"], "fit_check": "IMG-Angle_h0"},
}


def img_reuse() -> dict[str, Any]:
    """The reused IMG identities from the verified snapshots (small JSON records only).

    .. code-block:: python

        img_reuse()["h0"]["initial_state"]
    """
    out = {}
    for seed, (snap, fit, unit) in IMG_REUSE.items():
        folder = REPORTS / SNAPSHOTS[snap][0]
        record = json.loads((folder / "heads" / fit / "fit.json").read_text())
        inputs = json.loads((folder / "inputs.json").read_text())
        out[seed] = {"snapshot": snap, "path": str(folder.relative_to(PROJECT)), "fit": fit,
                     "probe_seed": SEEDS[seed]["probe_seed"], "order_seed": SEEDS[seed]["order_seed"],
                     "initial_state": record["initial_state"], "batch_order_50": record["batch_order"]["50"],
                     "epoch_050_state": record["epoch_states"]["50"], "updates": record["updates"],
                     "order_sha256": inputs["order_sha256"],
                     "candidates": f"candidates/{fit}/e050/<condition>.parquet",
                     "partitions": f"partitions/{fit}/e050/<condition>/",
                     "replay_r3_rules": {c: f"partitions/{unit}_{c}/rules.npz" for c in PHYSICAL}}
        # 3A's fit record has no seed fields (its job ran IMG at the run's seeds, recorded in inputs.json).
        seeds = (record.get("probe_seed", inputs["probe_seed"]), record.get("order_seed", inputs["order_seed"]))
        out[seed]["seed_check"] = seeds == (SEEDS[seed]["probe_seed"], SEEDS[seed]["order_seed"])
    return out


def build_matrix(written: str) -> dict[str, Any]:
    """The machine-readable comparison matrix.

    .. code-block:: python

        matrix = build_matrix("2026-12-18T00:00:00Z")
    """
    parts = build_partitions()
    return {
        "stage": "3D", "protocol_id": PROTOCOL, "revision": "freeze_r1", "written": written,
        "status": "FROZEN_FOR_IMPLEMENTATION; RUN_NOT_APPROVED",
        "conditions": list(CONDITIONS), "physical_weights": PHYSICAL, "composite": "physical_mean",
        "reported_separately": ["clean", "nominal_counted"],
        "arms": {
            "IMG": {"channel3": "X3 (log window)", "kernel": None, "weights": "IMG", "training": "reused after parity"},
            "IMG-Fixed": {"channel3": "Z(M, P_fixed)", "kernel": "fixed", "weights": "IMG-Fixed", "training": "new"},
            "IMG-Angle": {"channel3": "Z(M, P_angle)", "kernel": "angle", "weights": "IMG-Angle", "training": "new"},
            "IMG-Matched": {"channel3": "Z(M, P_matched)", "kernel": "matched", "weights": "IMG-Angle",
                            "training": "none: IMG-Angle weights, inference-time swap (B2 only)"},
            "D-cal": {"channel3": "Z(M, P_nominal)", "kernel": "nominal", "weights": "IMG-Angle",
                      "training": "none: IMG-Angle weights", "conditions": ["alpha105_E"]},
        },
        "seeds": SEEDS,
        "fits": {fit_name(a, s): {"arm": a, "seed": s, **SEEDS[s], "updates": 1250, "epochs": 50, "batch": 64,
                                  "checkpoint_epoch": 50, "initial_state": "= IMG of the same seed",
                                  "batch_order": "= IMG of the same seed"}
                 for a in ("IMG-Fixed", "IMG-Angle") for s in SEEDS},
        "img_reuse": img_reuse(),
        "branch_order": sorted(BRANCHES, key=lambda b: BRANCHES[b]["order"]),
        "branches": BRANCHES,
        "contrasts": CONTRASTS,
        "partitions": parts,
        "operating": {"budgets": [25, 50, 100, 650], "main_budget": 50, "sensitivity_budgets": [25, 100],
                      "diagnostic_budget": 650, "fixed_rules": ["R050", "END"], "threshold": 0.5, "radius_px": 2.0,
                      "rate_tolerance": {"floor": 1.0, "relative": 0.002},
                      "curve": {"fine": [0, 100, 1], "coarse": [110, 2000, 10]}},
        "coverage": {"K": [100, 800], "decisive": "paired_minimum", "radius_px": 2.0,
                     "order": "stored rank (float32 score descending, ties by decoder rank)"},
        "overlap_bins": [0.0, 1.0, 1.5, 2.0, "inf"],
        "figures": {"crop": {"rows": [64, 192], "cols": [64, 192]}, "condition": "nominal_counted",
                    "hash_prefix": "stage3d-figure-r1|", "crowded_angle": 4, "curve_fp_range": [5, 1000]},
        "v2_sample": {"frames_per_population": 64, "hash_prefix": "stage3d-v2-sample|", "tolerance": 1e-6},
        "fit_check_updates": 25,
        "counts": {b: v["partitions"] for b, v in BRANCHES.items()},
    }


# ---------------------------------------------------------------------------------------------------------------------
# Decision rules and receipt schema
# ---------------------------------------------------------------------------------------------------------------------


def build_rules() -> dict[str, Any]:
    """Audit, branch, parity, uncertainty and the three conclusions in machine form.

    .. code-block:: python

        rules = build_rules()
    """
    return {
        "protocol_id": PROTOCOL,
        "audit": {
            "tolerances": {"tau_round": 1e-5, "tau_info": 1e-2, "r50_px": 0.5, "centroid_px": 0.05,
                           "key_match_mrad": 1e-9, "z_abs_report": 10.0, "determinism_frames": 16},
            "rel_l2": "||a - b||_2 / ||b||_2 over all 65,536 pixels, float64 accumulation; b = the reference named "
                      "second; a zero denominator is invalid input (B0)",
            "percentile": "numpy.percentile(values, 95) (linear interpolation) over the population's members",
            "classes": [["identical", "every member bitwise equal"], ["redundant", "max rel L2 <= tau_round"],
                        ["distinguishable", "p95 rel L2 >= tau_info"], ["ambiguous", "otherwise; never a claim"]],
            "response_metrics": "descriptive only (no branch role)",
            "items": {
                "A1-ch": {"level": "final", "population": "T and every D_c",
                          "compare": "channels 1-2 of every arm = X1-X2; IMG input = X", "fail": "B0"},
                "A1-tmpl": {"level": "kernel", "population": "21 stacks per training key",
                            "compare": "stack probe vs template", "pass": ["identical", "redundant"], "fail": "B0"},
                "A1-train": {"level": "final", "population": "T", "compare": "Matched vs Angle",
                             "pass": ["identical"], "fail": "B3"},
                "A2": {"level": "final", "population": "T at 1 and 4 mrad (1,050 frames)", "compare": "Angle vs Fixed",
                       "pass": ["distinguishable"], "fail": "B4"},
                "A3": {"level": "final", "population": "each D_c", "compare": "Matched vs Angle",
                       "b2_if": "distinguishable in >= 1 condition"},
                "A4": {"level": "kernel", "population": "21 nominal + 21 alpha105_E development stacks",
                       "compare": "own probe vs template at its key", "b2_requires": ["identical", "redundant"]},
                "A5a": {"level": "final", "population": "D_astig_D",
                        "compare": "own vs next specimen's astig_D probe (cyclic sorted family_id), same nominal angle",
                        "b2_requires": ["identical", "redundant"]},
                "A5b": {"level": "final", "population": "D_defocus_p_B and D_defocus_m_C, each",
                        "compare": "own vs the opposite-sign defocus probe of the same logical frame",
                        "b2_requires": ["identical", "redundant"]},
                "A6": {"level": "input", "population": "every counted D_c",
                       "compare": "preprocess(M) vs production evaluation_images, bitwise", "fail": "B0"},
                "A7": {"level": "final", "population": "D_alpha105_E", "compare": "Nominal vs Angle (D-cal)",
                       "role": "reported; expected distinguishable"},
                "A8": {"level": "values", "population": "all",
                       "compare": "finite C and Z; s, a finite > 0; 16 keyed frames recomputed bitwise; |Z| > 10 share",
                       "fail": "B0"},
                "A9": {"level": "geometry", "population": "every template", "compare": "r50 and centroid",
                       "fail": "B0"},
                "A10": {"level": "integrity", "population": "inputs",
                        "compare": "splits within {train, validation}; 21 + 7 disjoint families; 1,575 / 525 frames; "
                                   "manifest and challenge digests; stack file SHA-256 = manifest", "fail": "B0"},
            },
        },
        "branch_rule": [
            {"branch": "B0", "if_any": ["pins", "fixtures", "A1-ch", "A1-tmpl", "A6", "A8", "A9", "A10",
                                        "missing_library_key", "leakage"]},
            {"branch": "B3", "if": "A1-train != identical"},
            {"branch": "B4", "if": "A2 != distinguishable"},
            {"branch": "B2", "if_all": ["A3 distinguishable in >= 1 condition", "A4 in {identical, redundant}",
                                        "A5a in {identical, redundant}", "A5b in {identical, redundant} (both)"]},
            {"branch": "B1", "if": "otherwise"},
        ],
        "matched_withheld": "A3 distinguishable but A4 or A5 fails: branch B1, receipt records the failing item",
        "alias": "only if the model weights and the complete evaluation tensors (525 frames x 3 channels) are bitwise "
                 "identical; logged; never rescored",
        "parity": {
            "P1": {"test": "audit X = production inputs", "tolerance": "bitwise"},
            "R1": {"test": "order_sha256 (3A, 3C inputs.json); 3A record keys; initial_state and batch_order['50'] "
                           "(fit.json)", "tolerance": "exact"},
            "R2": {"test": "25-update prefix replay, IMG h0 and h1", "tolerance": "exact state digests"},
            "R3": {"test": "e050 inference replay on six conditions", "tolerance": "bitwise candidates"},
            "R4": {"test": "reused partition files and scorer", "tolerance": "manifest digests; rescoring <= 1e-12"},
            "KA": {"test": "IMG operating rows vs replay r3 rules.npz", "tolerance": "bitwise (NaN = NaN)"},
            "integrity_failure": "stop",
            "reuse_limitation": {"when": "R2 or R3 fails with P1, R1, R4 and GPU type passing",
                                 "requires": "stage03d.img_reuse_limitation.allow_refit = true in the approved run",
                                 "action": "refit IMG h0 and h1 together; never mix", "default": False},
        },
        "uncertainty": {"unit": "family", "draws": 2000, "rows": "point, 2,000 draws, 7 single-family rows",
                        "seed_pairing": "h0 and h1 paired differences averaged inside every draw",
                        "interval": "2.5 and 97.5 percentiles (linear) over finite draws 1..2000",
                        "undefined": "excluded and counted; a NaN bound never meets a criterion",
                        "composite": PHYSICAL},
        "conclusions": {
            "overall": {
                "primary_metric": "irap_px2__frame_balanced__linear",
                "advance_all": [
                    {"id": 1, "metric": "irap_px2__frame_balanced__linear", "stat": "estimate", "op": ">=",
                     "value": 0.010},
                    {"id": 2, "metric": "irap_px2__frame_balanced__linear", "stat": "both_seeds", "op": ">",
                     "value": 0.0},
                    {"id": 3, "metric": "irap_px2__frame_balanced__linear", "stat": "low_95", "op": ">", "value": 0.0},
                    {"id": 4, "metric": "ap_px2", "stat": "low_95", "op": ">", "value": -0.010},
                    {"id": 5, "metric": "B50|all|recall_weak", "stat": "low_95", "op": ">", "value": -0.03},
                    {"id": 6, "metric": "B50|all|recall_strong", "stat": "low_95", "op": ">", "value": -0.03},
                    {"id": 7, "metric": "B50 common-TP mae_difference", "stat": "high_95", "op": "<", "value": 0.05},
                    {"id": 8, "metric": "B50 rate match", "stat": "matched_unexhausted", "op": "==", "value": True}],
                "no_meaningful_gain": {"metric": "irap_px2__frame_balanced__linear", "stat": "high_95", "op": "<",
                                       "value": 0.010},
                "otherwise": "INCONCLUSIVE"},
            "practical": {"budget": 50, "repeat": [25, 100], "metric": "wrecall", "gain": 0.03,
                          "gain_rule": "estimate >= 0.03, both seeds > 0, low_95 > 0, rate-matched and unexhausted",
                          "none_rule": "high_95 < 0.03 with rates matched and unexhausted",
                          "labels": ["PRACTICAL_GAIN", "NO_PRACTICAL_GAIN", "UNRESOLVED"]},
            "weak_recovery": {"all_low_95_above_zero": ["END weakest-quarter geometric coverage",
                                                        "equal-count weakest-quarter coverage at the paired minimum",
                                                        "B50 weakest-quarter one-to-one recall (rate-matched)"],
                              "diagnostic_K": [100, 800],
                              "labels": ["WEAK_RECOVERY", "NO_WEAK_RECOVERY_SHOWN"]},
            "support": "IR-AP low_95 > 0 and both seed points > 0",
            "gatekeeping": "secondaries interpreted only after a primary ADVANCE; never replace a failed primary",
            "recommendation": [
                ["primary not ADVANCE", "RETAIN_IMG"],
                ["B1 ADVANCE and C3 supported", "IMG-Angle"],
                ["B1 ADVANCE, C3 not supported, C2 ADVANCE", "IMG-Fixed"],
                ["B1 ADVANCE, C3 not supported, C2 not ADVANCE", "IMG-Angle (attribution unresolved)"],
                ["B2 ADVANCE, C5 and C6 supported, A4/A5 valid", "IMG-Matched (inference-time swap, simulation only)"],
                ["B2 ADVANCE otherwise", "read as B1 with C1 as the gatekept overall label"],
                ["B4 ADVANCE", "IMG-Fixed"]],
            "weak_peak_qualifier": "a replacement is recommended for weak peaks only if the recommended arm passes the "
                                   "overall and the weak-recovery rules against IMG; otherwise an overall gain without "
                                   "weak recovery is reported explicitly",
        },
        "known_answers_display": {"B50": {"recall_weak": 0.0426, "wrecall": 0.3057, "recall_strong": 0.3602,
                                          "precision": 0.5236, "mae": 0.7397},
                                  "END": {"recall_weak": 0.3752, "fp_per_frame": 1374.6},
                                  "role": "display only; decisive comparison is KA (bitwise vs replay r3 rules.npz)"},
    }


def build_schema() -> dict[str, Any]:
    """The branch receipt schema (JSON-Schema subset; the production writer and the checker both validate it).

    .. code-block:: python

        schema = build_schema()
    """
    cls = {"type": "object", "required": ["class", "n", "n_identical", "max_rel_l2", "p95_rel_l2"],
           "properties": {"class": {"enum": ["identical", "redundant", "distinguishable", "ambiguous"]},
                          "n": {"type": "integer"}, "n_identical": {"type": "integer"},
                          "max_rel_l2": {"type": "number"}, "p95_rel_l2": {"type": "number"}}}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Stage 3D branch receipt",
        "protocol_id": PROTOCOL, "type": "object",
        "required": ["protocol_id", "schema", "freeze_sha256sums", "plan_sha256", "implementation", "inputs",
                     "constants", "fixtures", "integrity", "classes", "branch", "reasons", "fits", "partitions",
                     "aliases", "primary", "contrasts", "matched_claim", "fit_check", "written"],
        "properties": {
            "protocol_id": {"const": PROTOCOL}, "schema": {"const": "3D-receipt-1"},
            "freeze_sha256sums": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "plan_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "implementation": {"type": "object", "description": "module path -> SHA-256 of the running code"},
            "inputs": {"type": "object", "description": "label-free input identities (files, counts, splits)"},
            "constants": {"type": "object", "required": ["s", "a", "dose", "count_seed", "maps"],
                          "properties": {"s": {"type": "number", "exclusiveMinimum": 0},
                                         "a": {"type": "number", "exclusiveMinimum": 0},
                                         "dose": {"const": DOSE}, "count_seed": {"const": COUNT_SEED},
                                         "maps": {"const": 3150}}},
            "fixtures": {"type": "object", "required": ["passed", "total"]},
            "integrity": {"type": "object", "description": "A1-ch, A1-tmpl, A6, A8, A9, A10, keys, leakage: bool"},
            "classes": {"type": "object", "additionalProperties": cls,
                        "description": "item[/population] -> class record (A1-tmpl/<key>, A1-train, A2, A3/<cond>, "
                                       "A4, A5a, A5b/<cond>, A7)"},
            "branch": {"enum": list(BRANCHES)}, "reasons": {"type": "array", "items": {"type": "string"}},
            "fits": {"type": "array", "items": {"type": "string"}},
            "partitions": {"type": "array", "items": {"type": "string"}},
            "aliases": {"type": "array", "items": {"type": "object", "required": ["partition", "alias_of", "why"]}},
            "primary": {"type": ["string", "null"]}, "contrasts": {"type": "array", "items": {"type": "string"}},
            "matched_claim": {"type": "object", "required": ["allowed", "why"]},
            "fit_check": {"type": ["string", "null"]}, "written": {"type": "string"},
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------------------------------


def build_sources(written: str) -> dict[str, Any]:
    """Immutable revisions, file digests, the status reconciliation and every snapshot and data pin.

    .. code-block:: python

        sources = build_sources("2026-12-18T00:00:00Z")
    """
    head = git("rev-parse", "HEAD").decode().strip()
    status = git("status", "--porcelain").decode().splitlines()
    proposal = REPORTS / "stage_03d" / "proposal_r1"
    builder = proposal / "build_proposal_3d_r1.py"
    snaps = {}
    for k, (rel, digest) in SNAPSHOTS.items():
        observed = sha256_file(REPORTS / rel / "SHA256SUMS")
        snaps[k] = {"path": f"reports/v3/{rel}", "sha256sums_sha256": digest, "observed": observed,
                    "ok": observed == digest}
    v2 = PROJECT / "reports/v2/physical_transfer/job_62941819"
    return {
        "stage": "3D", "protocol_id": PROTOCOL, "revision": "freeze_r1", "written": written,
        "git": {"head": head, "status_porcelain": status, "revisions": REVISIONS},
        "prompts": {k: {"path": p, "sha256_at_c936576": at(REVISIONS["v3_8_amendments"], p)} for k, p in PROMPTS.items()},
        "live_files_not_pinned": {
            "V3_STAGE_STATUS.md": {"reason": "live record; pinned only at immutable revisions",
                                   "sha256_at": {r: at(REVISIONS[r], "V3_STAGE_STATUS.md") for r in REVISIONS}},
            "prompts/README.md": {"reason": "live session index; pinned only at immutable revisions",
                                  "sha256_at": {r: at(REVISIONS[r], "prompts/README.md") for r in REVISIONS}}},
        "reconciliation": {
            "status_in_proposal_sources": "9a58f3ce89f9eb62dc5449da69649932494ef597b45a8cf32c20c20ced4a7506",
            "status_at_500f6ac": at(REVISIONS["v3_7_scope"], "V3_STAGE_STATUS.md"),
            "status_at_b0574c4": at(REVISIONS["proposal_r1"], "V3_STAGE_STATUS.md"),
            "finding": "9a58f3ce... is neither committed version. It is reproduced exactly by the b0574c4 status text "
                       "with the four proposal digests and the builder digest of the earlier build (ced83b99..., "
                       "86dca5c0..., 1ebe50b7..., baf5a50e..., builder 9039637c...): the uncommitted intermediate "
                       "status written before the final digest refresh. The earlier-build record files themselves "
                       "were overwritten and their digests remain unverified intermediates.",
            "reproduced": True,
            "pre_session_status": "7df20597484be0d920808182c15a27d48843f3a74b48c7bbc9ee7ca4e0992443 (= 500f6ac)"},
        "proposal_r1": {
            "files": {n: {"sha256": sha256_file(proposal / n),
                          "sha256_at_b0574c4": at(REVISIONS["proposal_r1"], f"reports/v3/stage_03d/proposal_r1/{n}")}
                      for n in ("PROPOSAL.md", "matrix.json", "sources.json", "inventory.json")},
            "builder": {"path": str(builder.relative_to(PROJECT)), "sha256": sha256_file(builder),
                        "recorded": "2110748d9de50787ea0418a735aa70d2ec0dc76b3979e571e597eac90e734e38",
                        "git_ignored": True},
            "builder_copy": {"path": "verification/v3_build_proposal_3d_r1.py",
                             "sha256": sha256_file(PROJECT / "verification/v3_build_proposal_3d_r1.py"),
                             "changes": "output folder argument; refuses the sealed proposal folder",
                             "rebuild": "2026-12-19T04:32Z into a scratch folder: matrix.json identical except "
                                        "git_head and written; inventory identical except G-01 (HEAD moved), G-02 "
                                        "(working tree) and timestamps; sources.json identical except git, timestamps "
                                        "and the live status and index digests"}},
        "freeze_generator": {"path": "verification/v3_stage03d_freeze_r1.py",
                             "sha256": sha256_file(Path(__file__).resolve())},
        "snapshots": snaps,
        "data": {
            "dose": DOSE, "count_seed": COUNT_SEED,
            "dose_source": "reports/v3/stage_01/verified_job63282574/provenance.json",
            "v1_manifest": {"sha256": "0a230f498416bfe0173e34940b8862277bf7d2f28b81b2f929fcfebcc16c1dc7",
                            "read": "filters split in (train, validation)"},
            "probe_frames": {"path": "/pscratch/sd/i/iman/1_datasets/simulated_Bragg/"
                                     "dinov3_explora_physical_views_pilot_v1/labels/probe/frames.parquet",
                             "sha256": "9bbcb3158019ecb93252d2c9267ab014bbeb6e82b1795050c0f30831b04501d1",
                             "read": "identity columns only before the receipt"},
            "development_challenge": {"path": str((v2 / "development_challenge.parquet").relative_to(PROJECT)),
                                      "sha256": sha256_file(v2 / "development_challenge.parquet"),
                                      "identity": "physical_inputs.json development_views"},
            "family_weights": {"path": str((v2 / "family_weights.npz").relative_to(PROJECT)),
                               "sha256": sha256_file(v2 / "family_weights.npz")},
        },
        "reused_code_at_c936576": {p: at(REVISIONS["v3_8_amendments"], p) for p in REUSED_CODE},
        "implementation": "pinned separately at run time: plan.json (module digests) and the branch receipt",
    }


# ---------------------------------------------------------------------------------------------------------------------
# Reconciliation and seal
# ---------------------------------------------------------------------------------------------------------------------


def reconcile(matrix: Mapping[str, Any], rules: Mapping[str, Any], sources: Mapping[str, Any]) -> list[str]:
    """Every rule that appears in more than one file, checked against the others; returns the failures.

    .. code-block:: python

        assert not reconcile(matrix, rules, sources)
    """
    bad: list[str] = []
    design = (OUT / "DESIGN.md").read_text()
    amend = (OUT / "AMENDMENTS.md").read_text()
    parts = matrix["partitions"]
    ids = [p["id"] for p in parts]
    if len(ids) != len(set(ids)) or len({p["folder"] for p in parts}) != len(parts):
        bad.append("partition ids or folders not unique")
    for b, spec in matrix["branches"].items():
        n = sum(b in p["branches"] for p in parts)
        if n != spec["partitions"]:
            bad.append(f"{b}: {n} partitions listed, {spec['partitions']} declared")
        arms = {p["arm"] for p in parts if b in p["branches"]}
        fit_arms = {f.rsplit("_", 1)[0] for f in spec["fits"]}
        if spec["action"] == "run" and not fit_arms <= arms:
            bad.append(f"{b}: a fitted arm has no partition")
        for c in spec["contrasts"]:
            con = matrix["contrasts"][c]
            if not {con["left"], con["right"]} <= arms:
                bad.append(f"{b}: contrast {c} needs an arm outside the branch")
        if spec["primary"] and spec["primary"] != spec["contrasts"][0]:
            bad.append(f"{b}: primary is not the first contrast")
    want = {"B0": 0, "B1": 38, "B2": 50, "B3": 0, "B4": 24}
    if matrix["counts"] != want:
        bad.append(f"counts {matrix['counts']} != {want}")
    if matrix["branches"]["B3"]["enabled"]:
        bad.append("B3 must be disabled")
    if [r["branch"] for r in rules["branch_rule"]] != matrix["branch_order"]:
        bad.append("branch order differs between matrix and rules")
    if abs(sum(matrix["physical_weights"].values()) - 1) > 1e-12:
        bad.append("composite weights do not sum to 1")
    texts = {"DESIGN.md": design, "AMENDMENTS.md": amend}
    needles = {
        "DESIGN.md": ["**38** = 12 IMG + 12 Fixed + 12 Angle + 2 D-cal", "**50** = 38 B1 rows + 12 Matched",
                      "**24** = 12 IMG + 12 Fixed", "3776776.235382502", "20261209", "max rel L2 ≤ 1e-5",
                      "p95 rel L2 ≥ 1e-2", "gain ≥ +0.010", "AP LB > −0.010", "recall\nLB > −0.03",
                      "UB < +0.05 px", "≥ +0.03", "`defocus_p_B` 1/6", "B50 (main development budget)",
                      "IMG-Fixed h0", "m5483_g", "allow_refit", "B0 → B3 → B4 → B2 → B1"],
        "AMENDMENTS.md": ["B0 → B3 → B4 → B2 → B1", "**B3 disabled:**", "**B4 rows added:** 24", "**50**",
                          "**38 logical partitions**", "`3776776.235382502`", "9a58f3ce", "2110748d"],
    }
    for name, words in needles.items():
        for w in words:
            if w not in texts[name]:
                bad.append(f"{name} lacks '{w}'")
    o = rules["conclusions"]["overall"]["advance_all"]
    if [c["value"] for c in o] != [0.010, 0.0, 0.0, -0.010, -0.03, -0.03, 0.05, True]:
        bad.append("overall criteria values changed")
    if rules["conclusions"]["practical"]["gain"] != 0.03 or rules["audit"]["tolerances"]["tau_round"] != 1e-5:
        bad.append("practical gain or tau_round changed")
    if not all(s["ok"] for s in sources["snapshots"].values()):
        bad.append("a snapshot SHA256SUMS digest differs")
    rec = sources["reconciliation"]
    if (rec["status_at_500f6ac"] != "7df20597484be0d920808182c15a27d48843f3a74b48c7bbc9ee7ca4e0992443"
            or rec["status_at_b0574c4"] != "873646930f56473d2c40539b4b089cdc4ee931d79fc53bc31b9fb0723cd01736"):
        bad.append("status digests at the pinned revisions changed")
    p = sources["proposal_r1"]
    if p["builder"]["sha256"] != p["builder"]["recorded"]:
        bad.append("proposal builder differs from its recorded digest")
    if any(v["sha256"] != v["sha256_at_b0574c4"] for v in p["files"].values()):
        bad.append("a proposal r1 record differs from its committed version")
    reuse = matrix["img_reuse"]
    if not all(v["seed_check"] for v in reuse.values()) or {v["order_sha256"] for v in reuse.values()} != {
            "2fec6f2068c9baffbad528299fd3b41ec8dfc3bac798557c01ca35b96d1b9c4a"}:
        bad.append("IMG reuse seeds or training order differ between 3A and 3C")
    return bad


def _json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, default=lambda x: "inf" if x == math.inf else str(x)) + "\n")


def main() -> None:
    """Write the records, reconcile, then seal (refuses a sealed folder).

    .. code-block:: python

        main()
    """
    if (OUT / "SHA256SUMS").exists():
        raise SystemExit(f"{OUT} is sealed; a change needs a new revision")
    missing = [n for n in HAND_WRITTEN if not (OUT / n).exists()]
    if missing:
        raise SystemExit(f"write {missing} first")
    written = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    matrix, rules, schema, sources = build_matrix(written), build_rules(), build_schema(), build_sources(written)
    bad = reconcile(matrix, rules, sources)
    if bad:
        raise SystemExit("not sealed; reconciliation failed:\n  " + "\n  ".join(bad))
    for name, payload in (("matrix.json", matrix), ("decision_rules.json", rules),
                          ("receipt_schema.json", schema), ("sources.json", sources)):
        _json(OUT / name, payload)
    names = sorted([*HAND_WRITTEN, "matrix.json", "decision_rules.json", "receipt_schema.json", "sources.json"])
    sums = "".join(f"{sha256_file(OUT / n)}  {n}\n" for n in names)
    (OUT / "SHA256SUMS").write_text(sums)
    for n in [*names, "SHA256SUMS"]:
        (OUT / n).chmod(0o440)
    OUT.chmod(0o550)
    print(sums + f"SHA256SUMS {sha256_file(OUT / 'SHA256SUMS')}")


if __name__ == "__main__":
    main()
