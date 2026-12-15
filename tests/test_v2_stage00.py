"""V2 Stage 0: V1-compatible identities and draws, metric definitions, write routing and the family roles."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot import detection, probe_targets, stage08, views
from dinoexplora_pilot.v2 import cohort, metrics
from dinoexplora_pilot.v2.common import V2Roots, fingerprint, keyed_rank, v1_stream_rng
from dinoexplora_pilot.v2.evidence import Ledger, group_bootstrap


def test_fingerprint_and_stream_equal_v1() -> None:
    value = {"b": [1, 2.5, "x"], "a": {"z": None, "y": True}}
    assert fingerprint(value) == probe_targets.fingerprint(value)
    mine = v1_stream_rng("evaluation", 0, 0, stage08.BOOTSTRAP_KEY).integers(0, 14, size=(50, 14))
    theirs = views.stream_rng("evaluation", 0, 0, stage08.BOOTSTRAP_KEY).integers(0, 14, size=(50, 14))
    assert np.array_equal(mine, theirs)


def test_group_bootstrap_matches_stage08_weights() -> None:
    families = [f"fam-{i:02d}" for i in range(14)]
    rng = np.random.default_rng(3)
    counts = pd.DataFrame([{"model": m, "family_id": f, "tp": int(rng.integers(1, 50)),
                            "fp": int(rng.integers(1, 50)), "fn": int(rng.integers(1, 50))}
                           for m in ("a", "b") for f in families])
    f1 = group_bootstrap(counts, ["a", "b"], 30, 0)
    w = stage08.bootstrap_weights(14, 30, 0)
    c = counts[counts["model"] == "a"].sort_values("family_id")[["tp", "fp", "fn"]].to_numpy(np.float64)
    pooled = w @ c
    assert np.allclose(f1["a"][1:], 2 * pooled[:, 0] / (2 * pooled[:, 0] + pooled[:, 1] + pooled[:, 2]))
    assert f1["a"][0] == pytest.approx(metrics.micro_f1(*c.sum(axis=0)))


def test_ranked_ap_equals_v1_and_weights_equal_duplication() -> None:
    rng = np.random.default_rng(0)
    scores = rng.choice(np.linspace(0, 1, 40), 300).astype(np.float32)   # many ties
    tp = rng.random(300) < 0.3
    assert metrics.ranked_ap(scores, tp, 150) == pytest.approx(detection.ranked_ap(scores, tp, 150)[0], abs=1e-15)
    family = rng.integers(0, 5, 300)
    refs = np.array([30.0, 25, 40, 20, 35])
    weights = np.array([2.0, 0, 1, 3, 1])
    keep = np.repeat(np.arange(300), weights[family].astype(int))
    literal = detection.ranked_ap(scores[keep], tp[keep], float(refs @ weights))[0]
    assert metrics.weighted_ap(scores, tp, weights[family], float(refs @ weights)) == pytest.approx(literal, abs=1e-12)
    level = metrics.LevelAP(scores, tp, family, refs)
    assert level.ap(weights[None])[0] == pytest.approx(literal, abs=1e-12)
    assert level.ap(np.ones((1, 5)))[0] == pytest.approx(metrics.ranked_ap(scores, tp, refs.sum()), abs=1e-12)


def test_precision_at_k_and_offsets() -> None:
    frame = np.array([0, 0, 0, 1, 1])
    rank = np.array([0, 1, 2, 0, 1])
    tp = np.array([True, False, True, False, True])
    out = metrics.precision_at_k(frame, rank, tp, k=2)
    assert out["p_at_k"] == pytest.approx(2 / 4) and out["candidates"] == 4 and out["coverage"] == 1.0
    assert metrics.offset_ids(np.array([11, 16 + 5]), np.array([0, 32 + 11])).tolist() == [176, 91]
    assert metrics.reference_offset_ids(np.array([10.5, 11.5]), np.array([0.4, -0.6])).tolist() == [160, 207]
    counts = np.zeros(256)
    counts[[176, 80, 3, 91]] = [9, 5, 5, 7]
    assert metrics.top_offsets(counts, 4).tolist() == [176, 91, 3, 80]


def test_primary_sweep_uses_v1_matcher() -> None:
    candidates = pd.DataFrame({"frame_id": ["f", "f", "f", "g"], "row": [10.0, 20, 30, 5], "col": [10.0, 20, 30, 5],
                               "score": [0.9, 0.5, 0.2, 0.7]})
    references = pd.DataFrame({"frame_id": ["f", "f", "g"], "row": [10.5, 31.0, 50.0], "col": [10.0, 30.0, 50.0]})
    sweep = metrics.primary_sweep(candidates, references, [0.1, 0.6]).set_index("threshold")
    assert sweep.loc[0.1, ["tp", "fp", "fn"]].tolist() == [2, 2, 1]
    assert sweep.loc[0.6, ["tp", "fp", "fn"]].tolist() == [1, 1, 2]


def test_guard_refuses_v1_and_outside_paths(tmp_path: Path) -> None:
    v1 = tmp_path / "outputs" / "runs" / "pilot-v1"
    roots = V2Roots(tmp_path / "reports" / "v2", tmp_path / "outputs" / "runs" / "v2", tmp_path / "data_v2", (v1,))
    assert roots.guard(roots.stage_dir(0) / "checks.csv") == (roots.reports / "stage_00" / "checks.csv").resolve()
    with pytest.raises(PermissionError):
        roots.guard(v1 / "run_plan.json")
    with pytest.raises(PermissionError):
        roots.guard(tmp_path / "reports" / "stage_00" / "checks.csv")


def test_ledger_statuses() -> None:
    ledger = Ledger()
    assert ledger.add("s", "number", "x", 0.5, 0.5 + 1e-13, 1e-12)
    assert ledger.add("s", "range", "x", [0.1, 0.2], 0.15)
    assert not ledger.add("s", "range", "x", [0.1, 0.2], 0.25)
    assert ledger.add("s", "recorded", "x", 0.3, None)
    assert ledger.add("s", "text", "x", "epoch005", "epoch005")
    assert ledger.table()["status"].tolist() == ["PASS", "PASS", "FAIL", "RECORDED", "PASS"]


def test_union_families_keeps_v1_ids_and_links_orientations() -> None:
    links = pd.DataFrame({"entity": ["s1", "s2", "o1", "o1", "s3", "s4"],
                          "key": ["mat_id", "mat_id", "mat_id", "parent_uuid", "pretty_formula", "pretty_formula"],
                          "value": ["m1", "m2", "m1", "s1", "X", "X"]})
    family = cohort.union_families(links, ["s1", "s2", "s3", "s4"])
    assert family["o1"] == family["s1"] != family["s2"]
    assert family["s3"] == family["s4"]
    assert family["s3"] == "fam-" + hashlib.sha256(b"s3,s4").hexdigest()[:12]
    with pytest.raises(ValueError):
        cohort.union_families(pd.DataFrame({"entity": ["o9"], "key": ["mat_id"], "value": ["m9"]}), ["s1"])


def test_roles_are_keyed_disjoint_and_skip_used_families() -> None:
    cfg = {"cohort": {"version": "toy", "seed": 0, "systems": ["cubic", "triclinic"],
                      "per_system": {"fresh_test": 2, "fresh_validation": 1, "train_expansion": 2}}}
    rows = []
    for system in ("cubic", "triclinic"):
        for i in range(8):
            fid = f"fam-{system[:3]}{i}"
            rows.append({"family_id": fid, "stratum": system, "eligible": True, "v1_role": "",
                         "dev_usage": "gate4" if i == 0 else "", "v1_split": "",
                         "holdout_rank": keyed_rank("toy", 0, "holdout", fid),
                         "expansion_rank": keyed_rank("toy", 0, "train_expansion", fid)})
    fam = pd.DataFrame(rows)
    fam.loc[1, "v1_role"] = "v1_test_retired"
    fam["fresh_eligible"] = fam["eligible"] & (fam["v1_role"] == "") & (fam["dev_usage"] == "")
    fam["expansion_eligible"] = fam["eligible"] & (fam["v1_role"] == "")
    roles, strata = cohort.assign_roles(cfg, fam)
    roles = roles.set_index("family_id")["role"]
    assert roles["fam-cub0"] in ("train_expansion", "reserve_used")
    assert roles["fam-cub1"] == "v1_test_retired"
    assert strata[["fresh_test", "fresh_validation", "train_expansion"]].to_numpy().tolist() == [[2, 1, 2], [2, 1, 2]]
    # The same families are chosen whatever the row order.
    again, _ = cohort.assign_roles(cfg, fam.sample(frac=1, random_state=1))
    assert again.set_index("family_id")["role"].sort_index().equals(roles.sort_index())


def test_scale_table_updates_per_epoch() -> None:
    cfg = {"planning": {"training_families": [21, 63], "exposures_per_family": 75, "batch": 32, "horizons": [500]}}
    table = cohort.scale_table(cfg).set_index("families")
    assert table.loc[21, "updates_per_epoch"] == 50 and table.loc[21, "tail"] == 7
    assert table.loc[63, "updates_per_epoch"] == 148 and table.loc[63, "tail"] == 21
