"""Generator on a tiny CPU geometry (write, reuse, interrupted rewrite, refusal), manifest validation and metrics."""

import json
from pathlib import Path

import abtem
import numpy as np
import pandas as pd
import pytest
from ase import Atoms

from dinoexplora_pilot.generate import (
    MANIFEST_REQUIRED,
    GenerationPlan,
    Specimen,
    generate_group,
    publish_manifest,
    sidecar_path,
    validate_manifest,
)
from dinoexplora_pilot.physics import Geometry, Refused, validate_training_file
from dinoexplora_pilot.smoke import compare_stacks, log_image_error, max_rel_error
from dinoexplora_pilot.stage02 import SLOT_ORDER, slot_checks

GEOMETRY = Geometry(cell=(8.0, 8.0, 40.0), gpts=32)
SPECS = {name: {"condition_id": name, "fp_seed_salt": "A", "random_azimuths": [],
                "optics": {k: {"semiangle_mrad": 20.0, "aberrations": aberrations} for k in ("1", "2", "4")}}
         for name, aberrations in (("wide", {}), ("wide_defocus", {"C10": -50.0}))}


def _specimen() -> Specimen:
    atoms = Atoms("Si4", positions=[[2, 2, 5], [6, 2, 15], [2, 6, 25], [6, 6, 35]], cell=[8, 8, 40], pbc=True)
    beam = atoms.copy()
    beam.positions[:, 2] = 40 - beam.positions[:, 2]
    beam.set_cell([8, 8, 60], scale_atoms=False)
    beam.pbc = (True, True, False)
    rows = pd.DataFrame({"probeSemiangle": [1, 2, 4], "sim_id": ["s1", "s2", "s4"], "numSlices": [10] * 3,
                         "sliceThickness": [2] * 3, "realspacePixelSizeX": [0.25] * 3})
    return Specimen("toy", rows, Path("toy.xyz"), "0" * 64, beam, np.full(4, 0.05))


def test_generator_writes_reuses_and_rewrites_only_incomplete_stacks(tmp_path: Path) -> None:
    plan = GenerationPlan(tmp_path, SPECS, GEOMETRY, master_seed=1, backend="cpu")
    specimen, matrix = _specimen(), {0: ["wide", "wide_defocus"], 1: ["wide"]}
    with abtem.config.set({"device": "cpu", "precision": "float32", "diagnostics.progress_bar": False}):
        first = generate_group(plan, specimen, 0, 0.5, [2], matrix, log=lambda _: None)
        assert [s["cache_hit"] for s in first] == [False] * 3
        for stack in first:
            validate_training_file(Path(stack["path"]), GEOMETRY)
        # One potential per field: its optics share dataPots; the two fields differ.
        assert first[0]["targets_sha256"] == first[1]["targets_sha256"] != first[2]["targets_sha256"]
        assert first[0]["potential_id"] == first[1]["potential_id"]

        assert all(s["cache_hit"] for s in generate_group(plan, specimen, 0, 0.5, [2], matrix, log=lambda _: None))

        # Interrupted job: no sidecar and a stale temporary file. Only that stack is rewritten.
        probe = Path(first[2]["path"])
        sidecar_path(probe).unlink()
        stale = probe.with_name(probe.name + ".tmp-interrupted")
        stale.write_bytes(b"partial")
        third = generate_group(plan, specimen, 0, 0.5, [2], matrix, log=lambda _: None)
        assert [s["cache_hit"] for s in third] == [True, True, False] and not stale.exists()
        assert third[2]["targets_sha256"] == first[2]["targets_sha256"]

        # A truncated or altered file is not reused.
        with open(first[0]["path"], "ab") as f:
            f.write(b"\0")
        fourth = generate_group(plan, specimen, 0, 0.5, [2], matrix, log=lambda _: None)
        assert [s["cache_hit"] for s in fourth] == [False, True, True]

        # A sidecar written with another identity is refused, not overwritten.
        side = sidecar_path(Path(first[1]["path"]))
        record = json.loads(side.read_text())
        record["identity"]["recipe"] = "another recipe"
        side.write_text(json.dumps(record))
        with pytest.raises(Refused, match="another identity"):
            generate_group(plan, specimen, 0, 0.5, [2], matrix, log=lambda _: None)


def _manifest(tmp_path: Path) -> pd.DataFrame:
    rows = []
    for field, target in (("field-a", "tgt-a"), ("field-b", "tgt-b")):
        path = tmp_path / f"{field}.h5"
        path.write_bytes(b"x")
        for depth in (20, 40):
            row = {c: "v" for c in MANIFEST_REQUIRED}
            row |= {"field_id": field, "target_id": f"{target}/d{depth:03d}", "view_id": f"{field}/d{depth:03d}",
                    "candidate_id": field, "depth_A": depth, "path": str(path), "source": "generated",
                    "generator_version": "g1", "pairing": "ok", "probe_sum": 1.0}
            rows.append(row)
    return pd.DataFrame(rows)


def test_manifest_validation_and_atomic_publication(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    assert validate_manifest(manifest) == []
    summary = publish_manifest(manifest, tmp_path / "out" / "manifest.parquet")
    assert summary["rows"] == 4 and pd.read_parquet(summary["path"]).equals(manifest)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["manifest.parquet"]

    broken = pd.concat([manifest, manifest.iloc[[0]]])
    assert any("duplicate view" in p for p in validate_manifest(broken))
    two_targets = manifest.copy()
    two_targets.loc[1, "target_id"] = "tgt-z/d020"
    two_targets.loc[1, "depth_A"] = 20
    two_targets.loc[1, "view_id"] = "other"
    assert any("more than one target" in p for p in validate_manifest(two_targets))
    shared = manifest.copy()
    shared.loc[2, "target_id"] = manifest.loc[0, "target_id"]
    assert any("shared by two fields" in p for p in validate_manifest(shared))
    unpaired = manifest.assign(pairing=["ok", "dataPots digest differs", "ok", "ok"])
    assert any("pairing" in p for p in validate_manifest(unpaired))
    Path(manifest.loc[0, "path"]).unlink()
    assert any("missing files" in p for p in validate_manifest(manifest))
    with pytest.raises(Refused):
        publish_manifest(manifest, tmp_path / "out" / "manifest.parquet")


def test_parity_metrics() -> None:
    rng = np.random.default_rng(0)
    stack = {"dataMeas": rng.uniform(0, 1e-2, (8, 8, 3)).astype(np.float32),
             "dataProbe": rng.uniform(0, 1, (8, 8)).astype(np.float32),
             "dataPots": rng.uniform(0, 5, (8, 8, 3)).astype(np.float32),
             "dataQz": rng.uniform(-1, 1, (8, 8, 3)).astype(np.float32)}
    same = compare_stacks(stack, stack)
    assert same["image_log_l2"] == same["targets_max_rel"] == same["probe_sum_rel"] == 0 and same["targets_bitwise"]
    assert log_image_error(stack["dataMeas"] * 1.01, stack["dataMeas"]) > 0
    assert max_rel_error(stack["dataPots"] * 1.5, stack["dataPots"]) == pytest.approx(0.5, rel=1e-6)


def test_slot_checks_catch_a_misrouted_field() -> None:
    fields = ["f0", "f1", "f1", "f2", "f3"]
    resolved = pd.DataFrame({"slot": [s for s, _ in SLOT_ORDER], "role": [r for _, r in SLOT_ORDER],
                             "field_id": fields, "target_id": [f"t{f}" for f in fields],
                             "candidate_id": [f"c{i}" for i in range(5)], "path": [f"p{i}" for i in range(5)],
                             "target_digest_ok": True, "probe_sum": [75.0, 70.0, 71.0, 72.0, 83.0],
                             "probe_sum_manifest": [75.0, 70.0, 71.0, 72.0, 83.0], "meas_finite_nonnegative": True})
    assert all(slot_checks(resolved).values())
    misrouted = resolved.assign(field_id=["f0", "f1", "f1", "f0", "f3"], target_id=["t0", "t1", "t1", "t0", "t3"])
    failed = [k for k, v in slot_checks(misrouted).items() if not v]
    assert failed == ["four distinct fields", "four distinct targets"]
