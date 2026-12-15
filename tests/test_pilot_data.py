"""generate_pilot checks, probe-frame selection and the Stage 3 report merge, on small synthetic tables (CPU)."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from dinoexplora_pilot import pilot_data
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.fields import SAMPLER_VERSION
from dinoexplora_pilot.labels import PairingError
from dinoexplora_pilot.pilot_data import generation_checks, merge_report, probe_views
from dinoexplora_pilot.reporting import CheckRow

SPLIT = {"tr1": "train", "tr2": "train", "va1": "validation", "te1": "test"}
ALPHAS = (1, 2, 4)
DEPTHS = (20, 40)
QUARTET = (("0", "baseline"), ("1", "defocus_p_B"), ("1", "defocus_m_C"), ("2", "astig_D"), ("3", "alpha105_E"))


def _frames() -> pd.DataFrame:
    return pd.DataFrame([{"frame_id": f"{u}/a{a}/d{d:03d}", "split": s, "uuid": u, "alpha_mrad": a,
                          "sim_id": f"{u}-s{a}", "depth_index": i, "depth_A": d, "depth_band": "20-80"}
                         for u, s in SPLIT.items() for a in ALPHAS for i, d in enumerate(DEPTHS)])


def _manifest() -> pd.DataFrame:
    """Train specimens carry the archive quartet, held-out specimens one generated baseline stack per alpha."""
    rows = []
    for u, s in SPLIT.items():
        roles = QUARTET if s == "train" else QUARTET[:1]
        for a in ALPHAS:
            for slot, role in roles:
                candidate = f"cand-{u}-{a}-{role}"
                for i, d in enumerate(DEPTHS):
                    rows.append({"logical_id": f"{u}/a{a}/d{d:03d}", "split": s, "uuid": u, "slot": slot,
                                 "role": role, "source": "archive" if s == "train" else "generated",
                                 "sim_id": f"{u}-s{a}", "nominal_alpha_mrad": a, "depth_index": i, "depth_A": d,
                                 "candidate_id": candidate, "view_id": f"{candidate}/d{d:03d}",
                                 "probe_sum": 10.0 * a})
    return pd.DataFrame(rows)


def _generated(cfg: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{"uuid": u, "nominal_alpha_mrad": a, "field_sha256": f"f-{u}", "targets_sha256": f"t-{u}",
                          "field": 0, "stream": "slot-0", "master_seed": cfg["generation"]["master_seed"],
                          "draw_id": 0, "rho": 0.95, "sampler_version": SAMPLER_VERSION, "condition": "baseline",
                          "semiangle_effective_mrad": float(a), "aberrations_json": "{}", "cache_hit": False}
                         for u, s in SPLIT.items() if s != "train" for a in ALPHAS])


def _references() -> pd.DataFrame:
    n = sum(s == "train" for s in SPLIT.values()) * len(ALPHAS) * len(QUARTET)
    return pd.DataFrame({"sha256_verified": [True] * n, "sidecar_consistent": [True] * n})


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    # The synthetic manifest has only the columns these checks read; full manifest validation has its own tests.
    monkeypatch.setattr(pilot_data, "validate_manifest", lambda manifest: [])
    return load_config()


def test_generation_checks_pass_and_name_each_failure(cfg: dict[str, Any]) -> None:
    frames, manifest, generated, references = _frames(), _manifest(), _generated(cfg), _references()
    checks, metrics = generation_checks(generated, references, manifest, frames, cfg)
    assert all(checks.values()), checks
    assert (metrics["generated_stacks"], metrics["references"], metrics["nominal_frames"]) == (6, 30, 24)

    def failed(**tables: pd.DataFrame) -> list[str]:
        merged = {"generated": generated, "references": references, "manifest": manifest, "frames": frames} | tables
        result, _ = generation_checks(merged["generated"], merged["references"], merged["manifest"],
                                      merged["frames"], cfg)
        return [k for k, v in result.items() if not v]

    two_targets = generated.copy()
    two_targets.loc[0, "targets_sha256"] = "t-other"
    assert failed(generated=two_targets) == ["one field and one target per held-out specimen across alpha"]
    assert failed(generated=generated.assign(stream="slot-1")) == ["held-out field = field 0 of the specimen's own pool"]
    assert failed(generated=generated.iloc[1:]) == ["held-out stacks = held-out specimens x alpha"]
    assert failed(references=references.assign(sha256_verified=[False] + [True] * 29)) == [
        "archive training quartets checksum-verified"]
    assert failed(frames=frames.iloc[1:]) == ["slot-0 frames = frozen Stage 1 frames"]
    scaled = manifest.copy()
    scaled.loc[scaled["uuid"] == "va1", "probe_sum"] *= 1 + 1e-5
    assert failed(manifest=scaled) == ["probe sums = training baseline per alpha"]


def test_probe_views_select_one_nominal_view_per_frame_and_refuse_test() -> None:
    frames, manifest = _frames(), _manifest()
    views = probe_views(manifest, frames, ["train", "validation"])
    assert len(views) == 18 and views["frame_id"].is_unique and not views["split"].eq("test").any()
    assert (views["source"] == views["split"].map({"train": "archive", "validation": "generated"})).all()
    assert set(views["role"]) == {"baseline"} and set(views["slot"]) == {"0"}
    with pytest.raises(ValueError, match="not \\['test'\\]"):
        probe_views(manifest, frames, ["train", "test"])
    with pytest.raises(PairingError, match="nominal views"):
        probe_views(manifest[manifest["logical_id"] != "va1/a2/d020"], frames, ["validation"])
    wrong = manifest.copy()
    wrong.loc[(wrong["logical_id"] == "tr1/a1/d020") & (wrong["slot"] == "0"), "sim_id"] = "other"
    with pytest.raises(PairingError, match="differ from their frozen frame"):
        probe_views(wrong, frames, ["train"])


def test_merge_report_keeps_verified_rows_and_adds_new_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot_data, "REPORTS", tmp_path)
    verified = [CheckRow(f"S3-0{i}", "PASS", "e", "o") for i in (1, 2, 3)]
    (tmp_path / "stage_03.json").write_text(json.dumps({
        "stage": 3, "title": "t", "written_utc": "x", "summary": {}, "checks": [asdict(r) for r in verified],
        "state": "verified", "departures": ["old"], "a7_cache": {"frames": 956}}))
    merge_report([CheckRow("S3-04", "FAIL", "e", "o")], "generate_pilot", {"ok": False})
    merge_report([CheckRow("S3-04", "PASS", "e", "o")], "generate_pilot", {"ok": True})
    report = json.loads((tmp_path / "stage_03.json").read_text())
    assert [(c["id"], c["status"]) for c in report["checks"]] == [
        ("S3-01", "PASS"), ("S3-02", "PASS"), ("S3-03", "PASS"), ("S3-04", "PASS")]
    assert report["state"] == "ready for Iman / verification pending" and report["generate_pilot"] == {"ok": True}
    assert report["departures"][0] == "old" and len(report["departures"]) == 1 + len(pilot_data.DEPARTURES)
    assert report["a7_cache"] == {"frames": 956}
    assert pd.read_csv(tmp_path / "stage_03" / "checks.csv")["id"].tolist() == ["S3-01", "S3-02", "S3-03", "S3-04"]
