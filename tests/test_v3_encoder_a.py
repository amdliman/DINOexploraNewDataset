"""Bounded synthetic Round A checks. No experimental inputs or model weights are opened."""

import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot.probe import tensor_sha256
from dinoexplora_pilot.probe_targets import build_target
from dinoexplora_pilot.v3 import encoder_a as a
from dinoexplora_pilot.v3 import encoder_a_diagnostics as d
from dinoexplora_pilot.v3 import encoder_a_scores as s
from dinoexplora_pilot.v3 import metrics
from dinoexplora_pilot.v3 import readout as ro


def test_matrices_and_paired_orders() -> None:
    """Check disjoint stratification, nesting, keyed order, tails and exact prefixes."""
    systems = {f"f{i}": f"sys{i // 3}" for i in range(21)}
    groups = a.panels(systems)
    assert groups == a.panels(dict(reversed(systems.items())))
    assert len(set.union(*(set(groups[f"7_P{i}"]) for i in range(3)))) == 21
    for p in range(3):
        small, seven, large = (groups[f"{n}_P{p}"] for n in (3, 7, 14))
        assert len({systems[x] for x in small}) == 3
        assert set(small) < set(seven) < set(large)
        assert set(large) == set(seven + groups[f"7_P{(p + 1) % 3}"])
    m = a.matrix()
    assert m.groupby(["budget", "update"]).size().to_dict() == {
        (3, 500): 60,
        (7, 180): 60,
        (7, 500): 90,
        (14, 500): 60,
        (21, 500): 30,
    }
    ids = [f"frame{i}" for i in range(525)]
    batches = list(a.orders(ids))
    assert batches == list(a.orders(ids[::-1])) and len(batches) == 500
    assert list(map(len, batches[:9])) == [64] * 8 + [13]
    assert set(Counter(x for b in batches[:180] for x in b).values()) == {20}


def test_omitted_labels_cannot_change_h1_update() -> None:
    """Change the held-out label and Gaussian map, then compare the actual H1 update digest."""
    mask = np.ones((256, 256), bool)
    xy = np.array([[47.0, 79.0]])
    y = build_target(xy, mask)
    labels = {
        f: SimpleNamespace(peaks=pd.DataFrame({"row": [47.0], "col": [79.0], "I_G": [3.0]})) for f in ("in", "out")
    }
    targets = {f: (y.copy(), mask.copy()) for f in labels}

    def state() -> tuple:
        const = a.subset_constants(["in"], labels, targets)
        batch = a.training_batch(["in"], {"labels": labels, "targets": targets}, const["s_train"], torch.device("cpu"))
        head = ro.MultiFit(
            ro.start("H1", 17),
            "H1",
            {"lr": 0.001, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0},
            torch.device("cpu"),
        )
        head.step((torch.ones(1, 384, 16, 16),), batch, const["pos_weight"])
        return const, tensor_sha256(head.head)

    original = state()
    labels["out"].peaks.I_G *= 900
    targets["out"][0].fill(1)
    assert state() == original


def test_tokens_ridge_and_controls() -> None:
    """Check token boundaries, tied AP, training-only standardization and the unpenalized intercept."""
    y = d.token_targets(np.array([[15.49, 1.0], [15.5, 1.0], [16.0, 1.0]]), np.array([1.0, 2.0, 3.0]))
    assert y[0, 1] == 1 and y[16, 1] == 2 and y[16, 3:].sum() == 1
    assert y[16, 2] == pytest.approx(np.log1p(5))
    assert d.average_precision(np.array([1, 0]), np.ones(2), np.ones(2)) == 0.5
    assert np.isnan(d.average_precision(np.zeros(2), np.ones(2), np.ones(2)))
    X = np.array([[0, 1], [1, 1], [2, 1]], float)
    W, b = d.ridge(X, np.ones((3, 2)) * 5, np.ones(3))
    np.testing.assert_allclose(X @ W + b, 5)
    X = np.arange(4)[:, None] * np.ones((1, 256))
    features = np.stack([X, X % 2], axis=-1).astype(np.float32)
    Y = np.stack([y] * 4)
    rows = d.structure(features, Y, np.ones(4), {"clean": features}, Y, np.ones(4), np.array([1, 0, 3, 2]))
    assert set(rows.probe) == {"ridge", "wrong_frame", "coordinate_prior"}
    res = d.acquisition(
        [np.array([[0], [1], [0], [1]])], [np.array([[0], [1]])], np.array([0, 1, 0, 1]), np.array([0, 1])
    )
    assert res["balanced_accuracy"] == 1
    a.check_tokens(features, features.copy())
    with pytest.raises(ValueError):
        a.check_tokens(features, features[::-1])


def test_signed_shift_support_donor_retention() -> None:
    """Positive and negative shifts preserve a known disk and never wrap; filter before truncating."""
    x = torch.zeros(1, 3, 256, 256)
    x[:, :, 50, 70] = 1
    baseline = [np.vstack([np.tile([128.0, 128.0], (100, 1)), [50.0, 70.0]]), np.array([[90.0, 70.0]])]
    refs = [np.array([[50.0, 70.0]]), np.array([[90.0, 70.0]])]
    frames = pd.DataFrame(
        {"family_index": [0, 1], "nominal_alpha_mrad": [4, 4], "semiangle_effective_mrad": [4.0, 4.0]}
    )
    for k, axis in d.SHIFTS:
        moved = d.shifted(x, k, axis)
        delta = np.eye(2, dtype=int)[axis] * k
        assert moved[0, 0, 50 + delta[0], 70 + delta[1]] == 1
        if k:
            at = 0 if k > 0 else -1
            assert torch.equal(moved.select(2 + axis, at)[0, :, 0], d.shift_fill())
        counts = d.spatial_counts(frames, refs, np.array([1, 0]), baseline, [rc + delta for rc in baseline], k, axis)
        assert counts.retained.tolist() == [1, 1] and counts.donor.sum() == 0 and counts.candidates.tolist() == [1, 1]


def test_screen_boundaries_and_invalidity() -> None:
    """Strict/inclusive decision edges, matched-rate veto, invalid data and conditional B eligibility."""
    r = {
        "estimate": 0.010,
        "low_95": 0.001,
        "high_95": 0.012,
        "seeds": [0.009, 0.011],
        "panels": [0.02, 0.011, -0.001],
        "families": [0.01] * 7,
        "defined_draws": 2000,
    }
    rows = {k: r.copy() for k in (s.IR, s.AP, s.WEAK, "B50_recall_weak")}
    assert s.screen(rows, True) == "WIN" and s.screen(rows, False) == "INCONCLUSIVE"
    for k, bound in ((s.AP, -0.010), (s.WEAK, -0.03), (s.IR, 0)):
        assert s.screen(rows | {k: r | {"low_95": bound}}, True) == "INCONCLUSIVE"
    assert s.screen(rows | {"B50_recall_weak": r | {"high_95": -0.001}}, True) == "INCONCLUSIVE"
    assert s.screen(rows | {s.IR: r | {"high_95": 0.009, "estimate": 0.005}}, True) == "USEFUL_TARGET_EXCLUDED"
    assert s.screen(rows | {s.IR: r | {"seeds": [0.0, 0.02]}}, True) == "INCONCLUSIVE"
    with pytest.raises(ValueError):
        s.screen(rows | {s.AP: r | {"defined_draws": 1999}}, True)
    spatial = {a: {"M0": r, "gap": r} for a in ("original", "physical")}
    assert s.exit_rule("INCONCLUSIVE", "INCONCLUSIVE", spatial) == "B_ELIGIBLE_REQUIRES_PI"
    assert s.exit_rule("INCONCLUSIVE", "WIN", spatial) == "STOP_WIN"
    spatial["physical"]["M0"] = r | {"low_95": 0.0}
    assert s.exit_rule("INCONCLUSIVE", "INCONCLUSIVE", spatial) == "STOP"


def test_ranked_replay_and_independent_reconstruction(tmp_path: Path) -> None:
    """Two-point tolerance, tied caps and nonuniform whole-family resampling from synthetic coordinates."""
    spec = importlib.util.spec_from_file_location(
        "round_a_checker", Path(__file__).resolve().parents[1] / "verification/v3_check_encoder_a.py"
    )
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    f = np.arange(21)
    frames = pd.DataFrame({"family_index": f // 3, "nominal_alpha_mrad": np.tile([1, 2, 4], 7)})
    rf = np.repeat(f, 4)
    refs = pd.DataFrame(
        {
            "frame_index": rf,
            "row": np.tile([30.0, 50.0, 70.0, 90.0], len(f)),
            "col": 30.0,
            "I_ref": np.tile([4, 3, 2, 1], len(f)),
        }
    )
    strata = metrics.strength_strata(refs.I_ref.to_numpy(), rf, 10, (0, 0.1, 1), 0.10, 0.75)
    refs["weakest_group"], refs["strongest_group"] = strata.weakest, strata.strongest
    cands = []
    for i in f:
        cands += [(i, 32.0, 30.0, 0.9), (i, 90.0, 30.0 + (i % 2) * 3, 0.7)]
        cands += [(i, 100.0 + j, 120.0, float(1 - j // 10 / 11) * 0.6) for j in range(110)]
    cand = pd.DataFrame(cands, columns=["frame_index", "row", "col", "score"]).astype({"score": "float32"})
    for name, t in (("frames", frames), ("refs", refs), ("cand", cand)):
        t.to_parquet(tmp_path / (name + ".parquet"))
    m = np.vstack([np.ones(7), [2, 0, 3, 0, 0, 1, 1], np.eye(7)])
    task = {
        "folder": tmp_path / "detail",
        "frames": tmp_path / "frames.parquet",
        "refs": tmp_path / "refs.parquet",
        "candidates": tmp_path / "cand.parquet",
        "multiplicity": m,
        "detailed": True,
    }
    s.score_partition(task)
    s.score_partition(task | {"folder": tmp_path / "point", "detailed": False})
    with np.load(tmp_path / "detail/events.npz") as z:
        mine = verifier.independent_scores(dict(z), refs, frames.family_index.to_numpy(), m)
    with np.load(tmp_path / "detail/scores.npz") as z, np.load(tmp_path / "point/scores.npz") as point:
        for key, values in mine.items():
            np.testing.assert_allclose(z[key], values, rtol=0, atol=1e-10)
        assert point[s.IR][0] == pytest.approx(z[s.IR][0])
        assert 0 < z["B50_fp_per_frame"][0] <= 50 and not z["B50_exhausted"].any()
    series = np.tile(np.arange(2008), (3, 2, 1)).astype(float)
    series[1, 0] += 3
    out = s.effect(series)
    assert out["estimate"] == 0.5 and out["panels"] == [0, 1.5, 0]
    assert out["low_95"] == pytest.approx(np.percentile(np.arange(1, 2001) + 0.5, 2.5))


def test_complete_analysis_matrix_with_equal_encoders(tmp_path: Path) -> None:
    """All 300 cells reuse one tiny equal-input fixture. Every contrast and spatial gap must vanish."""
    m = np.vstack([np.ones((2001, 7)), np.eye(7)])
    cell = tmp_path / "synthetic_cell"
    cell.mkdir()
    values = {k: np.full(2008, 0.125) for k in (s.IR, s.AP, s.WEAK, s.WREC)}
    for cap in s.CAPS:
        for name, value in (
            ("threshold", 0.5),
            ("fp_per_frame", cap),
            ("recall_weak", 0.1),
            ("recall_strong", 0.3),
            ("wrecall", 0.2),
            ("precision", 0.4),
            ("exhausted", 0.0),
        ):
            values[f"B{cap}_{name}"] = np.full(2008, value)
    np.savez(cell / "scores.npz", **values)
    np.savez(cell / "hits.npz", found=np.ones(7), error=np.ones(7), family=np.arange(7))
    matrix = a.matrix().assign(folder="synthetic_cell")
    zero = {"estimate": 0.0, "low_95": 0.0, "high_95": 0.0, "seeds": [0.0, 0.0], "families_positive": 0}
    contrasts = dict.fromkeys(("primary", "ap", "weakest", "intensity_recall", "poisson", "physical_poisson"), zero)
    rules = {"planning_delta": 0.010, "intensity_recall_planning": 0.03, "ap_guard": -0.010, "weakest_guard": -0.03}
    history = {
        "detectors": {"H1/e020": dict(contrasts=contrasts, **a.stage03b.stage1_reading(contrasts, rules))},
        "rules": rules,
    }
    spatial = {arm: {k: dict(zero, defined_draws=2000) for k in ("gap", "M0")} for arm in ("physical", "original")}
    decision, tables = s.comparisons(tmp_path, matrix, m, history, spatial)
    assert decision["branch"] == "STOP" and decision["readings"] == dict.fromkeys(
        ("physical", "poisson_only"), "USEFUL_TARGET_EXCLUDED"
    )
    assert decision["historical"]["reading"] == "NO_MEANINGFUL_GAIN"
    assert decision["comparisons"]["seven_original-full_original"]["comparable"]
    assert np.allclose(tables["common_tp"].estimate, 0)
    assert np.all(tables["paired_drops"].estimate == 0)
    assert len(tables["absolute_scores"]) == 300


def test_prefilter_and_receipt_resume(tmp_path: Path) -> None:
    """Filter both role and ID at scan time. Invalidate altered outputs and reject plan drift."""
    manifest = tmp_path / "mixed.parquet"
    pd.DataFrame(
        {
            "split": ["train", "train", "validation", "test"],
            "family_id": ["yes", "other", "yes", "yes"],
            "value": [1, 2, 3, 4],
        }
    ).to_parquet(manifest)
    assert a.read_role(manifest, "train", ["yes"]).value.tolist() == [1]
    roots = a.V3Roots(tmp_path, tmp_path / "runs", tmp_path / "data", ())
    path = tmp_path / "test.txt"
    path.write_text("ok")
    a.stage02.seal_step(tmp_path, "fit", "plan-A", [path], roots)
    assert a.stage02.step_done(tmp_path, "fit", "plan-A")
    with pytest.raises(ValueError):
        a.stage02.step_done(tmp_path, "fit", "plan-B")
    path.write_text("interrupted")
    assert a.stage02.step_done(tmp_path, "fit", "plan-A") is None


def test_frozen_feature_extraction_fixture(tmp_path: Path) -> None:
    """Round-trip a registered-shape normalized feature grid from a deterministic synthetic backbone."""

    class FixtureEncoder(torch.nn.Module):
        patch_size = 16
        embed_dim = 384
        blocks = (0, 1, 2)

        def get_intermediate_layers(
            self, images: torch.Tensor, n: list[int], reshape: bool, norm: bool
        ) -> list[torch.Tensor]:
            assert n == [2] and reshape and norm and not self.training
            patch = torch.nn.functional.avg_pool2d(images[:, :1], 16)
            return [patch.expand(-1, 384, -1, -1)]

    x = torch.arange(3 * 3 * 32 * 32, dtype=torch.float32).reshape(3, 3, 32, 32)
    enc = FixtureEncoder().eval()
    fresh, _ = a.features.extract_layers(enc, x, [2], 2, torch.device("cpu"), "fp32")
    path = tmp_path / "block02.npy"
    np.save(path, fresh[2].numpy())
    alternate, _ = a.features.extract_layers(enc, x, [2], 1, torch.device("cpu"), "fp32")
    a.check_tokens(alternate[2].numpy(), np.load(path, mmap_mode="r"))
    with pytest.raises(ValueError):
        a.check_tokens(alternate[2].numpy()[::-1], np.load(path, mmap_mode="r"))


def test_spatial_ratio_and_notebook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the shared report and execute every notebook cell on tiny synthetic development evidence."""
    import json

    import nbformat
    from IPython.core.interactiveshell import InteractiveShell

    m = np.tile(np.ones(7), (2008, 1))
    m[2001:] = np.eye(7)
    counts = []
    for model in s.MODELS:
        for angle in (1, 2, 4):
            for k, axis in d.SHIFTS:
                for f in range(7):
                    n = 2 + f
                    counts.append(
                        {
                            "model": model,
                            "angle": angle,
                            "k": k,
                            "axis": axis,
                            "family": f,
                            "refs": n,
                            "found": n - (abs(k) == 6),
                            "donor": 1,
                            "baseline": n - 1,
                            "retained": n - 2,
                            "donor_retained": 0,
                            "candidates": 75,
                            "donor_candidates": 100,
                        }
                    )
    spatial, _ = s.spatial_summary(pd.DataFrame(counts), m)
    assert spatial["original"]["gap"]["estimate"] == pytest.approx(7 / sum(range(2, 9)))
    record = s.summary(np.zeros(2008)) | {"seeds": [0, 0], "panels": [0, 0, 0]}
    comp = {
        k: {"metrics": {s.IR: record}, "guards_pass": True, "comparable": True}
        for k in (
            "physical-original",
            "poisson_only-original",
            "physical-poisson_only",
            "seven_original-full_original",
            "seven_physical-full_original",
        )
    }
    decision = {
        "comparisons": comp,
        "physical_specific": False,
        "spatial": spatial,
        "branch": "STOP",
        "readings": {"physical": "INCONCLUSIVE", "poisson_only": "INCONCLUSIVE"},
        "historical": {"reading": "NO_MEANINGFUL_GAIN"},
    }
    structure = pd.DataFrame(
        [
            {
                "model": mod,
                "view": "nominal_counted",
                "probe": name,
                "presence_ap": 0.5,
                "count_mae": 1.0,
                "occupied_strength_spearman": 0.2,
                "single_occupancy_ap": 0.2,
                "multiple_occupancy_ap": 0.1,
            }
            for mod in s.MODELS
            for name in ("ridge", "coordinate_prior", "wrong_frame")
        ]
    )
    nuisance = pd.DataFrame(
        [
            {
                "encoder": mod,
                "pair": "poisson",
                "angle": angle,
                "stratum": "all",
                "statistic": "xfam",
                "estimate": 0.5,
                "field_comparison": "same_field",
            }
            for mod in s.MODELS
            for angle in ("all", "4")
        ]
    )
    tables = {
        "absolute_scores": a.matrix().assign(**{s.IR: 0.125}),
        "structure": structure,
        "nuisance": nuisance,
        "paired_drops": pd.DataFrame([dict(contrast="physical-original", condition="nominal_counted", **record)]),
    }
    a.report(tmp_path, decision, tables, a.V3Roots(tmp_path, tmp_path / "runs", tmp_path / "data", ()))
    (tmp_path / "decision_inputs.json").write_text(json.dumps(decision))
    tables["acquisition"] = pd.DataFrame([{"target": "angle", "model": "original", "balanced_accuracy": 0.5}])
    tables["robustness"] = pd.DataFrame(
        [
            {
                "contrast": "physical-original",
                "condition": "clean",
                "left_absolute": 0.1,
                "right_absolute": 0.1,
                "left_drop": 0.0,
                "right_drop": 0.0,
                "estimate": 0.0,
            }
        ]
    )
    for key, value in tables.items():
        value.to_csv(tmp_path / (key + ".csv"), index=False)
    monkeypatch.setenv("ROUND_A_JOB", str(tmp_path))
    notebook = nbformat.read(Path(__file__).resolve().parents[1] / "notebooks/v3/Round_A.ipynb", as_version=4)
    nbformat.validate(notebook)
    shell = InteractiveShell()
    for cell in notebook.cells:
        if cell.cell_type == "code":
            shell.run_cell(cell.source).raise_error()
    assert (tmp_path / "representation.png").stat().st_size > 0 and (tmp_path / "learning_curve.png").stat().st_size > 0


def test_isolated_checker_on_synthetic_job(tmp_path: Path) -> None:
    """Exercise the launcher's standalone checker on one synthetic cell reused across the registered job layout."""
    import itertools
    import json
    import subprocess
    import sys

    out = tmp_path / "reports/v3/encoder_a/job_1"
    (out / "receipts").mkdir(parents=True)
    (out / "independent_check").mkdir()
    roots = a.V3Roots(tmp_path, tmp_path / "runs", tmp_path / "data", ())
    truth = tmp_path / "truth"
    frame = np.arange(21)
    meta = pd.DataFrame({"family_index": frame // 3, "nominal_alpha_mrad": np.tile([1, 2, 4], 7)})
    refs = pd.DataFrame(
        {
            "frame_index": np.repeat(frame, 4),
            "row": np.tile([20.0, 40.0, 60.0, 80.0], 21),
            "col": 20.0,
            "I_ref": np.tile([4.0, 3.0, 2.0, 1.0], 21),
            "weakest_group": np.tile([False, False, False, True], 21),
            "strongest_group": False,
        }
    )
    # Only four candidate events per frame. A perfect ranked list exhausts the FP caps.
    cand = refs[["frame_index", "row", "col"]].assign(score=0.75, rank=np.tile(np.arange(4), 21))
    cand.to_parquet(tmp_path / "cand.parquet")
    for c in s.WEIGHTS:
        for folder in (truth / f"evidence/original/{c}", truth / "evidence/references"):
            folder.mkdir(parents=True, exist_ok=True)
        meta.to_parquet(truth / f"evidence/original/{c}/frames.parquet")
        refs.to_parquet(truth / f"evidence/references/{c}.parquet")
    draws = np.vstack([np.ones(7), np.random.default_rng(12).multinomial(7, np.ones(7) / 7, size=2000)])
    m = np.vstack([draws, np.eye(7)])
    families = [f"dev-{n}" for n in range(7)]
    np.savez(tmp_path / "draws.npz", families=families, weights=draws)
    np.savez(out / "family_draws.npz", families=families, multiplicity=m)
    c = next(iter(s.WEIGHTS))
    task = {
        "frames": truth / f"evidence/original/{c}/frames.parquet",
        "refs": truth / f"evidence/references/{c}.parquet",
        "candidates": tmp_path / "cand.parquet",
        "multiplicity": m,
    }
    for detailed in (True, False):
        s.score_partition(task | {"folder": tmp_path / str(detailed), "detailed": detailed})
    matrix = a.matrix()
    matrix.to_csv(out / "run_matrix.csv", index=False)
    systems = {f"f{i}": str(i // 3) for i in range(21)}
    training = pd.DataFrame(
        [(f"{family}/{i:03d}", family) for family in sorted(systems) for i in range(75)],
        columns=["frame_id", "family_id"],
    )
    training.to_csv(out / "training_ids.csv", index=False)
    protocol = {
        "subsets": a.panels(systems),
        "stage1_snapshot": str(truth),
        "draws_file": str(tmp_path / "draws.npz"),
        "draws_sha256": a.sha256_file(tmp_path / "draws.npz"),
        "matrix_sha256": a.fingerprint(matrix.to_dict("records")),
        "ordered_frames": {"train": a.fingerprint(training.values.tolist())},
    }
    plan = {"protocol": protocol, "implementation": {"files": {}}}
    a.write_json(out / "plan.json", plan, roots)
    for r in matrix.itertuples():
        folder = out / r.folder
        folder.mkdir(parents=True)
        source = tmp_path / str(r.budget in (7, 21) and r.update == 500)
        for path in source.iterdir():
            (folder / path.name).symlink_to(path)
        a.stage02.seal_step(
            out,
            f"score_{r.model}_{r.budget}_{r.panel}_{r.update}_{r.condition}",
            a.fingerprint(plan),
            [folder / "scores.npz"],
            roots,
        )
    for label, active in protocol["subsets"].items():
        ids = training.loc[training.family_id.isin(active), "frame_id"].tolist()
        batches = list(a.orders(ids))
        hist = pd.DataFrame(
            {"loss": 0.0, "batch_size": list(map(len, batches)), "order_sha256": list(map(a.fingerprint, batches))}
        )
        record = {
            "frames": len(ids),
            "states": {
                "500": {"exposure_counts": dict(Counter(itertools.chain.from_iterable(batches)))},
                "180": {"effective_epochs": 20},
            },
        }
        for model in s.MODELS:
            dest = out / "encoders" / model / label
            dest.mkdir(parents=True)
            hist.to_csv(dest / "history.csv", index=False)
            a.write_json(dest / "fit.json", record, roots)
            (dest / "u180_head.pt").touch()
    for model in s.MODELS:
        folder = out / "encoders" / model
        names = [
            "train",
            *s.CONDITIONS,
            *(f"shift_{k}_{ax}" for k, ax in d.SHIFTS if k),
            *(
                pre + sign + post
                for pre, post in (("train_", ""), ("", "_clean"))
                for sign in ("defocus_p_B", "defocus_m_C")
            ),
        ]
        a.write_json(folder / "cache.json", {"frozen": True, "block": 2, "records": dict.fromkeys(names)}, roots)
        structure = pd.DataFrame(
            itertools.product(range(3), ["clean", "nominal_counted"], ["ridge", "wrong_frame", "coordinate_prior"]),
            columns=["panel", "view", "probe"],
        )
        structure.assign(occupied=1, background=3, tokens=4, presence_ap=0.5, count_mae=0.2).to_csv(
            folder / "structure.csv", index=False
        )
        a.write_json(
            folder / "acquisition.json",
            [{"train_counts": [2, 2], "dev_counts": [1, 1], "balanced_accuracy": 0.5}] * 6,
            roots,
        )
        f = np.arange(525)
        pd.concat(
            [
                pd.DataFrame(
                    {
                        "frame": f,
                        "family": f // 75,
                        "angle": np.take([1, 2, 4], (f % 75) // 25),
                        "k": k,
                        "axis": ax,
                        "refs": 4,
                        "found": 2,
                        "donor": 2,
                    }
                )
                for k, ax in d.SHIFTS
            ]
        ).to_parquet(folder / "spatial.parquet")
    record = {
        "estimate": 0.0,
        "low_95": 0.0,
        "high_95": 0.0,
        "families": [0.0] * 7,
        "panels": [0.0] * 3,
        "seeds": [0.0] * 2,
    }
    contrast = {"metrics": dict.fromkeys((s.IR, s.AP, s.WEAK, "B50_recall_weak"), record)}
    decision = {
        "readings": dict.fromkeys(("physical", "poisson_only"), "USEFUL_TARGET_EXCLUDED"),
        "branch": "STOP",
        "spatial": {key: {"M0": record, "gap": record} for key in ("original", "physical")},
        "comparisons": dict.fromkeys(("physical-original", "poisson_only-original"), contrast),
    }
    a.write_json(out / "decision_inputs.json", decision, roots)
    for fig in ("learning_curve.png", "representation.png"):
        (out / fig).write_bytes(b"fixture")
    a.write_json(
        out / "Round_A.executed.ipynb", {"cells": [{"cell_type": "code", "execution_count": 1, "outputs": []}]}, roots
    )
    checker = Path(__file__).resolve().parents[1] / "verification/v3_check_encoder_a.py"
    subprocess.run([sys.executable, "-I", str(checker), str(out), "--workers", "1"], check=True)
    assert json.loads((out / "independent_check/summary.json").read_text())["branch"] == "STOP"
