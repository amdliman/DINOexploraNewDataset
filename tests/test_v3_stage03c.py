"""V3 Stage 3C-1 + 3C-M: fixtures, the registered matrix and pins, the CLI, the independent checker's
reimplementations, a CPU smoke run of the fit loop (hybrid, IMG, probe; replay; reload) and the summary tables, D
reading and figures on synthetic evidence (CPU only)."""

import ast
import importlib.util
import io
import json
import shutil
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot.v3 import __main__ as cli
from dinoexplora_pilot.v3 import hybrid as hy
from dinoexplora_pilot.v3 import report
from dinoexplora_pilot.v3 import stage03a as s3a
from dinoexplora_pilot.v3 import stage03c as s3c
from dinoexplora_pilot.v3.common import V3Roots, load_v3_config, sha256_file
from dinoexplora_pilot.v3.fixtures03a import _batch, _keyed, _tokens
from dinoexplora_pilot.v3.fixtures03c import run_stage03c_fixtures
from dinoexplora_pilot.v3.stage02 import COMPOSITE, snapshot_sums

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage03c.py"
N_DRAWS = 2000


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The Stage 3C checker loaded by path (it loads the 3B, 3A, 2A and 1A checkers beside it)."""
    spec = importlib.util.spec_from_file_location("v3_check_stage03c", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(rng: np.random.Generator, centre: float, spread: float) -> dict:
    """A random paired-contrast summary (estimate, bounds, two seeds)."""
    est = centre + spread * rng.standard_normal()
    half = abs(spread * rng.standard_normal()) + 1e-4
    return {"estimate": est, "low_95": est - half, "high_95": est + half,
            "seeds": [est + spread * rng.standard_normal(), est + spread * rng.standard_normal()]}


def test_stage03c_fixtures_pass() -> None:
    """Every Stage 3C fixture passes (architecture, alignment, features, telemetry, reading, donors, similarity,
    matrix)."""
    table = run_stage03c_fixtures()
    assert (table.status == "PASS").all(), table[table.status != "PASS"]
    assert set(table.group) == {"architecture", "alignment", "features", "telemetry", "reading", "donors",
                                "similarity", "matrix"}


def test_config_registers_the_v35_matrix() -> None:
    """Four arms, head seeds (17, 29) / (19, 31), budgets 20 / 50 with e050 primary, the amendment and the sealed
    freeze r2."""
    cfg = load_v3_config()
    st = cfg["stage03c"]
    assert tuple(st["arms"]) == s3c.ARMS and [s3c.head_seeds(cfg, s) for s in s3c.SEEDS] == [(17, 29), (19, 31)]
    assert [int(b) for b in st["budgets"]] == [20, 50] and int(st["primary_budget"]) == 50
    assert sha256_file(st["amendment"]["path"]) == st["amendment"]["sha256"]
    freeze = Path(st["freeze"]["folder"])
    assert sha256_file(freeze / "SHA256SUMS") == st["freeze"]["sha256sums_sha256"]
    assert st["decision"]["planning_delta"] == 0.010 and st["decision"]["primary"] == "irap_px2__frame_balanced__linear"
    assert tuple(st["mechanism"]["probes"]) == s3c.PROBES and tuple(st["reliance"]["variants"]) == s3c.VARIANTS


def test_plan_and_pins() -> None:
    """Every pin verifies; the plan carries the matrix, the counts and the code digests; 13 fits in fit order."""
    cfg = load_v3_config()
    pins = s3c.verify_pins(cfg)
    assert pins["matrix"]["revision"] == "r2" and pins["img_fit"]["updates"] == 1250
    plan = s3c.make_plan(cfg, "job_1")
    assert plan["matrix"]["fits"] == list(s3c.FITS) and "workers" not in plan["settings"]
    assert plan["counts"]["full_partitions"] == 108 and plan["counts"]["light_tasks"] == 78
    assert {"v3/stage03c.py", "v3/hybrid.py", "v3/fixtures03c.py"} <= set(plan["code"])
    names = [s.name for s in s3c.fit_specs(cfg)]
    assert names == [*s3c.FITS, s3c.B2, *s3c.PROBES]
    assert s3c.readout_settings(cfg)["blocks"] == [2, 11]


def test_cli_has_hybrid_action() -> None:
    """``python -m dinoexplora_pilot.v3 hybrid`` is registered and needs a run ID."""
    assert "hybrid" in cli.ACTIONS
    with pytest.raises(SystemExit):
        cli.main(["hybrid"])


@pytest.mark.parametrize("seed", range(6))
def test_checker_d_reading_equals_production(checker: ModuleType, seed: int) -> None:
    """The checker's reimplemented D rule (reading and labels) equals production on random contrast sets."""
    rng = np.random.default_rng(seed)
    rules = load_v3_config()["stage03c"]["decision"]
    for _ in range(400):
        c = {"delta_IMG": _row(rng, 0.012, 0.01), "delta_rp": _row(rng, 0.0, 0.01), "delta_wf": _row(rng, 0.0, 0.01),
             "ap": _row(rng, 0.0, 0.01), "weakest": _row(rng, 0.0, 0.03)}
        mine = hy.d_reading(c, rules)
        assert (mine["reading"], mine["labels"]) == checker.d_reading(c, rules), c


def test_checker_constants_and_support_equal_production(checker: ModuleType) -> None:
    """Matrix names, task counts, pairing and the shift support agree between the checker and production."""
    assert checker.FITS == s3c.FITS and checker.PROBES == s3c.PROBES and checker.B2 == s3c.B2
    assert checker.CONTRASTS == {k: (a, b) for k, a, b in s3c.CONTRASTS}
    assert checker.M_COMPARISONS == s3c.M_COMPARISONS and checker.VARIANTS == s3c.VARIANTS
    assert (checker.N_FULL, checker.N_LIGHT) == (s3c.COUNTS["full_partitions"], s3c.COUNTS["light_tasks"])
    assert checker.N_CHECKS == len(s3c.CHECK_IDS)
    rng = np.random.default_rng(1)
    left, right = [rng.standard_normal(50) for _ in range(2)], [rng.standard_normal(50) for _ in range(2)]
    from dinoexplora_pilot.v3 import stage03b as s3b

    d1, s1 = s3b.seed_pair(left, right)
    d2, s2 = checker.seed_pair(left, right)
    assert np.array_equal(d1, d2) and s1 == s2
    for alpha in (1.0, 2.0, 4.0, 2.1):
        assert np.array_equal(checker.shift_support(alpha, (8, 8), 16), s3c.shift_support(alpha, (8, 8), 16))


def test_checker_imports_no_production_code() -> None:
    """The independent checker never imports the production package."""
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported


def test_sbatch_copies_every_checker_module() -> None:
    """The launcher copies the 3C checker and each sibling it loads; account, wall time and the 3C replay."""
    text = (CHECKER.parents[1] / "slurm" / "v3_stage03c_hybrid.sbatch").read_text()
    for name in ("v3_check_stage03c.py", "v3_check_stage03b.py", "v3_check_stage03a.py", "v3_check_stage02.py",
                 "v3_check_stage01.py"):
        assert name in text
    assert "--account=m5483_g" in text and "--time=04:00:00" in text and "V3_STAGE=3C" in text
    assert "V3_REPORT_DIR_3C=" in text and "dinoexplora_pilot.v3 hybrid" in text


# ---------------------------------------------------------------------------------------------------------------------
# CPU smoke run of the fit loop
# ---------------------------------------------------------------------------------------------------------------------


def _fake_job(tmp_path: Path, n: int) -> SimpleNamespace:
    """A four-frame training job on the CPU with the registered audit groups and loss coefficients, 2 updates per
    epoch, budgets of 1 and 2 epochs and telemetry at updates 0, 2 and 4."""
    cfg = load_v3_config()
    ids = [f"f{i}" for i in range(n)]
    td = SimpleNamespace(ids=ids, images=torch.randn(n, 3, 256, 256, generator=_keyed(1)), batch=_batch(n, 2),
                         pos_weight=10.0)
    run = SimpleNamespace(device=torch.device("cpu"), s6=SimpleNamespace(
        batch=2, optimizer={"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01}))
    st = {**cfg["stage03a"], "gradient_audit": {**cfg["stage03a"]["gradient_audit"], "milestones": [0, 2]}}
    cs = {**cfg["stage03c"], "budgets": [1, 2],
          "telemetry": {**cfg["stage03c"]["telemetry"], "milestones": [0, 2, 4]}}
    roots = V3Roots(reports=tmp_path, runs=tmp_path / "runs", data=tmp_path / "data", read_only=())
    return SimpleNamespace(run=run, train=td, st=st, cfg={**cfg, "stage03c": cs}, roots=roots, out=tmp_path / "job_1",
                           cache={"audit_ids": [ids[:2], ids[2:]]})


def test_fit_loop_cpu_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hybrid (first-step checks, P telemetry, audit), IMG and an H0-kind probe fit on four synthetic frames; the
    replay without telemetry reproduces the hybrid's states; the saved state reloads to its digest; the zeroed
    injection differs from the trained hybrid."""
    monkeypatch.setattr(s3a, "encoder_state", lambda job: {"ok": True})
    torch.set_num_threads(4)
    n = 4
    job = _fake_job(tmp_path, n)
    feats = {"orig": _tokens(n, 3), "pe": _tokens(n, 4)}
    spec = s3c.FitSpec("HYB-orig_h0", "HYB", "orig", 17, 29, True, True)
    _, rec = s3c.fit_head(job, spec, feats)
    assert rec["first_step_ok"] and rec["updates"] == 4 and rec["state_changes_every_update"] and rec["finite"]
    assert rec["first_step"]["initial_img_digest_equal"] and rec["first_step"]["initial_projection_zero"]
    folder = job.out / "heads" / spec.name
    rms = pd.read_csv(folder / "branch_rms.csv")
    assert sorted(set(rms["update"])) == [0, 2, 4] and len(rms) == 3 * n
    assert (rms[rms["update"] == 0].rms_injection == 0).all() and (rms[rms["update"] > 0].rms_injection > 0).all()
    hist = pd.read_csv(folder / "history.csv")
    assert {"grad_norm_projection", "projection_weight_l2", "projection_bias_l2"} <= set(hist.columns)
    groups = pd.read_csv(folder / "audit_groups.csv")
    assert sorted(set(groups["update"])) == [0, 2] and set(groups["head"]) == {spec.name}
    assert s3c.replay(job, spec, feats, 3)["equal"]
    monkeypatch.setattr(s3c, "NEW_FITS", (spec.name,))
    tel = s3c.telemetry_table(job)
    assert list(tel["update"]) == [0, 2, 4] and tel.projection_weight_l2.iloc[0] == 0.0
    assert (tel.ratio_undefined == 0).all() and tel.ratio_median.iloc[0] == 0.0 and tel.ratio_median.iloc[-1] > 0
    # Four synthetic audit frames instead of 64: only the cadence count is flagged.
    assert s3c.telemetry_check(job)["observed"].startswith("HYB-orig_h0 cadence; undefined ratios 0")
    job.cache["fits"] = {spec.name: rec}
    head = s3c.load_head(job, spec, 2)
    x, z = job.train.images[:2], feats["orig"][:2]
    with torch.no_grad():
        own, zero = head(x, z), s3c._ZeroInjection(head)(x, z)
    assert torch.isfinite(own.center).all() and not torch.equal(own.center, zero.center)
    for probe in (s3c.FitSpec("IMG_h1", "IMG", None, 19, 31, True, False),
                  s3c.FitSpec("M-pe", "H0", "pe", 17, 29, False, False)):
        _, r = s3c.fit_head(job, probe, feats)
        assert r["updates"] == 4 and r["finite"] and r["state_changes_every_update"] and r["first_step_ok"] is None


def test_parity_helpers_accept_stage03a_records(tmp_path: Path) -> None:
    """IMG_h0 and M-b2 parity rows pass on the sealed Stage 3A records (audit head label and timing excluded) and
    flag a 1e-12 change of one history value."""
    cfg = load_v3_config()
    snap = Path(cfg["stage03c"]["stage03a"]["snapshot"])
    pins = {"snapshot": snap, "sums": snapshot_sums(snap),
            "img_fit": json.loads((snap / "heads" / "IMG" / "fit.json").read_text()),
            "h0_fit": json.loads((snap / "heads" / "H0" / "fit.json").read_text())}
    out = tmp_path / "job_1"
    for name in ("IMG_h0", s3c.B2):
        (out / "heads" / name).mkdir(parents=True)
    shutil.copyfile(snap / "heads" / "IMG" / "history.csv", out / "heads" / "IMG_h0" / "history.csv")
    for name in ("audit_groups.csv", "audit_parameters.csv"):
        t = pd.read_csv(snap / "heads" / "IMG" / name)
        t["head"] = "IMG_h0"
        t.to_csv(out / "heads" / "IMG_h0" / name, index=False, lineterminator="\n")
    h = pd.read_csv(snap / "heads" / "H0" / "history.csv")
    h["seconds"] = 0.0
    h.to_csv(out / "heads" / s3c.B2 / "history.csv", index=False, lineterminator="\n")
    job = SimpleNamespace(out=out)
    rows = s3c.img_parity(job, pins, pins["img_fit"]) + s3c.h0_parity(job, pins, pins["h0_fit"])
    assert len(rows) == 9 and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    hist = pd.read_csv(out / "heads" / "IMG_h0" / "history.csv")
    hist.loc[7, "loss"] += 1e-12
    hist.to_csv(out / "heads" / "IMG_h0" / "history.csv", index=False, lineterminator="\n")
    bad = [r["check"] for r in s3c.img_parity(job, pins, pins["img_fit"]) if not r["ok"]]
    assert bad == ["IMG_h0 history.csv equals Stage 3A IMG (all columns but seconds)"]


# ---------------------------------------------------------------------------------------------------------------------
# Summary tables, D reading and figures on synthetic evidence
# ---------------------------------------------------------------------------------------------------------------------


def _vec(rng: np.random.Generator, centre: float) -> np.ndarray:
    """Point, 2,000 draws and 7 family rows of one metric."""
    return centre + 0.01 * rng.standard_normal(1 + N_DRAWS + 7)


def _synthetic(cfg: dict) -> tuple[SimpleNamespace, s3a.Evidence]:
    """A job view and an Evidence holding every key the 3C tables read (HYB-orig shifted up by 0.02)."""
    rng = np.random.default_rng(0)
    st = cfg["stage03a"]
    conds, angles = list(st["conditions"]), ["all", *[str(a) for a in st["angles"]]]
    units = [(f, b) for f in s3c.FITS for b in (20, 50)] + [(p, 50) for p in s3c.M_SOURCES]
    full, flight, light, strength = {}, {}, {}, {}
    for name, b in units:
        up = 0.02 if name.startswith("HYB-orig") else 0.0
        for c in conds:
            full[(name, b, c)] = {m: _vec(rng, 0.5 + up) for m in s3a.DECODED_METRICS}
            flight[(name, b, c)] = {a: {m: _vec(rng, 0.5 + up) for m in s3a.LIGHT_KEYS} for a in angles}
            strength[(name, b, c)] = {m: _vec(rng, 0.3) for m in s3a.STRENGTH_KEYS}
        mode = "anchor" if name in s3c.M_SOURCES else "refined"
        for kind in ("wrong", "mean"):
            light[f"{kind}__{name}__{s3a.epoch_label(b)}__{mode}__clean"] = \
                {a: {m: _vec(rng, 0.2) for m in s3a.LIGHT_KEYS} for a in angles}
    for seed in s3c.SEEDS:
        for variant in s3c.VARIANTS:
            for c in cfg["stage03c"]["reliance"]["conditions"]:
                light[f"reliance__HYB-orig_{seed}__e050__{variant}__{c}"] = \
                    {a: {m: _vec(rng, 0.5) for m in s3a.LIGHT_KEYS} for a in angles}
    for c in conds:
        light[f"own__IMG_h0__e050__anchor__{c}"] = {a: {m: _vec(rng, 0.45) for m in s3a.LIGHT_KEYS} for a in angles}
    for src in s3c.SHIFT_SOURCES:
        for lab in ("base", "shifted"):
            light[f"shift__{src}__e050__{lab}__clean"] = {a: {m: _vec(rng, 0.4) for m in s3a.LIGHT_KEYS}
                                                          for a in angles}
    ev = s3a.Evidence(cfg["stage01"]["physical_weights"], N_DRAWS, full, flight, light, strength, {}, {})
    return SimpleNamespace(cfg=cfg, st=st), ev


def test_summary_tables_reading_and_figures(checker: ModuleType) -> None:
    """The production tables build on synthetic evidence with the columns the checker and notebook read; the D
    reading equals the checker's rule on the saved contrasts; every Stage 3C figure renders."""
    cfg = load_v3_config()
    job, ev = _synthetic(cfg)
    tables = {"scores": s3c.score_table(job, ev), "contrasts": s3c.contrast_table(job, ev),
              "content_margins": s3c.margin_table(job, ev), "mechanism": s3c.mechanism_table(job, ev),
              "strength": s3c.strength_table(job, ev)}
    tables["reliance"], tables["reliance_contrasts"] = s3c.reliance_tables(job, ev)
    tables |= s3c.probe_tables(job, ev)
    record = s3c.readings(job, tables)
    rules = cfg["stage03c"]["decision"]
    for e, r in record["budgets"].items():
        assert (r["reading"], r["labels"]) == checker.d_reading(r["contrasts"], rules), e
        assert len(r["contrasts"]["delta_IMG"]["seeds"]) == 2
    assert record["primary_budget"] == "e050" and record["budgets"]["e050"]["role"] == "primary"
    assert set(record["recovery_4mrad"]) == {"e020", "e050"}
    sc = tables["scores"]
    assert {"fit", "arm", "seed", "budget", "condition", "angle", "metric", "estimate", "low_95"} <= set(sc.columns)
    assert set(sc.seed) == {"h0", "h1", "mean"} and COMPOSITE in set(sc.condition)
    assert {"contrast", "seed0", "seed1", "families_positive"} <= set(tables["contrasts"].columns)
    assert {"fit", "mode", "control"} <= set(tables["content_margins"].columns)
    mech = tables["mechanism"]
    assert (mech.quantity == "recovery_beyond_img").sum() == 2
    assert {"source", "kind"} <= set(tables["probe_scores"].columns)
    assert {"source", "quantity"} <= set(tables["shift"].columns)
    # Through CSV, as the notebook and the checker read them.
    csv = {k: pd.read_csv(io.StringIO(t.to_csv(index=False)), dtype={"angle": str})
           for k, t in tables.items()}
    telemetry = pd.DataFrame([{"fit": f, "update": u, "ratio_median": 0.01 * u, "ratio_q25": 0.0, "ratio_q75": 0.02 * u,
                               "projection_weight_l2": 0.1 * u} for f in s3c.FITS if not f.startswith("IMG")
                              for u in (0, 25, 125, 500, 1000, 1250)])
    layers = pd.DataFrame([{"pair": p, "layer": lay, "relative_to_adaptation": 0.5}
                           for p in ("a vs b", "c vs d") for lay in ("block_00", "block_01", "norm")])
    tokens = pd.DataFrame([{"pair": p, "block": b, "frames": "dev_clean", "cosine_median": 0.9}
                           for p in ("a vs b", "c vs d") for b in (2, 11)])
    figures = [report.fig_3c_scores(csv["scores"]), report.fig_3c_contrasts(csv["contrasts"], rules),
               report.fig_3c_angles(csv["contrasts"]), report.fig_3c_telemetry(telemetry),
               report.fig_3c_reliance(csv["reliance_contrasts"]),
               report.fig_3c_probes(csv["probe_scores"], csv["probe_contrasts"]), report.fig_3c_shift(csv["shift"]),
               report.fig_3c_seed_similarity(layers, tokens)]
    for fig in figures:
        fig.savefig(io.BytesIO(), format="png")   # renders every artist
        assert len(fig.axes) >= 1
    assert len(figures) == len(checker.FIGURES)
