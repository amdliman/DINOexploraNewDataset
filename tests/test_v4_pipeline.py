"""V4 sampler, model, probes, head schedule and deterministic resume on the synthetic fixture (CPU).

Tests that need the released DINOv3 weights are skipped when the weights file is absent.

.. code-block:: bash

    python -m pytest -q tests/test_v4_pipeline.py
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot.v4.common import Ledger, Roots, V4Error, WalltimeStop, load_v4_config, v1_config
from dinoexplora_pilot.v4.sampler import V4Sampler, normalize, schedule_balance, verify_batch


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return load_v4_config(profile="check")


@pytest.fixture(scope="module")
def pop(cfg: dict[str, Any]) -> Any:
    from dinoexplora_pilot.v4.fixtures import synthetic_population

    return synthetic_population(cfg)


def _weights(cfg: dict[str, Any]) -> bool:
    return Path(v1_config(cfg)["backbone"]["weights"]).is_file()


# ---------------------------------------------------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------------------------------------------------


def test_physical_and_poisson_batches_share_keys(cfg: dict[str, Any], pop: Any) -> None:
    ssl = cfg["ssl"]
    phys = V4Sampler(pop.views, "physical", 0, 4, ssl["dose_range"], pop.source, ssl["mask_ratio"])
    pois = V4Sampler(pop.views, "poisson", 0, 4, ssl["dose_range"], pop.source, ssl["mask_ratio"])
    for cursor in (0, 3, phys.updates_per_epoch + 1):
        a, b = phys.batch(cursor), pois.batch(cursor)
        verify_batch(a, "physical")
        verify_batch(b, "poisson")
        assert a.views.logical_id.tolist() == b.views.logical_id.tolist()
        assert (a.pairs == b.pairs).all() and (a.masked == b.masked).all()
        # Same keyed mask draw; only the alpha x 1.05 view (slot 3) has a different eligible set.
        same_alpha = a.pairs[np.arange(len(a.masked)), a.masked] != 3
        assert (a.masks[same_alpha] == b.masks[same_alpha]).all()
        assert np.allclose(a.views.dose, b.views.dose)
        # Slot 0 is the nominal view in both arms with the same dose and count keys: identical windows.
        assert torch.equal(a.window[0], b.window[0])
        assert not torch.equal(a.window[1], b.window[1])
    assert torch.equal(phys.batch(5).window, phys.batch(5).window)


def test_verify_batch_fails_closed_on_mixed_fields(cfg: dict[str, Any], pop: Any) -> None:
    ssl = cfg["ssl"]
    batch = V4Sampler(pop.views, "physical", 0, 2, ssl["dose_range"], pop.source, ssl["mask_ratio"]).batch(0)
    views = batch.views.copy()
    views.loc[views.slot == 2, "field_sha256"] = "other"
    with pytest.raises(V4Error):
        verify_batch(SimpleNamespace(**{**batch.__dict__, "views": views}), "physical")


def test_schedule_balance_over_six_epochs(cfg: dict[str, Any], pop: Any) -> None:
    s = V4Sampler(pop.views, "physical", 1, 4, cfg["ssl"]["dose_range"], pop.source, cfg["ssl"]["mask_ratio"])
    out = schedule_balance(s, 6)
    assert out["pair_spread"] == 0 and out["complete_batches"]
    assert len(set(out["signs"].values())) == 1
    assert out["masked_first_second"][0] == out["masked_first_second"][1]


def test_normalize_matches_views_preprocess() -> None:
    from dinoexplora_pilot.v4.sampler import log_window_np
    from dinoexplora_pilot.views import preprocess

    raw = torch.rand(2, 3, 256, 256) * 0.5
    window = torch.from_numpy(log_window_np(raw.numpy()))
    assert torch.allclose(normalize(window), preprocess(raw), atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# Probes and head schedule
# ---------------------------------------------------------------------------------------------------------------------


def test_ridge_matches_sklearn_on_standardized_features() -> None:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    from dinoexplora_pilot.v4.represent import fit_ridge, predict_ridge

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12)) * rng.uniform(0.1, 5, 12) + rng.normal(size=12)
    y = x[:, :2] @ np.array([[1.0, -0.5], [0.3, 2.0]]) + rng.normal(0, 0.2, (300, 2))
    fam = np.array([f"F{k % 6}" for k in range(300)])
    model = fit_ridge(x, y, fam, [["F0", "F1"], ["F2", "F3"], ["F4", "F5"]], [3.0], torch.device("cpu"))
    ref = Ridge(alpha=3.0).fit(StandardScaler().fit_transform(x), y)
    expected = ref.predict(StandardScaler().fit(x).transform(x))
    assert np.allclose(predict_ridge(model, x), expected, atol=1e-8)


def test_ridge_penalty_choice_uses_held_out_families() -> None:
    from dinoexplora_pilot.v4.represent import fit_ridge

    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 40))
    y = rng.normal(size=(120, 1))      # pure noise: the largest penalty wins on held-out families
    fam = np.array([f"F{k % 3}" for k in range(120)])
    model = fit_ridge(x, y, fam, [["F0"], ["F1"], ["F2"]], [1e-2, 1.0, 1e6], torch.device("cpu"))
    assert model["alpha"] == [1e6]


def test_cycle_batches_reproduce_v3_orders() -> None:
    from dinoexplora_pilot.v3.encoder_a import orders
    from dinoexplora_pilot.v4.head import cycle_batches

    ids = [f"frame-{k:04d}" for k in range(1575)]
    assert list(cycle_batches(ids, 500, 64, 29)) == list(orders(ids))


# ---------------------------------------------------------------------------------------------------------------------
# Model (released weights)
# ---------------------------------------------------------------------------------------------------------------------


def test_parameter_groups_and_gram(cfg: dict[str, Any]) -> None:
    if not _weights(cfg):
        pytest.skip("DINOv3 weights not available")
    from dinoexplora_pilot.v4.model import build_model, build_optimizer, gram_loss, inert_names, membership_audit

    v1 = v1_config(cfg)
    ssl = cfg["ssl"]
    for train_pe in (True, False):
        model = build_model(cfg, v1, 0, train_pe, torch.device("cpu"))
        opt = build_optimizer(model, v1["model"]["optim"], float(ssl["patch_embed_lr_ratio"]))
        rows = membership_audit(model, opt, ssl, train_pe)
        assert rows and all(r["expected_trainable"] == r["requires_grad"] for r in rows)
        pe = [g for g in opt.param_groups if g.get("name") == "patch_embed"]
        assert bool(pe) == train_pe
        assert all("qkv.bias" in n for n in inert_names(model))
    t = torch.randn(2, 256, 384)
    assert float(gram_loss(t, t)) == pytest.approx(0.0, abs=1e-10)
    assert float(gram_loss(t, torch.randn(2, 256, 384))) > 0


def test_block_outputs_match_intermediate_layers(cfg: dict[str, Any]) -> None:
    if not _weights(cfg):
        pytest.skip("DINOv3 weights not available")
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.v4.represent import block_outputs

    encoder, _ = build_backbone(v1_config(cfg)["backbone"], "cpu")
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        _, blocks, cls = block_outputs(encoder, x)
        ref = encoder.get_intermediate_layers(x, n=range(12), norm=True, return_class_token=True)
    for k in (0, 4, 11):
        assert torch.allclose(blocks[k], ref[k][0], atol=1e-5)
    assert torch.allclose(cls, ref[11][1], atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# Deterministic resume
# ---------------------------------------------------------------------------------------------------------------------


class _Deadline:
    """Plenty of time for ``calls`` loop checks, then none (forces the wall-time pause)."""

    def __init__(self, calls: int | None) -> None:
        self.calls, self.n = calls, 0

    def remaining(self) -> float:
        self.n += 1
        return 0.0 if self.calls is not None and self.n > self.calls else 1e9


def _ctx(cfg: dict[str, Any], pop: Any, root: Path, deadline: _Deadline) -> SimpleNamespace:
    roots = Roots(root / "reports", root / "runs", root / "data")
    runs_dir = root / "runs" / "r"
    runs_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(cfg=cfg, v1=v1_config(cfg), roots=roots, runs_dir=runs_dir,
                           ledger=Ledger(runs_dir / "units", roots), deadline=deadline, device=torch.device("cpu"),
                           pop=pop, views_digest="synthetic")


def test_interrupted_trajectory_resumes_bit_identically(cfg: dict[str, Any], pop: Any, tmp_path: Path) -> None:
    if not _weights(cfg):
        pytest.skip("DINOv3 weights not available")
    from dinoexplora_pilot.v4.train import Spec, train_trajectory

    spec = Spec("M2", "M2", 0, "init", int(cfg["ssl"]["updates"]))
    straight = train_trajectory(_ctx(cfg, pop, tmp_path / "a", _Deadline(None)), spec)
    paused = _ctx(cfg, pop, tmp_path / "b", _Deadline(3))
    with pytest.raises(WalltimeStop):
        train_trajectory(paused, spec)
    resumed = train_trajectory(_ctx(cfg, pop, tmp_path / "b", _Deadline(None)), spec)
    a, b = (json.loads((f / "audit.json").read_text()) for f in (straight, resumed))
    assert a["encoder_digest"] == b["encoder_digest"]
    assert a["final_state_digest"] == b["final_state_digest"]
    ha, hb = (pd.read_parquet(f / "history.parquet") for f in (straight, resumed))
    assert np.allclose(ha.total.to_numpy(), hb.total.to_numpy(), rtol=0, atol=0)
    # A sealed unit is skipped; a changed configuration is refused rather than silently resumed.
    assert train_trajectory(_ctx(cfg, pop, tmp_path / "b", _Deadline(0)), spec) == resumed
    changed = {**cfg, "ssl": {**cfg["ssl"], "mask_ratio": 0.31}}
    with pytest.raises(V4Error):
        train_trajectory(_ctx(changed, pop, tmp_path / "b", _Deadline(None)), spec)
