"""V2 Stage 2: readout heads, the keyed feature cache, the selection rule and the fixture counters (CPU only)."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from dinoexplora_pilot.probe import canonical_head, tensor_sha256
from dinoexplora_pilot.v2 import features, readouts, stage02
from dinoexplora_pilot.v2.common import V2Roots, load_v2_config

PROBE = load_v2_config()["probe"]
SPECS = {s["name"]: s for s in PROBE["readouts"]}


def test_upsample_equals_nearest_interpolation() -> None:
    x = torch.randn(2, 3, 5, 7)
    assert torch.equal(readouts.upsample2x(x), F.interpolate(x, scale_factor=2, mode="nearest"))


def test_heads_map_inputs_to_full_resolution_logits() -> None:
    for name, channels in (("affine_b11", 384), ("decoder_b11", 384), ("decoder_b02-05-08-11", 1536),
                           ("image_fcn", 3)):
        head = readouts.canonical(SPECS[name], PROBE, 17)
        size = 256 if name == "image_fcn" else 16
        logits, heat = head(torch.randn(2, channels, size, size))
        assert logits.shape == heat.shape == (2, 1, 256, 256), name
        assert torch.allclose(heat, logits.sigmoid())
    assert readouts.parameters(readouts.canonical(SPECS["affine_b11"], PROBE, 17)) == 98_560
    assert readouts.ImageFCN().receptive_field_px == 67
    with pytest.raises(ValueError, match="channels"):
        readouts.TokenDecoder(4)(torch.zeros(1, 384, 16, 16))


def test_decoder_varies_within_a_patch_and_affine_start_is_v1() -> None:
    decoder = readouts.canonical(SPECS["decoder_b11"], PROBE, 17)
    heat = decoder(torch.randn(1, 384, 16, 16))[1][0, 0]
    blocks = heat.reshape(16, 16, 16, 16).permute(0, 2, 1, 3)   # [patch row, patch col, row in patch, col in patch]
    assert float(blocks.flatten(2).std(dim=2).min()) > 0         # not one value per 16 x 16 patch
    assert tensor_sha256(readouts.canonical(SPECS["affine_b11"], PROBE, 17)) == tensor_sha256(canonical_head(17))


def test_canonical_starts_are_keyed_and_leave_the_global_rng() -> None:
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    a = readouts.canonical(SPECS["decoder_b02-05-08-11"], PROBE, 17)
    assert torch.equal(torch.rand(3), expected)
    b = readouts.canonical(SPECS["decoder_b02-05-08-11"], PROBE, 17)
    c = readouts.canonical(SPECS["decoder_b02-05-08-11"], PROBE, 18)
    assert tensor_sha256(a) == tensor_sha256(b) != tensor_sha256(c)
    assert not a.training and not any(p.requires_grad for p in a.parameters())


@pytest.mark.parametrize("spec", [{"head": "affine", "layers": [8, 11]}, {"head": "image_fcn", "layers": [11]},
                                  {"head": "decoder", "layers": []}, {"head": "mlp", "layers": [11]}])
def test_invalid_readouts_are_refused(spec: dict) -> None:
    with pytest.raises(ValueError):
        readouts.architecture(spec, PROBE)


IDENTITY = {"name": "pretrained", "state_sha256": "a" * 64, "file_sha256": "b" * 64, "hub_entry": "dinov3_vits16",
            "dinov3_commit": "c"}
EXTRACTION = {"precision": "tf32", "batch": 64, "dtype": "float32"}
FRAMES = {"train": ["t0", "t1", "t2"], "validation": ["v0", "v1"]}


def test_cache_key_changes_with_every_input() -> None:
    key, _ = features.cache_record(IDENTITY, [2, 5, 8, 11], FRAMES, EXTRACTION)
    assert key == features.cache_record(dict(IDENTITY), [2, 5, 8, 11], dict(FRAMES), dict(EXTRACTION))[0]
    variants = [
        (IDENTITY | {"state_sha256": "d" * 64}, [2, 5, 8, 11], FRAMES, EXTRACTION),     # snapshot weights
        (IDENTITY, [2, 5, 8], FRAMES, EXTRACTION),                                    # blocks
        (IDENTITY, [2, 5, 8, 11], FRAMES | {"train": ["t1", "t0", "t2"]}, EXTRACTION),  # frame order
        (IDENTITY, [2, 5, 8, 11], FRAMES, EXTRACTION | {"batch": 32}),                # extraction batch
        (IDENTITY, [2, 5, 8, 11], FRAMES, EXTRACTION | {"precision": "fp32"}),        # precision
    ]
    assert len({key} | {features.cache_record(*v)[0] for v in variants}) == len(variants) + 1


def _roots(tmp_path: Path) -> V2Roots:
    return V2Roots(tmp_path / "reports" / "v2", tmp_path / "outputs" / "runs" / "v2", tmp_path / "data_v2",
                   (tmp_path / "v1",))


def test_feature_cache_round_trip_and_refusals(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    cache = features.FeatureCache(roots.runs / "probe" / "features", roots)
    key, record = features.cache_record(IDENTITY, [8, 11], FRAMES, EXTRACTION)
    tokens = {"train": {8: torch.randn(3, 384, 16, 16), 11: torch.randn(3, 384, 16, 16)},
              "validation": {8: torch.randn(2, 384, 16, 16), 11: torch.randn(2, 384, 16, 16)}}
    assert cache.load("pretrained", key, record, torch.device("cpu")) is None
    meta = cache.save("pretrained", key, record, tokens)
    assert meta["bytes"] == sum(f["bytes"] for f in meta["files"]) and len(meta["files"]) == 4
    back = cache.load("pretrained", key, record, torch.device("cpu"))
    assert all(torch.equal(back[s][b], tokens[s][b]) for s in tokens for b in tokens[s])
    # A snapshot's identity has another key, hence another directory: the pretrained entry is never read for it.
    other, other_record = features.cache_record(IDENTITY | {"state_sha256": "d" * 64}, [8, 11], FRAMES, EXTRACTION)
    assert cache.load("pretrained", other, other_record, torch.device("cpu")) is None
    with pytest.raises(ValueError, match="differs from the request"):
        cache.load("pretrained", key, record | {"layers": [11]}, torch.device("cpu"))
    path = cache.directory("pretrained", key) / "train_b11.npy"
    np.save(path, np.zeros((3, 384, 16, 16), np.float32))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        cache.load("pretrained", key, record, torch.device("cpu"))
    with pytest.raises(PermissionError):
        features.FeatureCache(tmp_path / "v1" / "features", roots).save("pretrained", key, record, tokens)


def _matrix(rows: list[tuple[str, int, float, float, bool, bool, int]]) -> pd.DataFrame:
    return pd.DataFrame([{"model": f"pretrained/{r}/e{e:03d}", "readout": r, "epochs": e, "ap": ap, "p_at_k": pk,
                          "meets_target": meets, "selectable": sel, "parameters": n, "updates": 25 * e}
                         for r, e, ap, pk, meets, sel, n in rows])


def test_selection_rule_prefers_passing_readouts_then_ap_then_size() -> None:
    m = _matrix([("affine_b11", 5, 0.09, 0.2, False, True, 98_560),
                 ("decoder_b11", 5, 0.08, 0.2, True, True, 442_497),
                 ("decoder_b11", 20, 0.08, 0.2, True, True, 442_497),
                 ("image_fcn", 20, 0.50, 0.9, True, False, 56_417)])
    chosen, provisional = stage02.select(m)
    assert (chosen["model"], provisional) == ("pretrained/decoder_b11/e005", False)
    chosen, provisional = stage02.select(m.assign(meets_target=False))
    assert (chosen["model"], provisional) == ("pretrained/affine_b11/e005", True)


def test_offset_and_multipeak_counters() -> None:
    # Frame f: references 0 and 1 share patch (0, 0), reference 2 is alone; the first two candidates hit 0 and 2.
    refs = pd.DataFrame({"frame_id": "f", "ref_index": [0, 1, 2], "row": [3.0, 10.0, 40.0], "col": [3.0, 12.0, 40.0]})
    events = pd.DataFrame({"frame_id": "f", "rank": [0, 1, 2], "tp": [True, True, False], "ref_index": [0, 2, -1],
                           "score": [0.9, 0.8, 0.1]})
    cands = pd.DataFrame({"frame_id": "f", "rank": [0, 1, 2], "row": [3, 40, 17], "col": [3, 40, 18],
                          "primary": [True, True, False]})
    out = stage02.multipeak({"references": refs, "ap_events": events}, k=2)
    assert out == {"refs_shared_patch": 2, "recall_shared_patch": 0.5, "refs_alone": 1, "recall_alone": 1.0,
                   "multi_reference_patches": 1, "patches_two_recovered": 0.0}
    counts = stage02.offset_counts({"candidates": cands}, k=2)
    assert counts["primary"].sum() == 2 and counts["top2"][16 * 3 + 3] == 1 and counts["top2"][16 * 8 + 8] == 1
    assert stage02.model_key("pretrained", "affine_b11", 5) == "pretrained/affine_b11/e005"


@pytest.mark.weights
def test_snapshot_weights_change_tokens_grid_and_cache_key() -> None:
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.config import load_config

    backbone = load_config()["backbone"]
    encoder, report = build_backbone(backbone, "cpu")
    images = torch.randn(2, 3, 256, 256)
    grid = features.grid_check(encoder, images, [2, 5, 8, 11], torch.device("cpu"), "fp32")
    assert all(s == [2, 384, 16, 16] for s in grid["square_shapes"].values())
    assert all(s == [2, 384, 16, 14] for s in grid["crop_shapes"].values())
    assert grid["v1_last_block_max_abs_diff"] == 0.0
    snapshot = copy.deepcopy(encoder)
    with torch.no_grad():
        snapshot.blocks[5].mlp.fc1.weight.mul_(1.01)
    before = features.layer_tokens(encoder, images, [2, 11])
    after = features.layer_tokens(snapshot, images, [2, 11])
    assert torch.equal(before[0], after[0]) and not torch.equal(before[1], after[1])   # block 5 changed only later
    keys = {features.cache_record(features.encoder_identity("x", e, report["sha256"], backbone), [11], FRAMES,
                                  EXTRACTION)[0] for e in (encoder, snapshot)}
    assert len(keys) == 2
