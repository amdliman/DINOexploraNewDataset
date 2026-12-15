"""Strict load of the pretrained DINOv3 ViT-S/16 checkpoint."""

from pathlib import Path

import pytest
import torch

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import load_pretrained
from dinoexplora_pilot.config import load_config

BACKBONE = load_config()["backbone"]


def test_a_different_file_is_refused_before_loading(tmp_path: Path) -> None:
    impostor = tmp_path / "weights.pth"
    torch.save({"x": torch.zeros(1)}, impostor)
    with pytest.raises(ValueError, match="differs from the expected"):
        load_pretrained(impostor, BACKBONE["weights_sha256"])


@pytest.mark.weights
def test_checkpoint_sets_every_tensor_strictly() -> None:
    model, report = load_pretrained(BACKBONE["weights"], BACKBONE["weights_sha256"])
    assert report["sha256"] == BACKBONE["weights_sha256"]
    assert report["missing_keys"] == report["unexpected_keys"] == []
    assert (report["depth"], report["embed_dim"]) == (12, 384)
    assert report["n_tensors"] == len(model.state_dict())
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())


@pytest.mark.weights
def test_a_checkpoint_missing_one_tensor_fails_the_strict_load(tmp_path: Path) -> None:
    state = torch.load(BACKBONE["weights"], map_location="cpu", weights_only=True)
    dropped = sorted(state)[0]
    del state[dropped]
    partial = tmp_path / "partial.pth"
    torch.save(state, partial)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_pretrained(partial, sha256_file(partial))
