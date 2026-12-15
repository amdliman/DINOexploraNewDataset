"""Stage 5 ExPLoRA scheme on the pretrained ViT-S/16: LoRA on Q and V, the trainable set and the fixed RoPE grid."""

import io

import pytest
import torch

from dinoexplora_pilot.backbone import build_backbone, stochastic_settings
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.lora import LoRAQKV, apply_explora

CFG = load_config()
DIM = 384

pytestmark = pytest.mark.weights


@pytest.fixture(scope="module")
def pretrained() -> torch.nn.Module:
    return build_backbone(CFG["backbone"])[0]


def student() -> torch.nn.Module:
    torch.manual_seed(0)
    return apply_explora(build_backbone(CFG["backbone"])[0], CFG["model"]["adapter"])


def test_lora_at_zero_b_is_the_pretrained_layer_and_k_never_moves(pretrained: torch.nn.Module) -> None:
    qkv = pretrained.blocks[0].attn.qkv
    x = torch.randn(2, 261, DIM, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = qkv(x)
        lora = LoRAQKV(qkv, rank=32, alpha=1)
        assert lora.weight is qkv.weight and lora.bias is qkv.bias and lora.scaling == 1 / 32
        assert torch.equal(lora(x), reference) and not lora.delta_weight().any()
        # A nonzero update moves Q and V only.
        lora.lora_B_q.normal_()
        lora.lora_B_v.normal_()
        out = lora(x)
    q, k, v = out.split(DIM, dim=-1)
    q0, k0, v0 = reference.split(DIM, dim=-1)
    assert torch.equal(k, k0) and not torch.equal(q, q0) and not torch.equal(v, v0)
    assert not lora.delta_weight()[DIM:2 * DIM].any()
    with pytest.raises(TypeError, match="LinearKMaskedBias"):
        LoRAQKV(lora, rank=32, alpha=1)


def test_explora_trains_exactly_the_named_set() -> None:
    model = student()
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    assert sum(trainable.values()) == 2_335_488
    lora = [n for n in trainable if ".lora_" in n]
    assert len(lora) == 4 * 11 and all(int(n.split(".")[1]) < 11 for n in lora)
    assert all(n.startswith("blocks.11.") for n in trainable if ".lora_" not in n and "norm" not in n
               and n not in ("cls_token", "storage_tokens"))
    assert {"norm.weight", "norm.bias", "cls_token", "storage_tokens"} <= trainable.keys()
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert {"patch_embed.proj.weight", "mask_token", "blocks.0.attn.qkv.weight", "blocks.0.attn.proj.weight",
            "blocks.0.mlp.fc1.weight"} <= frozen
    with pytest.raises(TypeError):
        apply_explora(model, CFG["model"]["adapter"])


def test_rope_augmentation_stays_off_after_a_reload(pretrained: torch.nn.Module) -> None:
    model, report = build_backbone(CFG["backbone"])
    assert report["rope_augmentation_on_construction"]["rescale_coords"] == 2
    assert not any(stochastic_settings(model).values())
    model.rope_embed.rescale_coords = 2.0
    buffer = io.BytesIO()
    torch.save(pretrained.state_dict(), buffer)
    buffer.seek(0)
    model.load_state_dict(torch.load(buffer, weights_only=True))
    assert not any(stochastic_settings(model).values())
    x = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        train = model.train().forward_features(x)["x_norm_patchtokens"]
        evaluated = model.eval().forward_features(x)["x_norm_patchtokens"]
    assert torch.equal(train, evaluated)
