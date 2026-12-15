"""Checks for coordinate-only shortcuts, paired material uncertainty and the fixed physical endpoint."""

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.v2.common import V2Roots, write_json
from dinoexplora_pilot.v2.physical_transfer_data import PHYSICAL_WEIGHTS
from dinoexplora_pilot.v2.physical_transfer_eval import summarize
from dinoexplora_pilot.v2.physical_transfer_train import coordinate_loss


def test_local_task_requires_image_content_and_ignores_ineligible_patches():
    specimens = torch.tensor([0, 1])
    eligible = torch.tensor([[True, True, False], [True, False, True]])
    tokens = torch.eye(6).reshape(2, 3, 6).requires_grad_()
    target = tokens.detach().clone().requires_grad_()
    loss, location, specimen = coordinate_loss(tokens, target, eligible, specimens, 0.1)
    assert location == specimen == 1
    loss.backward()
    assert target.grad is None and tokens.grad[eligible].abs().sum() > 0
    assert torch.count_nonzero(tokens.grad[~eligible]) == 0
    positions_only = torch.eye(3).expand(2, -1, -1)
    worse, location, specimen = coordinate_loss(positions_only, positions_only, eligible, specimens, 0.1)
    assert location == 1 and specimen < 1 and worse > loss
    # When both examples are from one specimen they must not be negatives of each other.
    shared, _, _ = coordinate_loss(positions_only, positions_only, eligible, torch.zeros_like(specimens), 0.1)
    assert shared < worse


def test_physical_decision_uses_both_gates_at_the_fixed_endpoint(tmp_path):
    roots = V2Roots(tmp_path, tmp_path, tmp_path, ())
    settings = {"updates": 500, "milestones": [250, 500], "seeds": [0, 1], "practical_ap": 0.010}
    specs = {}

    def add(name, recipe, arm, seed, update, gain):
        specs[name] = {"recipe": recipe, "arm": arm, "seed": seed, "update": update}
        for role in ("clean", "nominal_counted", *PHYSICAL_WEIGHTS):
            folder = tmp_path / "evaluation" / name / role
            folder.mkdir(parents=True, exist_ok=True)
            # A completely shared material effect must disappear from every paired difference.
            effect = gain if role == "alpha105_E" else 0.0
            draws = np.array([0.12, 0.30, 0.08, 0.15]) + effect
            np.savez(folder / "draws.npz", ap=draws)
            write_json(folder / "result.json", {"ap": draws[0]}, roots)

    add("original", "original", "original", -1, 0, 0)
    for seed in settings["seeds"]:
        for arm in ("physical", "poisson_only"):
            add(f"archived_{arm}_s{seed}", "global_patch", arm, seed, 500, 0)
            for u in settings["milestones"]:
                gain = 0.09 if arm == "physical" and u == 500 else 0
                add(f"early_{arm}_s{seed}_u{u}", "early_global_patch", arm, seed, u, gain)
    decision = summarize(specs, tmp_path, roots, settings)
    assert all(decision.values())
    contrasts = pd.read_csv(tmp_path / "contrasts.csv")
    row = contrasts.query(
        "comparison == 'physical minus original' and update == 500 and condition == 'physical_mean'"
    ).iloc[0]
    np.testing.assert_allclose([row.delta_ap, row.low_95, row.high_95], 0.03)
    add("early_poisson_only_s1_u500", "early_global_patch", "poisson_only", 1, 500, 0.12)
    decision = summarize(specs, tmp_path, roots, settings)
    assert decision["useful_vs_original"] and not decision["physical_beats_poisson"]
    assert not decision["advance_to_independent_validation"]
