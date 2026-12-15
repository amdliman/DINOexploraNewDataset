"""Regression checks for the matched head design and paired SSL comparisons."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.probe import FreshFit, fit_fresh, tensor_sha256
from dinoexplora_pilot.v2 import stage02
from dinoexplora_pilot.v2.head_study import LAYERS, VIEWS, canonical, paired_comparisons


def test_spatial_heads_start_equal_and_learn_from_the_late_input():
    simple = canonical("linear_early", 17, 16)
    early, late = (canonical(h, 17, 16) for h in ("spatial_early", "spatial_early_late"))
    assert tensor_sha256(early) == tensor_sha256(late)
    generator = torch.Generator().manual_seed(9)
    batch = torch.randn(2, 384, 3, 3, generator=generator)
    other = torch.randn(2, 384, 3, 3, generator=generator)
    joined = torch.cat([batch, other], dim=1)
    torch.testing.assert_close(late(joined)[0], simple(batch)[0], atol=1e-6, rtol=1e-6)
    fit = FreshFit(late, {"lr": 0.001, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0}, "cpu")
    labels = torch.zeros(2, 1, 48, 48)
    labels[:, 0, 12, 14] = 1
    for _ in range(2):
        fit.step(joined, labels, torch.ones_like(labels, dtype=torch.bool), 10)
    assert not torch.equal(fit.head(joined)[0], fit.head(torch.cat([batch, batch], dim=1))[0])
    assert tensor_sha256(early) == tensor_sha256(late)


def test_head_gain_is_separate_from_ssl_gain_and_uses_paired_draws():
    epochs = [5, 20, 50]
    values = {}
    common = np.array([0.2, 0.1, 0.3, 0.15])
    for h, head in enumerate(LAYERS):
        for epoch in epochs:
            base = common + 0.004 * h + 0.0001 * epoch
            values["pretrained", head, epoch] = base
            for view in VIEWS:
                for seed in (0, 1):
                    values[f"{view}_s{seed}", head, epoch] = base + (seed + 1) * 0.001 + h * 0.002
    table = paired_comparisons(values, epochs)
    row = table.query("contrast == 'change in SSL gain versus linear head' and head == 'spatial_early_late'").iloc[0]
    np.testing.assert_allclose([row.delta_ap, row.low_95, row.high_95], 0.004)
    row = table.query("contrast == 'SSL minus original' and head == 'linear_early'").iloc[0]
    np.testing.assert_allclose([row.seed0, row.seed1, row.delta_ap], [0.001, 0.002, 0.0015])


def test_long_fit_keeps_the_archived_training_prefix():
    gen = torch.Generator().manual_seed(53)
    x = {k: torch.randn(n, 384, 2, 2, generator=gen) for k, n in [("train", 5), ("validation", 3)]}
    targets = {
        k: (torch.rand(len(v), 1, 32, 32, generator=gen), torch.ones(len(v), 1, 32, 32, dtype=torch.bool))
        for k, v in x.items()
    }
    opt = {"lr": 0.001, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0}
    ids = [str(i) for i in range(5)]
    run = SimpleNamespace(
        frames={"train": pd.DataFrame({"frame_id": ids})},
        device=torch.device("cpu"),
        s6=SimpleNamespace(optimizer=opt, batch=3, order_seed=29),
        targets=targets,
        pos_weight=3.0,
    )
    start = canonical("linear_early", 17, 64)
    heads, history, _ = stage02.fit_readout(run, start, x, [5, 20, 50])
    prefix, archived = fit_fresh(start, opt, x["train"], *targets["train"], ids, 3.0, epochs=20, batch=3, order_seed=29)
    assert tensor_sha256(heads[20]) == tensor_sha256(prefix.head)
    assert history[history.epoch < 20].batch_sha256.tolist() == archived.batch_sha256.tolist()
