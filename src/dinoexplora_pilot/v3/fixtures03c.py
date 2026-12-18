"""Hand-computed fixtures of V3 Stage 3C-1 and 3C-M (V3.5 amendment, freeze r2).

Every fixture runs on the CPU before any real data is read: the hybrid's start and parameter counts, the
zero-initialized injection (initial function, first gradient, zeroed-injection ablation), the U16 token centres, the
random patch embedding, the telemetry definitions and their non-interference, the D reading, the donor checks, the
shift support, the seed-similarity helpers, the analytic costs and the registered matrix.

.. code-block:: python

    table = run_stage03c_fixtures()
    table.query("status != 'PASS'")
"""

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from dinov3.layers.attention import LinearKMaskedBias
from torch.nn import functional as F

from dinoexplora_pilot.lora import LoRAQKV
from dinoexplora_pilot.v3 import hybrid as hy
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import stage03a as s3a
from dinoexplora_pilot.v3 import stage03c as s3c
from dinoexplora_pilot.v3.fixtures03a import _batch, _keyed, _tokens
from dinoexplora_pilot.v3.stage02 import _mask

RULES = {"planning_delta": 0.010, "ap_guard": -0.010, "weakest_guard": -0.03}
RP_STATE = "58fc983cab0fe3a63bba725b0828d60705950c1505fbe436e0f7c9d17c06b694"
OPT = {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}


def _row(group: str, name: str, expected: Any, observed: Any, ok: bool) -> dict[str, Any]:
    return {"group": group, "fixture": name, "expected": str(expected), "observed": str(observed),
            "status": "PASS" if ok else "FAIL"}


def _c(estimate: float, low: float, high: float, seeds: tuple[float, ...] = (1.0, 1.0)) -> dict[str, Any]:
    return {"estimate": estimate, "low_95": low, "high_95": high, "seeds": list(seeds)}


def _images(n: int, seed: int) -> torch.Tensor:
    return torch.randn(n, 3, *ro.SHAPE, generator=_keyed(seed))


def architecture_fixtures() -> list[dict[str, Any]]:
    """Parameter counts, the IMG-identical start, the first gradient of P and the zeroed-injection ablation."""
    from dinoexplora_pilot.probe import tensor_sha256

    g = "architecture"
    rows = []
    for seed in (17, 19):
        h = hy.hybrid_start(seed)
        ok = hy.img_digest(h) == tensor_sha256(ro.start("IMG", seed))
        rows.append(_row(g, f"hybrid start: body and output = IMG start (probe seed {seed})", True, ok, ok))
    h = hy.hybrid_start(17)
    counts = (ro.parameter_count(h), ro.parameter_count(ro.start("IMG", 17)),
              sum(p.numel() for p in h.projection.parameters()),
              sum(p.numel() for p in hy.random_patch_embedding().parameters()))
    expected = (hy.PARAMETERS["HYB"], hy.PARAMETERS["IMG"], hy.PARAMETERS["projection"], hy.PARAMETERS["RP_frozen"])
    rows.append(_row(g, "parameters: HYB, IMG, P, random patch", "68836, 56516, 12320, 295296", counts,
                     counts == expected == (68_836, 56_516, 12_320, 295_296)))
    zero = not h.projection.weight.any() and not h.projection.bias.any()
    rows.append(_row(g, "P weight and bias exactly zero at the start", True, zero, bool(zero)))
    x, z = _images(1, 31), _tokens(1, 32)
    a, b = ro.start("IMG", 17)(x), h(x, z)
    same = all(torch.equal(getattr(a, k), getattr(b, k)) for k in ("center", "offset", "strength"))
    rows.append(_row(g, "hybrid start outputs = IMG start outputs bitwise (centre, offsets, strength)", True, same,
                     same))
    fit = ro.MultiFit(h, "IMG", OPT, "cpu")
    record = fit.step((x, z), _batch(1, 33), 25.0)
    gp = record["grad_norm_projection"]
    wp = hy.projection_norms(fit.head)["projection_weight_l2"]
    rows.append(_row(g, "first update: P gradient finite and > 0, P nonzero afterwards", "> 0, > 0",
                     f"{gp:.3g}, {wp:.3g}", math.isfinite(gp) and gp > 0 and wp > 0))
    groups = sorted(ro.parameter_groups("IMG", h))
    rows.append(_row(g, "parameter groups of the hybrid", "['body', 'out', 'projection']", groups,
                     groups == ["body", "out", "projection"]))
    # Zeroed injection on a trained-like hybrid equals its IMG part (trained body and output, no branch at all).
    trained = fit.head.eval().requires_grad_(False)
    with torch.no_grad():
        c, d = trained(x, z, zero_injection=True), hy.img_view(trained)(x)
    same = all(torch.equal(getattr(c, k), getattr(d, k)) for k in ("center", "offset", "strength"))
    rows.append(_row(g, "zeroed injection = the hybrid's IMG part bitwise", True, same, same))
    with torch.no_grad():
        moved = not torch.equal(trained(x, z).center, c.center)
    rows.append(_row(g, "nonzero P changes the output (the ablation is not vacuous)", True, moved, moved))
    return rows


def alignment_fixtures() -> list[dict[str, Any]]:
    """U16 token centres at 16 k + 7.5, and the half-patch shift support."""
    g = "alignment"
    rows = []
    t = torch.zeros(1, 1, 16, 16)
    t[0, 0, 3, 5] = 1.0
    m = ro.Upsample16()(t)[0, 0].double().numpy()
    r, c = np.indices(m.shape)
    centre = (float((m * r).sum() / m.sum()), float((m * c).sum() / m.sum()))
    peak = np.argwhere(m == m.max())
    rows.append(_row(g, "U16 token (3, 5) centred at (16 i + 7.5, 16 j + 7.5)", "(55.5, 87.5)", centre,
                     np.allclose(centre, (55.5, 87.5)) and peak[:, 0].tolist() == [55, 55, 56, 56]
                     and sorted(set(peak[:, 1].tolist())) == [87, 88]))
    s = s3c.shift_support(2.0, (8, 8), 16)
    base = ro.support_2d(_mask(2.0), [(8, 8)])
    inner = np.zeros_like(base)
    inner[16:240, 16:240] = True
    rows.append(_row(g, "shift support = mask(p) and mask(p + (8, 8)), 16 px border removed", True,
                     bool(np.array_equal(s, base & inner)), bool(np.array_equal(s, base & inner))))
    m2 = _mask(2.0)
    p = np.argwhere(m2 & ~np.roll(np.roll(m2, -8, 0), -8, 1))
    p = p[(p[:, 0] >= 16) & (p[:, 0] < 232) & (p[:, 1] >= 16) & (p[:, 1] < 232)]
    excluded = bool(len(p) == 0 or not s[p[0][0], p[0][1]])
    rows.append(_row(g, "a pixel whose shifted partner leaves the mask is excluded", True, excluded, excluded))
    return rows


def feature_fixtures() -> list[dict[str, Any]]:
    """The random patch embedding (deterministic, pinned, RNG untouched, frozen) and the non-affine LayerNorm."""
    from dinoexplora_pilot.probe import tensor_sha256

    g = "features"
    rows = []
    before = torch.get_rng_state()
    a, b = hy.random_patch_embedding(), hy.random_patch_embedding()
    same_rng = torch.equal(before, torch.get_rng_state())
    da, db = tensor_sha256(a), tensor_sha256(b)
    rows.append(_row(g, "random patch embedding: deterministic and equal to its pin", RP_STATE[:16],
                     da[:16], da == db == RP_STATE))
    frozen = not a.training and not any(p.requires_grad for p in a.parameters())
    rows.append(_row(g, "random patch embedding frozen, eval; global RNG untouched", "True, True",
                     f"{frozen}, {same_rng}", frozen and same_rng))
    other = tensor_sha256(hy.random_patch_embedding(1))
    rows.append(_row(g, "another key seed gives another embedding", True, other != da, other != da))
    x = torch.randn(2, 384, 4, 4, generator=_keyed(41)) * 3 + 2
    y = hy.token_layer_norm(x).double()
    mean, var = y.mean(dim=1), y.var(dim=1, unbiased=False)
    ok = float(mean.abs().max()) < 1e-6 and float((var - 1).abs().max()) < 1e-4 and y.shape == x.shape
    rows.append(_row(g, "non-affine per-token LayerNorm: mean 0, variance 1 over channels", "|mean| < 1e-6",
                     f"{float(mean.abs().max()):.1e}, {float((var - 1).abs().max()):.1e}", ok))
    f = hy.random_features(a, _images(2, 42), 1, torch.device("cpu"))
    ok = tuple(f.shape) == (2, 384, 16, 16) and bool(torch.isfinite(f).all())
    rows.append(_row(g, "random features [2, 384, 16, 16], finite", "(2, 384, 16, 16)", tuple(f.shape), ok))
    return rows


def telemetry_fixtures() -> list[dict[str, Any]]:
    """RMS ratio and its epsilon convention, the zero start, and non-interference with training."""
    from dinoexplora_pilot.probe import tensor_sha256

    g = "telemetry"
    rows = []
    r = hy.rms_ratio(np.array([1.0, 1.0, 0.0]), np.array([2.0, 0.0, 1e-13]))
    ok = r[0] == 0.5 and math.isnan(r[1]) and math.isnan(r[2])
    rows.append(_row(g, "ratio defined only when the denominator > 1e-12", "[0.5, nan, nan]", r.tolist(), ok))
    s = hy.ratio_summary(np.array([0.1, 0.3, np.nan]))
    ok = s["examples"] == 3 and s["undefined"] == 1 and math.isclose(s["median"], 0.2)
    rows.append(_row(g, "ratio summary counts undefined ratios", "3, 1, 0.2", (s["examples"], s["undefined"],
                                                                               s["median"]), ok))
    h = hy.hybrid_start(17)
    x, z = _images(2, 51), _tokens(2, 52)
    num, den = hy.branch_rms(h, x, z)
    rows.append(_row(g, "at the start every injection RMS is exactly 0, features > 0", "0, > 0",
                     f"{num.tolist()}, {den.min():.3g}", bool((num == 0).all() and (den > 0).all())))
    # Three updates with and without telemetry and audit: identical states, AdamW moments and RNG.
    batch = _batch(2, 53)
    plain = ro.MultiFit(hy.hybrid_start(17), "IMG", OPT, "cpu")
    watched = ro.MultiFit(hy.hybrid_start(17), "IMG", OPT, "cpu")
    rng = torch.get_rng_state()
    for _ in range(3):
        plain.step((x, z), batch, 25.0)
        hy.branch_rms(watched.head, x, z)
        ro.audit_gradients(watched.head, "IMG", (x, z), batch, 25.0, ro.COMPONENTS, ("body", "projection"))
        watched.step((x, z), batch, 25.0)
    same = tensor_sha256(plain.head) == tensor_sha256(watched.head)
    moments = all(torch.equal(torch.as_tensor(plain.optimizer.state[p][k]), torch.as_tensor(watched.optimizer.state[q][k]))
                  for p, q in zip(plain.head.parameters(), watched.head.parameters(), strict=True)
                  for k in plain.optimizer.state[p])
    rows.append(_row(g, "3 updates with and without telemetry and audit: states, moments and RNG equal",
                     "True, True, True", f"{same}, {moments}, {torch.equal(rng, torch.get_rng_state())}",
                     same and moments and torch.equal(rng, torch.get_rng_state())))
    first = {"initial_center_equal_img": True, "initial_offset_equal_img": True, "initial_strength_equal_img": True,
             "initial_img_digest_equal": True, "projection_grad_norm_update1": 0.01,
             "projection_weight_l2_after_update1": 0.02}
    ok = s3c.first_step_ok(first) and not s3c.first_step_ok({**first, "projection_grad_norm_update1": 0.0}) and \
        not s3c.first_step_ok({**first, "initial_offset_equal_img": False}) and \
        not s3c.first_step_ok({**first, "projection_weight_l2_after_update1": float("nan")})
    rows.append(_row(g, "first-step gate: all identities, P gradient > 0, P nonzero", True, ok, ok))
    return rows


def reading_fixtures() -> list[dict[str, Any]]:
    """The registered D reading on hand-computed contrasts."""
    g = "reading"
    rows = []
    good = {"delta_IMG": _c(0.02, 0.005, 0.035, (0.02, 0.02)), "delta_rp": _c(0.01, 0.002, 0.02),
            "delta_wf": _c(0.015, 0.004, 0.03), "ap": _c(0.0, -0.005, 0.005), "weakest": _c(0.0, -0.01, 0.01)}

    def read(**change: dict[str, Any]) -> dict[str, Any]:
        return hy.d_reading({**good, **change}, RULES)

    cases = [
        ("all criteria", {}, "DINO_ADDS_VALUE", []),
        ("Delta_IMG upper bound below delta", {"delta_IMG": _c(0.0, -0.01, 0.009)}, "NO_MEANINGFUL_GAIN", []),
        ("Delta_rp includes 0", {"delta_rp": _c(0.004, -0.002, 0.01)}, "INCONCLUSIVE", ["CAPACITY_NOT_RULED_OUT"]),
        ("Delta_rp clearly negative", {"delta_rp": _c(-0.02, -0.03, -0.01)}, "INCONCLUSIVE",
         ["RANDOM_PATCH_CONTROL_HIGHER"]),
        ("Delta_wf includes 0", {"delta_wf": _c(0.004, -0.002, 0.01)}, "INCONCLUSIVE",
         ["FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED"]),
        ("Delta_wf clearly negative", {"delta_wf": _c(-0.02, -0.03, -0.01)}, "INCONCLUSIVE",
         ["WRONG_FRAME_CONTROL_HIGHER"]),
        ("AP guard fails", {"ap": _c(-0.01, -0.02, 0.0)}, "INCONCLUSIVE", ["GUARD_NOT_MET:ap"]),
        ("one seed difference negative", {"delta_IMG": _c(0.02, 0.005, 0.035, (0.05, -0.01))}, "INCONCLUSIVE", []),
        ("estimate below delta, interval spans it", {"delta_IMG": _c(0.008, 0.001, 0.015)}, "INCONCLUSIVE", []),
        ("NaN control bound never meets", {"delta_wf": _c(0.01, float("nan"), float("nan"))}, "INCONCLUSIVE",
         ["FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED"]),
    ]
    for name, change, reading, labels in cases:
        r = read(**change)
        rows.append(_row(g, f"D: {name}", f"{reading} {labels}", f"{r['reading']} {r['labels']}",
                         r["reading"] == reading and r["labels"] == labels))
    ok = hy.recovery_beyond_img({"low_95": 0.01}, {"low_95": 0.001}) and \
        not hy.recovery_beyond_img({"low_95": 0.01}, {"low_95": 0.0}) and \
        not hy.recovery_beyond_img({"low_95": float("nan")}, {"low_95": 0.1})
    rows.append(_row(g, "4 mrad recovery needs both lower bounds > 0", True, ok, ok))
    return rows


def donor_fixtures() -> list[dict[str, Any]]:
    """Donor checks: a valid derangement passes; a fixed point, a wrong family and a geometry mismatch fail."""
    g = "donors"
    fam = ["A", "A", "B", "B", "C", "C"]
    angle = np.array([1, 2, 1, 2, 1, 2])
    depth = np.array([10, 10, 10, 10, 10, 10])
    alpha = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    der = {"A": "B", "B": "C", "C": "A"}
    good = np.array([2, 3, 4, 5, 0, 1])
    rows = []
    ok = all(r["ok"] for r in s3c.donor_checks(fam, angle, depth, alpha, good, der, "x"))
    rows.append(_row(g, "valid derangement passes every check", True, ok, ok))
    for name, donor, alpha_, check in (
            ("fixed point", np.array([1, 0, 4, 5, 2, 3]), alpha, "no fixed point (donor family differs)"),
            ("wrong donor family", np.array([4, 5, 0, 1, 2, 3]), alpha, "donor family equals the frozen derangement"),
            ("angle mismatch", np.array([3, 2, 5, 4, 1, 0]), alpha, "equal nominal angle"),
            ("effective semiangle mismatch", good, np.array([1.0, 2.0, 1.0, 2.0, 1.1, 2.0]),
             "equal effective semiangle")):
        rs = {r["check"]: r["ok"] for r in s3c.donor_checks(fam, angle, depth, alpha_, donor, der, "x")}
        rows.append(_row(g, f"donor check fails on a {name}", False, rs.get(check), rs.get(check) is False))
    return rows


def similarity_fixtures() -> list[dict[str, Any]]:
    """Seed-similarity helpers on toy states and tokens."""
    g = "similarity"
    rows = []
    o = {"blocks.0.w": torch.tensor([1.0, 0.0]), "blocks.1.w": torch.tensor([0.0, 2.0]), "norm.b": torch.zeros(2),
         "idx": torch.tensor([1, 2])}
    a = {**o, "blocks.0.w": torch.tensor([1.0, 1.0])}
    b = {**o, "blocks.0.w": torch.tensor([2.0, 0.0])}
    t = {r["tensor"]: r for r in hy.tensor_distances(a, b, o)}
    ok = math.isclose(t["blocks.0.w"]["l2_a_minus_b"], math.sqrt(2)) and t["blocks.0.w"]["adapted"] and \
        not t["blocks.1.w"]["adapted"] and not t["idx"]["floating"] and t["idx"]["a_equals_b"] and \
        t["blocks.0.w"]["layer"] == "block_00"
    rows.append(_row(g, "per-tensor distances, adapted flag, buffers by equality, layer", True, ok, ok))
    s = hy.distance_summary(list(t.values()), adapted_only=True)
    ok = s["tensors"] == 1 and math.isclose(s["relative_to_original"], math.sqrt(2)) and \
        math.isclose(s["relative_to_adaptation"], math.sqrt(2) / 1.0)
    rows.append(_row(g, "pooled relative L2 (adapted): sqrt(2)/1 and sqrt(2)/mean(1, 1)", "1.414, 1.414",
                     f"{s['relative_to_original']:.3f}, {s['relative_to_adaptation']:.3f}", ok))
    ok = math.isnan(hy.relative(0.0, 0.0)) and hy.relative(1.0, 2.0) == 0.5
    rows.append(_row(g, "0 / 0 is NaN (explicit denominator convention)", "nan, 0.5", ok, ok))
    x = torch.randn(2, 8, 3, 3, generator=_keyed(61))
    same, opp = hy.token_similarity(x, x), hy.token_similarity(x, -x)
    ok = math.isclose(same["cosine_min"], 1.0, abs_tol=1e-12) and same["normalized_difference_max"] == 0.0 and \
        same["bitwise_equal"] and math.isclose(opp["cosine_max"], -1.0, abs_tol=1e-12) and \
        math.isclose(opp["normalized_difference_min"], 2.0, abs_tol=1e-12) and same["tokens"] == 18
    rows.append(_row(g, "token similarity: identical cos 1 / diff 0; negated cos -1 / diff 2", True, ok, ok))
    try:
        hy.tensor_distances(a, {**b, "extra": torch.zeros(1)}, o)
        raised = False
    except ValueError:
        raised = True
    rows.append(_row(g, "misaligned states raise", True, raised, raised))
    # ExPLoRA fold: a real LoRAQKV with trained-like B computes with the effective weight; keys = the plain layer's.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(62)
        plain = LinearKMaskedBias(4, 12)
        plain.bias_mask.fill_(1.0)
        keys = sorted(f"blocks.0.attn.qkv.{k}" for k in plain.state_dict())
        lora = LoRAQKV(plain, rank=2, alpha=1.0)
    with torch.no_grad():
        lora.lora_B_q.copy_(torch.randn(4, 2, generator=_keyed(63)))
        lora.lora_B_v.copy_(torch.randn(4, 2, generator=_keyed(64)))
        x = torch.randn(3, 4, generator=_keyed(65))
        eff = hy.effective_state({f"blocks.0.attn.qkv.{k}": v for k, v in lora.state_dict().items()}, lora.scaling)
        w = eff["blocks.0.attn.qkv.weight"]
        err = float((F.linear(x.double(), w, (lora.bias * lora.bias_mask).double()) - lora(x).double()).abs().max())
        same_k = torch.equal(w[4:8], lora.weight[4:8].double())
    ok = sorted(eff) == keys and w.dtype == torch.float64 and same_k and err < 1e-5
    rows.append(_row(g, "ExPLoRA fold: plain keys, float64, K rows unchanged, output = LoRAQKV(x)", "max |diff| < 1e-5",
                     f"keys {'equal' if sorted(eff) == keys else 'differ'}; max |diff| {err:.1e}", ok))
    return rows


def matrix_fixtures() -> list[dict[str, Any]]:
    """Names, the registered matrix and counts, the analytic costs."""
    g = "matrix"
    rows = []
    ok = s3c.fit_name("HYB-orig", "h1") == "HYB-orig_h1" and s3c.arm_of("HYB-orig_h1") == "HYB-orig" and \
        s3c.seed_of("HYB-wf_h0") == "h0" and "__" not in "".join(s3c.FITS + s3c.PROBES)
    rows.append(_row(g, "fit names round-trip; no '__' (receipt keys split on it)", True, ok, ok))
    cfg = {"stage03c": {"head_seeds": {"h0": {"probe_seed": 17, "order_seed": 29},
                                       "h1": {"probe_seed": 19, "order_seed": 31}},
                        "mechanism": {"head_seed": "h0"}}}
    specs = s3c.fit_specs(cfg)
    names = [s.name for s in specs]
    ok = names[:8] == list(s3c.FITS) and names[8:] == [s3c.B2, *s3c.PROBES] and \
        [(s.probe_seed, s.order_seed) for s in specs[:2]] == [(17, 29), (19, 31)] and \
        all(s.telemetry == (s.kind == "HYB") for s in specs) and all(s.audited == (s.kind != "H0") for s in specs)
    rows.append(_row(g, "fit order (IMG_h0 first), seeds, audit and telemetry flags", True, ok, ok))
    ok = s3c.COUNTS["full_partitions"] == 108 and s3c.COUNTS["light_tasks"] == 78 and s3c.COUNTS["fits"] == 8
    rows.append(_row(g, "registered counts: 8 fits, 108 full partitions, 78 light tasks", "8, 108, 78",
                     (s3c.COUNTS["fits"], s3c.COUNTS["full_partitions"], s3c.COUNTS["light_tasks"]), ok))
    costs = (round(hy.img_gmac(), 2), round(hy.branch_gmac(), 3), round(hy.vit_gmac(3), 2), round(hy.vit_gmac(12), 2))
    rows.append(_row(g, "analytic GMAC: IMG, branch, DINO to block 2, all 12 blocks", "(3.69, 0.039, 1.62, 6.25)",
                     costs, costs == (3.69, 0.039, 1.62, 6.25)))
    a = pd.DataFrame({"x": [1.0, float("nan")], "o": ["", None], "seconds": [1, 2]})
    b = pd.DataFrame({"x": [1.0, float("nan")], "o": ["", None], "seconds": [3, 4]})
    ok = s3c._frame_equal(a, b, ("seconds",))[0] and not s3c._frame_equal(a, b, ())[0]
    rows.append(_row(g, "parity table comparison: NaN equals NaN, skipped columns ignored", True, ok, ok))
    # Candidate parity through the production decoder: H0 (no strength map, strength NaN by construction) equals
    # itself; a changed score, or a real strength in place of NaN, does not.
    rng = np.random.default_rng(3)
    centres, strength, m = rng.random((2, *ro.SHAPE), np.float32), rng.random((2, *ro.SHAPE), np.float32), _mask(2.0)
    h0 = s3a.decoded_table([ro.decode(c, m) for c in centres])
    img = s3a.decoded_table([ro.decode(c, m, None, s, 1.0) for c, s in zip(centres, strength, strict=True)])
    moved = h0.copy()
    moved.loc[0, "score"] = np.float32(moved.loc[0, "score"] + 1)
    ok = bool(h0.strength.isna().all()) and s3c.same_candidates(h0, h0.copy()) and \
        s3c.same_candidates(img, img.copy()) and not s3c.same_candidates(h0, moved) and \
        not s3c.same_candidates(h0, img)
    rows.append(_row(g, "candidate parity: H0's NaN strength equals itself; changed score or real strength not",
                     True, ok, ok))
    return rows


def run_stage03c_fixtures() -> pd.DataFrame:
    """Every Stage 3C fixture as a table (``group``, ``fixture``, ``expected``, ``observed``, ``status``).

    .. code-block:: python

        run_stage03c_fixtures().query("status != 'PASS'")
    """
    return pd.DataFrame(architecture_fixtures() + alignment_fixtures() + feature_fixtures() + telemetry_fixtures()
                        + reading_fixtures() + donor_fixtures() + similarity_fixtures() + matrix_fixtures())
