"""Hand-computed fixtures of V3 Stage 3A (freeze r2): heads, targets, losses, decoding, metrics and selection.

Every fixture is cheap and runs on the CPU before any real data is read; :func:`audit_side_effects` also runs on the
allocated GPU inside the job. :func:`perfect_offsets` is reused on three real training frames by the job.

.. code-block:: python

    table = run_stage03a_fixtures()
    table.query("status != 'PASS'")
"""

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dinoexplora_pilot.v3 import readout as ro


def _row(group: str, name: str, expected: Any, observed: Any, ok: bool) -> dict[str, Any]:
    return {"group": group, "fixture": name, "expected": str(expected), "observed": str(observed),
            "status": "PASS" if ok else "FAIL"}


def _keyed(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------------------------------------------------
# Heads: starts, sizes, upsampling, the V1 recipe and H3c's unused rows
# ---------------------------------------------------------------------------------------------------------------------


def _tokens(n: int, seed: int) -> torch.Tensor:
    return torch.randn(n, 384, 16, 16, generator=_keyed(seed))


def _batch(n: int, seed: int, positives: bool = True, background: bool = True) -> ro.Batch:
    """A synthetic batch with references at fixed positions (dense targets exactly as the job builds them)."""
    rng = np.random.default_rng(seed)
    from dinoexplora_pilot.probe_targets import build_target

    y = np.zeros((n, 1, *ro.SHAPE), np.float32)
    m = np.ones((n, 1, *ro.SHAPE), bool)
    s = np.zeros((n, 1, *ro.SHAPE), bool)
    off = np.zeros((n, 2, *ro.SHAPE), np.float32)
    st = np.zeros((n, 1, *ro.SHAPE), np.float32)
    for i in range(n):
        refs = rng.uniform(20, 235, size=(6, 2)) if positives else np.empty((0, 2))
        y[i, 0] = build_target(refs, m[i, 0])
        t = ro.dense_target(refs, rng.uniform(1, 50, len(refs)), m[i, 0], 10.0)
        s[i, 0], off[i], st[i, 0] = t.supervised, t.offset, t.strength
        if not background:
            m[i, 0] = s[i, 0]
    return ro.Batch(torch.from_numpy(y), torch.from_numpy(m), torch.from_numpy(s), torch.from_numpy(off),
                    torch.from_numpy(st))


def head_fixtures() -> list[dict[str, Any]]:
    """Parameter counts, starts, the bilinear matrices, deterministic backward and H3c's unused rows.

    .. code-block:: python

        rows = head_fixtures()
    """
    from dinoexplora_pilot.probe import canonical_head, tensor_sha256

    g = "heads"
    rows = []
    starts = {h: ro.start(h, 17) for h in ro.HEADS}
    for h, head in starts.items():
        rows.append(_row(g, f"{h} parameter count", ro.PARAMETERS[h], ro.parameter_count(head),
                         ro.parameter_count(head) == ro.PARAMETERS[h]))
    active = ro.PARAMETERS["H3c"] - sum(v.numel() for v in ro.unused_rows(starts["H3c"]).values())
    rows.append(_row(g, "H3c active parameters", 77_089, active, active == 77_089))
    digests = {h: tensor_sha256(starts[h]) for h in ("H3c", "H3", "H3m")}
    rows.append(_row(g, "H3c, H3 and H3m starts bitwise equal", "one digest", len(set(digests.values())),
                     len(set(digests.values())) == 1))
    canon = tensor_sha256(canonical_head(17))
    same = all(tensor_sha256(starts[h].center) == canon for h in ("H0", "H1", "H2"))
    rows.append(_row(g, "H0/H1/H2 centre start equals V1 canonical_head(17)", canon[:12], same, same))
    same = tensor_sha256(starts["H1"].offset) == tensor_sha256(starts["H2"].offset)
    rows.append(_row(g, "H1 and H2 offset starts equal", True, same, same))
    # A keyed start is reproducible and leaves the global RNG untouched.
    state = torch.get_rng_state()
    again = tensor_sha256(ro.start("H3", 17)) == digests["H3"] and torch.equal(state, torch.get_rng_state())
    rows.append(_row(g, "keyed start reproducible; global RNG untouched", True, again, again))

    # The fixed bilinear matrices equal torch's bilinear upsampling (align_corners False).
    x = torch.randn(2, 8, 16, 16, generator=_keyed(1), dtype=torch.float64)
    mine = ro.Upsample16().double()(x)
    ref = F.interpolate(x, scale_factor=16, mode="bilinear", align_corners=False)
    err = float((mine - ref).abs().max())
    rows.append(_row(g, "bilinear x16 equals torch bilinear (align_corners False)", "<= 1e-6", f"{err:.1e}",
                     err <= 1e-6))

    # Two backward passes of the token FCN are bitwise equal.
    head = ro.start("H3", 17).requires_grad_(True)
    tok = _tokens(1, 2)
    grads = []
    for _ in range(2):
        head.zero_grad(set_to_none=True)
        out = head(tok, tok, tok, tok)
        (out.center.square().mean() + out.offset.square().mean() + out.strength.mean()).backward()
        grads.append([p.grad.clone() for p in head.parameters()])
    same = all(torch.equal(a, b) for a, b in zip(*grads, strict=True))
    rows.append(_row(g, "two backward passes bitwise equal (H3, CPU)", True, same, same))

    # H3c: three centre-only updates leave the offset and strength rows at their start.
    fit = ro.MultiFit(starts["H3c"], "H3c", {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
                      "cpu")
    before = ro.unused_rows(starts["H3c"])
    batch = _batch(1, 3)
    for _ in range(3):
        fit.step((tok,) * 4, batch, 25.0)
    now = ro.unused_rows(fit.head)
    same = all(torch.equal(now[k], before[k]) for k in now)
    moved = not torch.equal(fit.head.out.weight[0], starts["H3c"].out.weight[0])
    rows.append(_row(g, "H3c unused rows unchanged after 3 updates (centre row moves)", "True, True",
                     f"{same}, {moved}", same and moved))
    return rows


def recipe_fixtures() -> list[dict[str, Any]]:
    """MultiFit reproduces V1's FreshFit for H0 bitwise; H1's centre branch equals H0's after every update.

    .. code-block:: python

        rows = recipe_fixtures()
    """
    from dinoexplora_pilot.probe import FreshFit, canonical_head, tensor_sha256

    g = "heads"
    opt = {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}
    tok = _tokens(2, 5)
    batch = _batch(2, 6)
    v1 = FreshFit(canonical_head(17), opt, "cpu")
    h0 = ro.MultiFit(ro.start("H0", 17), "H0", opt, "cpu")
    h1 = ro.MultiFit(ro.start("H1", 17), "H1", opt, "cpu")
    same_v1, same_h1, same_rec = True, True, True
    for _ in range(3):
        a = v1.step(tok, batch.y, batch.m, 25.0)
        b = h0.step((tok,), batch, 25.0)
        h1.step((tok,), batch, 25.0)
        same_rec &= a["loss"] == b["loss"] and a["grad_norm"] == b["grad_norm"] and \
            a["eligible_pixels"] == b["eligible_pixels"]
        same_v1 &= tensor_sha256(v1.head) == tensor_sha256(h0.head.center)
        same_h1 &= tensor_sha256(h1.head.center) == tensor_sha256(h0.head.center)
    return [_row(g, "MultiFit H0 equals V1 FreshFit bitwise (3 CPU updates; loss, grad norm, state)", True,
                 same_v1 and same_rec, same_v1 and same_rec),
            _row(g, "H1 centre branch equals H0 after every update (3 CPU updates)", True, same_h1, same_h1)]


# ---------------------------------------------------------------------------------------------------------------------
# Targets and losses
# ---------------------------------------------------------------------------------------------------------------------


def brute_assignment(refs: np.ndarray, eligible: np.ndarray, radius: float) -> dict[str, Any]:
    """Pixel-by-pixel nearest-reference assignment (ties to the lower index) with contested and tied pixels.

    .. code-block:: python

        brute_assignment(np.array([[10.0, 10.0]]), np.ones((32, 32), bool), 3.0)["owner"].max()   # 0
    """
    h, w = eligible.shape
    owner = np.full((h, w), -1)
    contested = tied = 0
    for r in range(h):
        for c in range(w):
            if not eligible[r, c] or not len(refs):
                continue
            d = np.hypot(r - refs[:, 0], c - refs[:, 1])
            near = np.flatnonzero(d <= radius)
            if not len(near):
                continue
            owner[r, c] = near[np.argmin(d[near])]
            if len(near) >= 2:
                contested += 1
                two = np.sort(d[near])[:2]
                tied += int(two[0] == two[1])
    return {"owner": owner, "contested": contested, "tied": tied}


def target_fixtures() -> list[dict[str, Any]]:
    """Assignment hand case: an exact tie, contested pixels, an unowned reference, an anchor collision and an
    ineligible anchor, against a brute-force assignment.

    .. code-block:: python

        rows = target_fixtures()
    """
    g = "targets"
    eligible = np.ones((64, 64), bool)
    # A (10, 10) and B (10, 14): pixel (10, 12) is an exact tie (to A). C (40, 40) sits in an ineligible hole.
    # D (25.0, 51.6) and E (25.0, 52.4): E's anchor (25, 52) is tied between D and E, so D owns it (collision).
    # F (55.2, 20.2): its anchor (55, 20) is ineligible; its neighbours are not.
    refs = np.array([[10.0, 10.0], [10.0, 14.0], [40.0, 40.0], [25.0, 51.6], [25.0, 52.4], [55.2, 20.2]])
    eligible[36:45, 36:45] = False
    eligible[55, 20] = False
    t = ro.dense_target(refs, np.arange(1.0, 7.0), eligible, 2.0)
    brute = brute_assignment(refs, eligible, 3.0)
    rows = [_row(g, "owner map equals brute force (ties to the lower index)", True,
                 np.array_equal(t.owner, brute["owner"]), np.array_equal(t.owner, brute["owner"])),
            _row(g, "exact tie (10, 12) owned by A (index 0)", 0, int(t.owner[10, 12]), t.owner[10, 12] == 0),
            _row(g, "contested pixels", brute["contested"], t.counts["contested_pixels"],
                 t.counts["contested_pixels"] == brute["contested"]),
            _row(g, "tie-broken pixels", brute["tied"], t.counts["tied_pixels"],
                 t.counts["tied_pixels"] == brute["tied"]),
            _row(g, "unowned references (C)", 1, t.counts["unowned_references"], t.counts["unowned_references"] == 1
                 and t.reference["owned"][2] == 0),
            _row(g, "anchor collision (E's anchor owned by D)", "[False x4, True, False]",
                 t.reference["anchor_collision"].tolist(),
                 t.reference["anchor_collision"].tolist() == [False, False, False, False, True, False]),
            _row(g, "ineligible anchors (C, F)", "[2, 5]", np.flatnonzero(t.reference["anchor_ineligible"]).tolist(),
                 np.flatnonzero(t.reference["anchor_ineligible"]).tolist() == [2, 5])]
    off_ok = bool(np.all(np.abs(t.offset[:, t.supervised]) <= 3.0))
    rows.append(_row(g, "offset components within 3 px on S", True, off_ok, off_ok))
    want = np.log1p(np.arange(1.0, 7.0)[t.owner[t.supervised]] / 2.0).astype(np.float32)
    same = np.array_equal(t.strength[t.supervised], want) and not t.strength[~t.supervised].any()
    rows.append(_row(g, "strength target log1p(I / s_train) on S, 0 elsewhere", True, same, same))
    return rows


def loss_fixtures() -> list[dict[str, Any]]:
    """Zero-positive and zero-background batches: zero loss, zero gradient, recorded counts.

    .. code-block:: python

        rows = loss_fixtures()
    """
    g = "losses"
    head = ro.start("H2", 17).requires_grad_(True)
    tok = _tokens(1, 7)
    rows = []
    for label, batch, zero in (("no positives", _batch(1, 8, positives=False), ("offset", "strength_pos")),
                               ("no background", _batch(1, 9, background=False), ("strength_bg",))):
        out = head(tok)
        losses = ro.component_losses(out, batch, 25.0, ro.COMPONENTS)
        for c in zero:
            value, count = losses[c]
            grads = torch.autograd.grad(value, [p for p in head.parameters()], allow_unused=True, retain_graph=True)
            gz = all(gr is None or not gr.any() for gr in grads)
            v = float(value.detach())
            rows.append(_row(g, f"{label}: {c} loss 0, gradient 0, count 0", "0, True, 0", f"{v}, {gz}, {count}",
                             v == 0 and gz and count == 0))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Decoding, serialization and content controls
# ---------------------------------------------------------------------------------------------------------------------


def perfect_offsets(refs: np.ndarray, eligible: np.ndarray, tolerance: float = 1e-6) -> dict[str, Any]:
    """Decode V1's centre target with the dense offset target as the offset map (a perfect, representable map).

    Every decoded anchor inside S must reach its owning reference: the decode arithmetic ``anchor + offset`` in
    float64 within ``tolerance`` px, and the stored float32 coordinate exactly ``fl32(anchor + offset)`` (the frozen
    float32 schema). Returns the counts and the worst error.

    .. code-block:: python

        perfect_offsets(np.array([[100.25, 60.5]]), np.ones((256, 256), bool))["ok"]
    """
    from dinoexplora_pilot.probe_targets import build_target

    refs = np.asarray(refs, np.float64).reshape(-1, 2)
    t = ro.dense_target(refs, np.ones(len(refs)), eligible, 1.0)
    d = ro.decode(build_target(refs, eligible), eligible, t.offset)
    r, c = d["anchor_row"].astype(np.int64), d["anchor_col"].astype(np.int64)
    inside = t.owner[r, c] >= 0
    k = t.owner[r[inside], c[inside]]
    rows64 = r[inside] + t.offset[0, r[inside], c[inside]].astype(np.float64)
    cols64 = c[inside] + t.offset[1, r[inside], c[inside]].astype(np.float64)
    err = float(np.max(np.hypot(rows64 - refs[k, 0], cols64 - refs[k, 1]))) if inside.any() else 0.0
    stored = np.array_equal(d["row"][inside], rows64.astype(np.float32)) and \
        np.array_equal(d["col"][inside], cols64.astype(np.float32))
    return {"anchors": len(r), "in_S": int(inside.sum()), "references_reached": len(np.unique(k)),
            "max_error_px": err, "float32_storage": bool(stored),
            "ok": bool(err <= tolerance and stored and len(np.unique(k)) == len(refs))}


def _calibration() -> Any:
    from dinoexplora_pilot.v3 import scoring

    return scoring.Calibration(128.0, 128.0, 0.02, 0.02)


def decoder_fixtures() -> list[dict[str, Any]]:
    """Perfect offsets, serialization across the 2 px tolerance in pixels and q, distinct confidence and strength,
    the decode audit hand case and the refined content control.

    .. code-block:: python

        rows = decoder_fixtures()
    """
    from dinoexplora_pilot.detection import match_centers
    from dinoexplora_pilot.v3 import scoring
    from dinoexplora_pilot.v3.stage03a import decoded_lists, decoded_table, strength_stats

    g = "decoder"
    rows = []
    eligible = np.ones(ro.SHAPE, bool)
    exact = perfect_offsets(np.array([[100.25, 60.5], [30.75, 200.125], [180.5, 90.0]]), eligible, 0.0)
    rows.append(_row(g, "perfect dyadic offsets decode exactly to the references", "3 references, error 0",
                     f"{exact['references_reached']} references, error {exact['max_error_px']}", exact["ok"]))
    generic = perfect_offsets(np.array([[77.3, 140.7], [150.123, 20.456], [210.9, 230.01]]), eligible)
    rows.append(_row(g, "perfect representable offsets decode within 1e-6 px (float32 storage rule)",
                     "<= 1e-6 and fl32(anchor + offset)",
                     f"{generic['max_error_px']:.1e}, stored {generic['float32_storage']}", generic["ok"]))

    # Serialization: an offset of -1.5 px moves the candidate from 3 px (miss) to 1.5 px (match) of the reference.
    s = scoring.Settings()
    center = np.zeros(ro.SHAPE, np.float32)
    center[103, 100] = 0.9
    offset = np.zeros((2, *ro.SHAPE), np.float32)
    offset[0, 103, 100] = -1.5
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.parquet"
        decoded_table([ro.decode(center, eligible, offset)]).to_parquet(path)
        back = decoded_lists(path, 1)[0]
    ref = np.array([[100.0, 100.0]])
    refined = scoring.match_frame(ro.decoded_found(back, True), ref, _calibration(), s)
    anchor = scoring.match_frame(ro.decoded_found(back, False), ref, _calibration(), s)
    ok = (len(refined.operating["op_px2"][1]) == 1 and len(refined.operating["op_q005"][1]) == 1
          and len(anchor.operating["op_px2"][1]) == 0 and len(anchor.operating["op_q005"][1]) == 0
          and float(back["row"][0]) == 101.5 and back["row"].dtype == np.float32)
    rows.append(_row(g, "refinement across 2 px survives parquet export and rematching (px and q)",
                     "refined matches at 1.5 px / 0.03 1/A, anchor misses at 3 px / 0.06 1/A",
                     f"refined {len(refined.operating['op_px2'][1])}/{len(refined.operating['op_q005'][1])}, "
                     f"anchor {len(anchor.operating['op_px2'][1])}/{len(anchor.operating['op_q005'][1])}", ok))

    # Confidence and strength are separate outputs: a confident weak false peak and a less confident strong true one.
    center = np.zeros(ro.SHAPE, np.float32)
    center[50, 50], center[80, 80] = 0.9, 0.6
    strength = np.zeros(ro.SHAPE, np.float32)
    strength[50, 50], strength[80, 80] = 0.1, 3.0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.parquet"
        decoded_table([ro.decode(center, eligible, None, strength, 10.0)]).to_parquet(path)
        back = decoded_lists(path, 1)[0]
    m = scoring.match_frame(ro.decoded_found(back, True), np.array([[80.0, 80.0]]), _calibration(), s)
    st = strength_stats([back], [m], [np.array([200.0])], np.array([0]), np.ones((1, 1)), 10.0, 1.0)["point"]
    want = np.float32(10.0) * np.expm1(np.float32([0.1, 3.0]))
    ok = (back["score"][:2].tolist() == [np.float32(0.9), np.float32(0.6)]
          and np.array_equal(back["strength"][:2], want)
          and st["median_tp"] > st["median_fp"] and st["tp_count"] == 1 and st["fp_count"] == 1)
    rows.append(_row(g, "confident weak FP and less confident strong TP keep distinct score and strength",
                     "scores [0.9, 0.6]; TP strength > FP strength",
                     f"scores {back['score'][:2].tolist()}; TP {st['median_tp']:.2f} FP {st['median_fp']:.2f}", ok))

    # Decode audit: an exact duplicate, a new close pair, out of bounds and out of mask.
    d = {"row": np.float32([10, 10, 20, 21, -0.6, 128]), "col": np.float32([10, 10, 20, 21.5, 50, 128])}
    mask = np.ones(ro.SHAPE, bool)
    mask[120:137, 120:137] = False
    a = ro.decode_audit(d, mask, 6)
    want = {"duplicate": [1, 1, 0, 0, 0, 0], "close": [1, 1, 1, 1, 0, 0], "out_of_bounds": [0, 0, 0, 0, 1, 0],
            "out_of_mask": [0, 0, 0, 0, 0, 1]}
    ok = all(a[k].astype(int).tolist() == v for k, v in want.items()) and int(a["duplicate_pairs"]) == 1 \
        and int(a["close_pairs"]) == 2
    rows.append(_row(g, "decode audit hand case (duplicate, close pair, out of bounds, out of mask)", want,
                     {k: a[k].astype(int).tolist() for k in want}, ok))

    # Refined content control: the donor's anchors move by the donor's own offsets onto the target's reference.
    rows.append(refined_control_fixture())
    near = match_centers(np.array([[100.0, 100.5]]), ref, 2.0)
    rows.append(_row(g, "matcher sanity: 0.5 px refined point matches", 1, len(near[1]), len(near[1]) == 1))
    return rows


def refined_control_fixture() -> dict[str, Any]:
    """Frame 0's wrong-frame donor (frame 1) has an anchor 3 px from frame 0's reference and an offset of -2.5 px:
    the refined control matches it (0.5 px), the integer-anchor control does not.

    .. code-block:: python

        refined_control_fixture()["status"]
    """
    from dinoexplora_pilot.v3 import diagnostics as dg
    from dinoexplora_pilot.v3.stage03a import _light, decoded_table

    eligible = np.ones(ro.SHAPE, bool)
    c0, c1 = np.zeros(ro.SHAPE, np.float32), np.zeros(ro.SHAPE, np.float32)
    c0[30, 30], c1[100, 103] = 0.9, 0.9
    off = np.zeros((2, *ro.SHAPE), np.float32)
    off[1, 100, 103] = -2.5
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        decoded_table([ro.decode(c0, eligible, np.zeros_like(off)), ro.decode(c1, eligible, off)]).to_parquet(
            tmp / "c.parquet")
        pd.DataFrame({"frame_index": [0, 1], "row": [100.0, 50.0], "col": [100.0, 50.0],
                      "I_ref": [5.0, 5.0]}).to_parquet(tmp / "r.parquet")
        task = {"settings": dg.DiagSettings(), "multiplicity": np.ones((1, 2)), "n_families": 2, "angles": [4],
                "donor_index": np.array([1, 0]), "kind": "wrong", "source": tmp / "c.parquet",
                "frames": {"family": np.array([0, 1]), "angle": np.array([4, 4]), "alpha": np.array([4.0, 4.0]),
                           "depth": np.array([60, 60])}, "references": tmp / "r.parquet", "label": "x"}
        refined = _light({**task, "refined": True})["draws"]["all"]["recall_op_px2"][0]
        anchor = _light({**task, "refined": False})["draws"]["all"]["recall_op_px2"][0]
    return _row("decoder", "refined content control: donor offsets on donor anchors, scored on the target",
                "recall 0.5 refined, 0 anchor", f"{refined}, {anchor}", refined == 0.5 and anchor == 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics and selection rules
# ---------------------------------------------------------------------------------------------------------------------


def spearman_fixtures() -> list[dict[str, Any]]:
    """Weighted Spearman with integer frequency weights equals Spearman of the expanded sample (mid-ranks).

    .. code-block:: python

        rows = spearman_fixtures()
    """
    from scipy.stats import spearmanr

    from dinoexplora_pilot.v3.stage03a import weighted_spearman_draws

    rng = np.random.default_rng(11)
    x = rng.integers(0, 8, 60).astype(float)
    y = x + rng.normal(0, 2, 60).round(1)
    fam = rng.integers(0, 4, 60)
    m = np.vstack([np.ones(4), rng.integers(0, 3, (6, 4)), np.eye(4)])
    got = weighted_spearman_draws(x, y, fam, m, chunk=3)
    want = []
    for row in m:
        w = row[fam].astype(int)
        xe, ye = np.repeat(x, w), np.repeat(y, w)
        want.append(spearmanr(xe, ye).statistic if len(xe) > 1 and np.ptp(xe) > 0 and np.ptp(ye) > 0 else np.nan)
    want = np.array(want)
    ok = np.array_equal(np.isnan(got), np.isnan(want)) and np.nanmax(np.abs(got - want)) <= 1e-12
    return [_row("metrics3a", "weighted Spearman = expanded-sample Spearman (mid-ranks; 11 weight rows)",
                 "<= 1e-12", f"{np.nanmax(np.abs(got - want)):.1e}", bool(ok))]


def _cand(cid: str, irap: float, rp25: float, gates: Sequence[bool] = (True,) * 4,
          strength: Sequence[bool] | None = None) -> dict[str, Any]:
    head, e = cid.split("/")
    c = {"id": cid, "head": head, "budget": int(e[1:]), "complexity": ro.COMPLEXITY[head],
         "gates": dict(zip(("G1", "G2", "G3", "G4"), gates, strict=True)), "irap": irap, "rp25": rp25}
    if strength is not None:
        c["strength_gates"] = dict(zip(("S1", "S2", "S3"), strength, strict=True))
    return c


def selection_fixtures() -> list[dict[str, Any]]:
    """Selection hand cases: gates, tie set, the 0.005 rule, H1 over H2, fallback to H0 e050 and H_I statuses.

    .. code-block:: python

        rows = selection_fixtures()
    """
    from dinoexplora_pilot.v3.stage03a import select_detector, select_strength

    g = "selection"
    rng = np.random.default_rng(3)
    nd = 400
    noise = rng.normal(0, 0.02, nd + 1)
    noise[0] = 0
    base = 0.40 + rng.normal(0, 0.01, nd + 1)
    base[0] = 0.40
    draws = {"H3/e050": base, "H3m/e050": base - 0.002 + noise, "H1/e050": base - 0.1, "H2/e050": base - 0.1,
             "H0/e050": base - 0.12, "H3c/e020": base + 0.5}
    cands = [_cand("H3/e050", 0.40, 0.200), _cand("H3m/e050", 0.398, 0.204), _cand("H1/e050", 0.30, 0.1),
             _cand("H2/e050", 0.30, 0.1), _cand("H0/e050", 0.28, 0.1),
             _cand("H3c/e020", 0.90, 0.9, (True, False, True, True))]
    r = select_detector(cands, draws, nd, 0.005)
    rows = [_row(g, "failing gate excluded (H3c/e020 G2)", "H3c/e020 not passing", r["failing"],
                 r["failing"] == {"H3c/e020": ["G2"]}),
            _row(g, "tie set: top and the candidates whose paired interval includes 0", ["H3/e050", "H3m/e050"],
                 r["tie_set"], r["tie_set"] == ["H3/e050", "H3m/e050"]),
            _row(g, "0.005 rule keeps H3 (0.200 >= 0.204 - 0.005); lower complexity wins", "H3/e050", r["selected"],
                 r["selected"] == "H3/e050" and r["kept"] == ["H3/e050", "H3m/e050"])]
    cands[0] = _cand("H3/e050", 0.40, 0.195)
    r = select_detector(cands, draws, nd, 0.005)
    rows.append(_row(g, "0.005 rule drops H3 at 0.195: H3m wins", "H3m/e050", r["selected"],
                     r["selected"] == "H3m/e050"))
    two = [_cand("H2/e050", 0.30, 0.1), _cand("H1/e050", 0.30, 0.1)]
    r = select_detector(two, draws, nd, 0.005)
    rows.append(_row(g, "H1 beats H2 in a detection tie at the same budget", "H1/e050", r["selected"],
                     r["selected"] == "H1/e050"))
    same = [_cand("H1/e020", 0.30, 0.1), _cand("H1/e050", 0.30, 0.1)]
    r = select_detector(same, {"H1/e020": base - 0.1, "H1/e050": base - 0.1}, nd, 0.005)
    rows.append(_row(g, "equal complexity: the shorter budget wins", "H1/e020", r["selected"],
                     r["selected"] == "H1/e020"))
    nan = [_cand("H3/e050", 0.40, float("nan")), _cand("H3m/e050", 0.398, float("nan"))]
    r = select_detector(nan, draws, nd, 0.005)
    rows.append(_row(g, "every rp25 unattainable: whole tie set kept, lowest complexity", "H3/e050", r["selected"],
                     r["selected"] == "H3/e050" and r["rp25_best"] is None))
    none = [_cand("H3/e050", 0.40, 0.2, (False, True, True, True))]
    r = select_detector(none, draws, nd, 0.005)
    rows.append(_row(g, "no passing candidate: fallback H0 e050", "H0/e050 fallback", f"{r['selected']} "
                     f"{r['fallback']}", r["selected"] == "H0/e050" and r["fallback"]))
    st = [_cand("H2/e050", 0.30, 0.1, (True, False, True, True), (True, True, True))]
    r = select_strength(st, draws, nd, 0.005)
    rows.append(_row(g, "H_I NOT_ESTABLISHED when no strength head passes G1-G4", "NOT_ESTABLISHED", r["status"],
                     r["status"] == "NOT_ESTABLISHED" and r["selected"] is None))
    st = [_cand("H2/e050", 0.30, 0.1, strength=(True, False, True)), _cand("H3/e050", 0.40, 0.2,
                                                                            strength=(False, True, True))]
    r = select_strength(st, draws, nd, 0.005)
    rows.append(_row(g, "H_I LIMITED when detector gates pass but S1-S3 do not", "LIMITED", r["status"],
                     r["status"] == "LIMITED" and r["selected"] is None))
    st = [_cand("H2/e050", 0.30, 0.1, strength=(True, True, True)), _cand("H3/e050", 0.40, 0.2,
                                                                           strength=(True, True, False))]
    r = select_strength(st, draws, nd, 0.005)
    rows.append(_row(g, "H_I PROVISIONAL: H2 kept although its detection equals H1's", "H2/e050 PROVISIONAL",
                     f"{r['selected']} {r['status']}", r["selected"] == "H2/e050" and r["status"] == "PROVISIONAL"))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Gradient audit side effects (CPU here; the job reruns it on the allocated GPU)
# ---------------------------------------------------------------------------------------------------------------------


def audit_side_effects(device: torch.device | str = "cpu", updates: int = 3) -> pd.DataFrame:
    """Three H3 updates with and without gradient audits give bitwise-equal parameters and AdamW moments, and the
    audit leaves the global RNG untouched.

    .. code-block:: python

        audit_side_effects(torch.device("cuda")).status.eq("PASS").all()
    """
    device = torch.device(device)
    opt = {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}
    tok = _tokens(1, 21).to(device)
    batch = _batch(1, 22)
    batch = ro.Batch(*(t.to(device) for t in (batch.y, batch.m, batch.s, batch.off, batch.strength)))
    plain = ro.MultiFit(ro.start("H3", 17), "H3", opt, device)
    audited = ro.MultiFit(ro.start("H3", 17), "H3", opt, device)
    rng_before = torch.get_rng_state()
    norms = []
    for _ in range(updates):
        plain.step((tok,) * 4, batch, 25.0)
        a = ro.audit_gradients(audited.head, "H3", (tok,) * 4, batch, 25.0, ro.COMPONENTS)
        norms.append(float(torch.linalg.vector_norm(a["vectors"][("body", "center")])))
        audited.step((tok,) * 4, batch, 25.0)
    ro.audit_gradients(audited.head, "H3", (tok,) * 4, batch, 25.0, ro.COMPONENTS)
    same_params = all(torch.equal(p, q) for p, q in zip(plain.head.parameters(), audited.head.parameters(),
                                                         strict=True))
    same_moments = True
    for p, q in zip(plain.head.parameters(), audited.head.parameters(), strict=True):
        sp, sq = plain.optimizer.state[p], audited.optimizer.state[q]
        same_moments &= all(torch.equal(torch.as_tensor(sp[k]), torch.as_tensor(sq[k])) for k in sp)
    no_grad = all(p.grad is None or torch.equal(p.grad, q.grad) for p, q in
                  zip(plain.head.parameters(), audited.head.parameters(), strict=True))
    rng_same = torch.equal(rng_before, torch.get_rng_state())
    finite = all(np.isfinite(norms))
    g = "gradient"
    return pd.DataFrame([
        _row(g, f"{updates} updates with and without audits: parameters bitwise equal ({device.type})", True,
             same_params, same_params),
        _row(g, f"{updates} updates with and without audits: AdamW moments bitwise equal ({device.type})", True,
             same_moments, same_moments),
        _row(g, f"audits leave .grad, the RNG and finiteness intact ({device.type})", "True, True, True",
             f"{no_grad}, {rng_same}, {finite}", no_grad and rng_same and finite)])


def run_stage03a_fixtures() -> pd.DataFrame:
    """Every CPU Stage 3A fixture as a table (``group``, ``fixture``, ``expected``, ``observed``, ``status``).

    .. code-block:: python

        run_stage03a_fixtures().query("status != 'PASS'")
    """
    rows = head_fixtures() + recipe_fixtures() + target_fixtures() + loss_fixtures() + decoder_fixtures() + \
        spearman_fixtures() + selection_fixtures()
    return pd.concat([pd.DataFrame(rows), audit_side_effects("cpu")], ignore_index=True)

