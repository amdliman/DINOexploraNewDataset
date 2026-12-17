"""Stage 2B fixtures with hand-computed answers: shifts and supports, tokens, pair statistics, offsets and windows.

Each fixture compares a :mod:`dinoexplora_pilot.v3.representation` function with a value worked out by hand. The
job runs them (with the Stage 2A and metric fixtures) before any real-data diagnostic; a failure stops the job.

.. code-block:: python

    table = run_stage02b_fixtures()
    assert (table.status == "PASS").all()
"""

import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.v3 import representation as rep
from dinoexplora_pilot.views import log_window, preprocess

TOL = 1e-6


def _row(name: str, expected: Any, observed: Any, ok: bool) -> dict[str, Any]:
    return {"fixture": name, "expected": str(expected), "observed": str(observed), "status": "PASS" if ok else "FAIL"}


def shift_fixtures() -> list[dict[str, Any]]:
    """Padded shifts, their inverse, the common support and preprocessing commutation.

    .. code-block:: python

        rows = shift_fixtures()
    """
    rows = []
    a = np.array([[1, 2], [3, 4]])
    r0, r1 = rep.shift_array(a, 1, 0), rep.shift_array(a, 1, 1)
    rows.append(_row("shift_array: rows by 1 -> [[0,0],[1,2]]; cols by 1 -> [[0,1],[0,3]]",
                     [[[0, 0], [1, 2]], [[0, 1], [0, 3]]], [r0.tolist(), r1.tolist()],
                     r0.tolist() == [[0, 0], [1, 2]] and r1.tolist() == [[0, 1], [0, 3]]))
    u = rep.unshift_array(np.arange(5), 2, 0, -1)
    rows.append(_row("unshift_array([0..4], 2) = [2,3,4,-1,-1]", [2, 3, 4, -1, -1], u.tolist(),
                     u.tolist() == [2, 3, 4, -1, -1]))
    mask = np.ones((6, 6), bool)
    mask[3, 3] = False
    s = rep.common_support(mask, [(2, 0)])
    expected = np.ones((6, 6), bool)
    expected[4:, :] = False
    expected[3, 3] = expected[1, 3] = False
    rows.append(_row("common_support: 6x6 mask, hole (3,3), shift 2 rows -> rows 4-5 and (1,3),(3,3) excluded",
                     int(expected.sum()), int(s.sum()), np.array_equal(s, expected)))
    keep = rep.in_support(np.array([[2.5, 0.4], [3.6, 3.0], [9.0, 0.0]]), s)
    rows.append(_row("in_support: rint(2.5)=2 kept; (3.6,3)->(4,3) out; (9,0) clipped to (5,0) out",
                     [True, False, False], keep.tolist(), keep.tolist() == [True, False, False]))
    rng = np.random.default_rng(7)
    plane = rng.gamma(0.3, 0.01, size=(2, 256, 256)).astype(np.float32)
    x = preprocess(torch.from_numpy(plane))
    fill = preprocess(torch.zeros(1, 1))[..., 0, 0]
    same = 0
    for k, axis in ((0, 0), (1, 0), (5, 1), (8, 0), (16, 1)):
        direct = preprocess(torch.from_numpy(rep.shift_array(plane, k, 1 + axis, 0.0)))
        same += int(torch.equal(direct, rep.shift_tensor(x, k, axis, fill)))
    rows.append(_row("shift_tensor of the preprocessed input = preprocessing of the zero-padded shifted plane "
                     "(bitwise, 5 shifts)", 5, same, same == 5))
    return rows


def token_fixtures() -> list[dict[str, Any]]:
    """Token indices, padded tokens, correspondences, strata, derangements and cells.

    .. code-block:: python

        rows = token_fixtures()
    """
    rows = []
    t = rep.token_index(np.array([[15.4, 15.6], [-0.4, 255.4], [31.49, 16.0]]))
    rows.append(_row("token_index: (15.4,15.6)->1, (-0.4,255.4)->15, (31.49,16)->17", [1, 15, 17], t.tolist(),
                     t.tolist() == [1, 15, 17]))
    n = [int(rep.padded_tokens(k, a).sum()) for k, a in ((0, 0), (5, 0), (16, 1), (17, 0))]
    rows.append(_row("padded_tokens: 0/5/16/17 px -> 0/16/16/32 tokens", [0, 16, 16, 32], n, n == [0, 16, 16, 32]))
    f0, f1 = rep.correspondence("follow", 16, 0), rep.correspondence("follow", 16, 1)
    got = [int(f0[0]), int(f0[240]), int(f1[0]), int(f1[15])]
    rows.append(_row("correspondence follow 16 px: rows 0->16, 240->-1; cols 0->1, 15->-1", [16, -1, 1, -1], got,
                     got == [16, -1, 1, -1]))
    valid = np.ones(256, bool)
    valid[255] = False
    code = rep.token_strata(np.array([[0.0, 0.0], [0.0, 20.0], [3.0, 2.0]]),
                            np.array(["evidence", "low_evidence", "mixed"]), valid)
    got = [int(code[0]), int(code[1]), int(code[2]), int(code[255]), int((code == 0).sum())]
    rows.append(_row("token_strata: token 0 evidence (2), token 1 reference (1), token 255 invalid, 253 background",
                     [2, 1, 0, -1, 253], got, got == [2, 1, 0, -1, 253]))
    sigma = rep.derangement(256, np.random.default_rng(3))
    again = rep.derangement(256, np.random.default_rng(3))
    ok = np.array_equal(np.sort(sigma), np.arange(256)) and not np.any(sigma == np.arange(256)) \
        and np.array_equal(sigma, again)
    rows.append(_row("derangement: a permutation without fixed points, reproducible", True, ok, ok))
    cell = rep.cell_members(np.array([1, 1, 2, 2]), np.array([0, 0, 0, 0]))
    try:
        rep.cell_members(np.array([1, 1, 2]), np.array([0, 0, 0]))
        raised = False
    except ValueError:
        raised = True
    rows.append(_row("cell_members: [[1],[0],[3],[2]]; unequal cells raise", [[1], [0], [3], [2]], cell.tolist(),
                     cell.tolist() == [[1], [0], [3], [2]] and raised))
    return rows


def pair_fixtures() -> list[dict[str, Any]]:
    """Pair statistics and frame aggregates on two hand-built frames of unit tokens at known angles.

    Frame 0 has token ``p`` at angle ``theta_p``; frame 1 is frame 0 turned by 90 degrees. The target equals the query,
    so frame 0's donor and cell-mate (frame 1) is orthogonal at every token.

    .. code-block:: python

        rows = pair_fixtures()
    """
    rows = []
    theta = np.linspace(0.05, 1.45, 256)
    f0 = np.stack([np.cos(theta), np.sin(theta)])
    f1 = np.stack([np.cos(theta + np.pi / 2), np.sin(theta + np.pi / 2)])
    q = torch.tensor(np.stack([f0, f1]).reshape(2, 2, 16, 16), dtype=torch.float32)
    valid_t = np.ones((2, 256), bool)
    valid_t[0, 5] = False
    sigma = rep.derangement(256, np.random.default_rng(1))
    blank = torch.ones(2, 16, 16)
    means = torch.zeros(2, 2, 16, 16)
    means[:, 0] = 1.0
    s = rep.pair_stats(q, q, rep.correspondence("same"), np.ones((2, 256), bool), valid_t, np.array([1, 0]),
                       np.array([[1], [0]]), sigma, blank, means, chunk=1)
    ok_valid = s["valid"][0, 5] == 0 and np.isnan(s["s_match"][0, 5]) and s["valid"].sum() == 511
    keep = np.arange(256) != 5
    checks = {
        "s_match = 1": np.allclose(s["s_match"][0, keep], 1, atol=TOL),
        "s_donor = 0": np.allclose(s["s_donor"][:, keep], 0, atol=TOL),
        "s_cellmax = 0": np.allclose(s["s_cellmax"][:, keep], 0, atol=TOL),
        "s_blank = (cos+sin)/sqrt2": np.allclose(s["s_blank"][0, keep],
                                                 ((np.cos(theta) + np.sin(theta)) / math.sqrt(2))[keep], atol=TOL),
        "s_mean = cos theta (frame 0), -sin theta (frame 1)": np.allclose(s["s_mean"][0, keep], np.cos(theta)[keep],
                                                                          atol=TOL)
        and np.allclose(s["s_mean"][1], -np.sin(theta), atol=TOL),
        "content_margin = 1 - cos theta (frame 0), 1 (frame 1)":
            np.allclose(s["content_margin"][0, keep], (1 - np.cos(theta))[keep], atol=TOL)
            and np.allclose(s["content_margin"][1], 1, atol=TOL),
        "xfam = margin_pos = top1 = 1": all(np.all(s[k][np.isfinite(s[k])] == 1) for k in ("xfam", "margin_pos",
                                                                                            "top1")),
        "s_shuffle = cos(theta_p - theta_sigma(p)) where sigma(p) valid":
            np.allclose(s["s_shuffle"][0][keep & (sigma != 5)],
                        np.cos(theta - theta[sigma])[keep & (sigma != 5)], atol=TOL)
            and np.isnan(s["s_shuffle"][0][sigma == 5]).all(),
    }
    rows.append(_row("pair_stats: token 5 of frame 0 invalid in the target (511 valid pairs)", True, bool(ok_valid),
                     bool(ok_valid)))
    for name, ok in checks.items():
        rows.append(_row(f"pair_stats: {name}", True, bool(ok), bool(ok)))
    strata = np.zeros((2, 256), np.int8)
    strata[:, 0] = rep.STRATUM_CODE["evidence"]
    strata[:, 1] = rep.STRATUM_CODE["reference"]
    strata[1, 2] = -1
    agg = rep.frame_aggregates(s, strata)
    got = agg["n_tokens"].tolist()
    expected_mean = float(np.mean((1 - np.cos(theta))[keep]))
    ok = got == [[255, 1, 1, 253], [255, 1, 1, 253]] and abs(agg["content_margin"][0, 0] - expected_mean) < TOL \
        and abs(agg["content_margin"][0, 1] - (1 - math.cos(theta[0]))) < TOL
    rows.append(_row("frame_aggregates: token counts per stratum and the frame-0 mean margin", got, ok, ok))
    # Translation: a target equal to the query moved by one token row; 'follow' recovers s_match = 1.
    t = torch.zeros_like(q)
    t[:, :, 1:, :] = q[:, :, :-1, :]
    t[:, 0, 0, :] = 1.0
    vt = ~np.broadcast_to(rep.padded_tokens(16, 0), (2, 256))
    s = rep.pair_stats(q, t, rep.correspondence("follow", 16, 0), np.ones((2, 256), bool), vt, np.array([1, 0]),
                       np.array([[1], [0]]), sigma, blank, means)
    ok = np.allclose(s["s_match"][np.isfinite(s["s_match"])], 1, atol=TOL) and int(s["valid"].sum()) == 2 * 240
    rows.append(_row("pair_stats follow 16 px: s_match = 1 on 2 x 240 tokens", 480, int(s["valid"].sum()), ok))
    return rows


def stats_fixtures() -> list[dict[str, Any]]:
    """Effective rank, local variance, spatial nearest neighbours and Gram drift on four hand-placed tokens.

    .. code-block:: python

        rows = stats_fixtures()
    """
    rows = []
    z = torch.zeros(1, 4, 16, 16)
    z[0, 0, 0, 0], z[0, 0, 0, 1], z[0, 1, 1, 0], z[0, 1, 1, 1] = 1.0, -1.0, 1.0, -1.0
    valid = np.zeros((1, 256), bool)
    valid[0, [0, 1, 16, 17]] = True
    s = rep.token_stats(z, valid, z * 3.0)
    ok = abs(s["effective_rank"][0] - 2.0) < TOL and abs(s["local_variance"][0] - 1.0) < TOL \
        and s["nn_spatial"][0] == 1.0 and abs(s["gram_drift"][0]) < TOL
    rows.append(_row("token_stats: +/-e1, +/-e2 in a 2x2 block -> rank 2, variance 1, nn spatial 1, drift 0 vs 3z",
                     [2, 1, 1, 0], [round(float(s[k][0]), 6) for k in ("effective_rank", "local_variance",
                                                                        "nn_spatial", "gram_drift")], ok))
    z1 = torch.zeros(1, 4, 16, 16)
    z1[0, 0, 0, 0], z1[0, 0, 0, 1] = 1.0, -1.0
    valid1 = np.zeros((1, 256), bool)
    valid1[0, [0, 1]] = True
    r = rep.token_stats(z1, valid1, None)["effective_rank"][0]
    rows.append(_row("token_stats: two opposite tokens -> effective rank 1", 1.0, r, abs(r - 1.0) < TOL))
    return rows


def offset_fixtures() -> list[dict[str, Any]]:
    """Offsets, boundary offsets, top offsets, displacement classes and map correlations.

    .. code-block:: python

        rows = offset_fixtures()
    """
    rows = []
    o = rep.offset_ids(np.array([[17, 35], [15, 0]]))
    rows.append(_row("offset_ids: (17,35)->19, (15,0)->240", [19, 240], o.tolist(), o.tolist() == [19, 240]))
    b = int(rep.boundary_offsets().sum())
    rows.append(_row("boundary_offsets: 256 - 14 x 14 = 60", 60, b, b == 60))
    top = rep.top_offsets(np.array([5, 5, 1, 7]), 2)
    rows.append(_row("top_offsets: counts [5,5,1,7], k=2 -> [0, 3] (tie to the smaller ID)", [0, 3], top.tolist(),
                     top.tolist() == [0, 3]))
    d = rep.displacement(np.array([[10, 10], [50, 50], [100, 100]]), np.array([[18, 10], [50, 50.5]]), 8, 0, 1.0)
    got = [d["traced"], d["follows"], d["stays"], d["other"]]
    rows.append(_row("displacement 8 px rows: one follows, one stays, one other", [3, 1, 1, 1], got, got == [3, 1, 1, 1]))
    rng = np.random.default_rng(11)
    h0 = rng.random((256, 256))
    support = rep.common_support(np.ones((256, 256), bool), [(5, 1)])
    follow, stay = rep.map_correlations(h0, rep.shift_array(h0, 5, 1, 0.0), support, 5, 1)
    rows.append(_row("map_correlations: a map that follows a 5 px shift -> follow 1, stay < 0.1", "1, <0.1",
                     f"{follow:.6f}, {stay:.4f}", abs(follow - 1) < TOL and abs(stay) < 0.1))
    return rows


def window_fixtures() -> list[dict[str, Any]]:
    """The log window inverse and its agreement with the project's ``views.log_window``.

    .. code-block:: python

        rows = window_fixtures()
    """
    from dinoexplora_pilot.views import CEILING, IMAGENET_MEAN, IMAGENET_STD, OFFSET

    intensity = np.array([0.0, 1e-6, 1e-3, 0.5, 1.9])
    w = log_window(torch.tensor(intensity, dtype=torch.float64)).numpy()
    back = rep.linear_of(w, OFFSET, CEILING)
    ok = np.allclose(back, intensity, rtol=1e-9, atol=1e-15)
    rows = [_row("linear_of(log_window(I)) = I below the ceiling (float64)", intensity.tolist(), back.tolist(), ok)]
    x = preprocess(torch.tensor(intensity, dtype=torch.float32)[None])
    wc = rep.window_of(x[0].numpy(), IMAGENET_MEAN[0], IMAGENET_STD[0])
    ok = np.allclose(wc, w, atol=1e-6)
    rows.append(_row("window_of(preprocess(I)) = log window within 1e-6 (float32 input)", w.round(6).tolist(),
                     wc.round(6).tolist(), ok))
    top = rep.linear_of(np.array([1.0]), OFFSET, CEILING)[0]
    rows.append(_row("linear_of(1) = ceiling L", CEILING, top, abs(top - CEILING) < 1e-12))
    return rows


def run_stage02b_fixtures() -> pd.DataFrame:
    """Every Stage 2B fixture as a table (``fixture``, ``expected``, ``observed``, ``status``).

    .. code-block:: python

        run_stage02b_fixtures().query("status != 'PASS'")
    """
    rows = shift_fixtures() + token_fixtures() + pair_fixtures() + stats_fixtures() + offset_fixtures() \
        + window_fixtures()
    return pd.DataFrame(rows)
