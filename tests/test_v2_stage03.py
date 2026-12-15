"""V2 Stage 3: genuine orientations, the revised cohort and its diff, write-once files, coverage and cost arithmetic,
and the smoke's distance and survival summaries."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot.v2 import cohort, dataplan, orient, stage03


def cubic_cell(a: float = 5.0) -> orient.UnitCell:
    return orient.UnitCell("toy", np.eye(3) * a, np.zeros((1, 3)), np.array([14]), np.zeros(3), 0)


def test_rotation_to_beam_is_proper_and_maps_direction() -> None:
    for d in ([1.0, 1.0, 0.0], [2.0, -1.0, 3.0], [0.0, 0.0, 1.0], [0.0, 0.0, -2.0]):
        r = orient.rotation_to_beam(np.array(d))
        assert np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)
        assert np.allclose(r @ (np.array(d) / np.linalg.norm(d)), [0, 0, 1])


def test_metric_symmetries_and_equivalent_directions() -> None:
    cubic = orient.metric_symmetries(np.eye(3) * 4.0)
    assert len(cubic) == 48
    ortho = np.diag([3.0, 4.0, 5.0])
    assert len(orient.metric_symmetries(ortho)) == 8
    beam = np.array([0.0, 0.0, 1.0])
    # [1 0 0] of a cubic lattice is the beam direction [0 0 1] under the metric symmetry; [1 1 0] is 45 degrees away.
    assert orient.closest_equivalent_deg((1, 0, 0), beam, np.eye(3) * 4.0, cubic) == pytest.approx(0.0)
    assert orient.closest_equivalent_deg((1, 1, 0), beam, np.eye(3) * 4.0, cubic) == pytest.approx(45.0)
    # Not for an orthorhombic metric: [1 0 0] stays 90 degrees from c.
    assert orient.closest_equivalent_deg((1, 0, 0), beam, ortho, orient.metric_symmetries(ortho)) == pytest.approx(90)


def test_parent_crop_and_zone_orientation_of_a_cubic_cell() -> None:
    cell = cubic_cell()
    positions, z, dropped = orient.crop(cell, cell.lattice)
    assert len(z) == 10 * 10 * 100 and dropped == 0
    assert (positions >= 0).all() and (positions < orient.BOX).all()
    built = orient.build_orientation(cell, (1, 1, 0), parent_atoms=len(z))
    f = built.facts
    assert f["axis_xy_residual"] < 1e-12 and f["column_fraction"] == 1.0
    assert f["repeat_A"] == pytest.approx(5.0 * math.sqrt(2))
    assert f["nn_periodic_min_A"] >= orient.OVERLAP_A
    assert orient.orientation_passed(f)
    # A density outside the tolerance fails the structural acceptance.
    assert not orient.orientation_passed(f | {"atom_ratio_to_parent": 1.2})


def test_xyz_text_format() -> None:
    text = orient.xyz_text(np.array([14, 8]), np.array([[0.0, 1.5, 2.25], [49.9, 0.0, 499.0]]), "comment")
    lines = text.split("\n")
    assert lines[0] == "comment" and lines[1] == "50.000000 50.000000 500.000000" and lines[-1] == "-1"
    assert lines[2] == "14  0.000000  1.500000  2.250000 1.000000 0.078000"


def test_write_once_text(tmp_path) -> None:
    path = tmp_path / "a" / "x.xyz"
    sha = orient.write_once_text(path, "abc\n")
    assert orient.write_once_text(path, "abc\n") == sha
    with pytest.raises(FileExistsError):
        orient.write_once_text(path, "abd\n")
    assert path.read_text() == "abc\n"


def toy_cfg() -> dict:
    return {"cohort": {"systems": ["cubic"], "per_system": {"fresh_test": 1, "fresh_validation": 1,
                                                             "train_expansion": 1}},
            "cohort_v2": {"exclude_from_fresh_17_split": "train"}}


def toy_families() -> pd.DataFrame:
    rows = [("fam-a", "v1_train", "train", False, True, "9", "9"),
            ("fam-b", "", "train", True, True, "1", "5"),     # best holdout rank, but in 17's training split
            ("fam-c", "", "test", True, True, "2", "4"),
            ("fam-d", "", "val", True, True, "3", "3"),
            ("fam-e", "", "train", False, True, "8", "2"),
            ("fam-f", "", "", True, True, "4", "1")]
    t = pd.DataFrame(rows, columns=["family_id", "v1_role", "prior_17_split", "fresh_eligible", "expansion_eligible",
                                    "holdout_rank", "expansion_rank"])
    return t.assign(stratum="cubic", eligible=True, dev_usage="", formulas="X")


def test_revise_roles_excludes_17_training_from_fresh_holdouts_only() -> None:
    cfg = toy_cfg()
    base, _ = cohort.assign_roles(cfg, toy_families())
    assert base.set_index("family_id")["role"].to_dict() == {
        "fam-a": "v1_train", "fam-b": "fresh_test", "fam-c": "fresh_validation", "fam-d": "reserve_fresh",
        "fam-e": "reserve_fresh", "fam-f": "train_expansion"}
    revised, strata = dataplan.revise_roles(cfg, base)
    roles = revised.set_index("family_id")["role"].to_dict()
    # fam-b leaves the holdouts and, by expansion rank, does not reach the expansion here (fam-f ranks first).
    assert roles == {"fam-a": "v1_train", "fam-b": "reserve_fresh", "fam-c": "fresh_test",
                     "fam-d": "fresh_validation", "fam-e": "reserve_fresh", "fam-f": "train_expansion"}
    assert strata["fresh_eligible_base"].iloc[0] == 4 and strata["fresh_eligible"].iloc[0] == 3
    diff = dataplan.role_diff(base, revised).set_index("family_id")
    assert diff.loc["fam-b", "reason"].startswith("excluded from the fresh holdouts")
    assert diff.loc["fam-c", "reason"].startswith("moved between fresh roles")
    assert diff.loc["fam-d", "reason"].startswith("replacement fresh holdout")
    assert not diff.loc["fam-a", "changed"] and not diff.loc["fam-f", "changed"]


def test_excluded_family_may_join_the_training_expansion() -> None:
    cfg = toy_cfg()
    families = toy_families()
    families.loc[families["family_id"] == "fam-b", "expansion_rank"] = "0"   # best expansion rank
    base, _ = cohort.assign_roles(cfg, families)
    revised, _ = dataplan.revise_roles(cfg, base)
    roles = revised.set_index("family_id")["role"]
    assert roles["fam-b"] == "train_expansion" and roles["fam-f"] == "reserve_fresh"
    diff = dataplan.role_diff(base, revised).set_index("family_id")
    assert diff.loc["fam-b", "reason"].endswith("now train_expansion")
    assert diff.loc["fam-f", "reason"].startswith("knock-on: displaced")


def test_registry_links_split_lists() -> None:
    entities = pd.DataFrame([{"entity": "u1", "pretty_formula": "Si", "mat_id": "mp-1", "xyz_sha256": "x",
                              "composition": "14:1", "parent_uuid": "", "aliases": "a;b"},
                             {"entity": "o1", "pretty_formula": "Si", "mat_id": "mp-1", "xyz_sha256": "",
                              "composition": "14:1", "parent_uuid": "u1;u2", "aliases": ""}])
    links = dataplan.registry_links(entities, ["pretty_formula", "parent_uuid", "alias"])
    assert sorted(links[links["entity"] == "o1"]["value"]) == ["Si", "u1", "u2"]
    assert sorted(links[links["key"] == "alias"]["value"]) == ["a", "b"]


def test_recipe_ok() -> None:
    recipe = {"E0": 300, "probeDefocus": 0, "numFP": 1, "sliceThickness": 2, "numSlices": 10,
              "cell_size": [50, 50, 500], "no_pixels": [512, 512], "rotation_type": "unrotated"}
    rows = pd.DataFrame([{**{k: v for k, v in recipe.items() if k != "rotation_type"}, "probeSemiangle": a,
                          "no_pixels": np.array([512, 512])} for a in (1, 2, 4)])
    assert dataplan.recipe_ok(rows, recipe, [1, 2, 4])
    assert not dataplan.recipe_ok(rows.iloc[:2], recipe, [1, 2, 4])
    assert not dataplan.recipe_ok(rows.assign(numSlices=5), recipe, [1, 2, 4])
    assert not dataplan.recipe_ok(pd.DataFrame(), recipe, [1, 2, 4])


def rates() -> dict:
    return {"basis": "test", "potential_s": 2.0, "stack_s": 0.5, "stack_bytes": 2e7, "label_s": 0.2,
            "meas_bytes_per_stack": 256 * 256 * 25 * 4, "structure_s": 1.0, "stack_read_s": None,
            "plane_read_s": None, "job_overhead_h": 0.5, "ssl_step_s": 0.36, "input_s": 0.0025,
            "feature_s_4blocks": 0.0005, "cache_bytes_per_frame_block": 393216.0, "head_update_s": 0.006,
            "scoring_s_per_decode": 0.02, "checkpoint_bytes": 5e8, "snapshot_bytes": 9e7,
            "export_bytes_per_frame": 7e4}


def design() -> dict:
    return {"v1_train": 21, "v1_validation": 7, "train_expansion": 42, "fresh_validation": 14, "fresh_test": 28,
            "orientation_families": 21, "orientation_extra_pools": 41}


def test_generation_costs_arithmetic() -> None:
    costs = dataplan.generation_costs(design(), rates())
    c = costs.set_index(["scope", "item"])
    fields = c.loc[("training_expansion", "fields (quartet): potential + dataPots targets")]
    assert fields["count"] == 42 * 4 and fields["quantity"] == pytest.approx(42 * 4 * 2.0 / 3600)
    stacks = c.loc[("orientation_extra", "propagation stacks incl. write")]
    assert stacks["count"] == 41 * 15
    assert c.loc[("fresh_validation", "stack storage"), "count"] == 14 * 3
    gpu = (costs["unit"] == "GPU-h") & (costs["scope"] != "total")
    total = costs[(costs["scope"] == "total") & (costs["unit"] == "GPU-h")]["quantity"].iloc[0]
    assert total == pytest.approx(costs.loc[gpu, "quantity"].sum())


def test_run_matrix_clock() -> None:
    cfg = {"planning": {"exposures_per_family": 75, "training_families": [21, 63], "horizons": [500, 2000],
                        "objectives": ["global", "global_patch"], "views": ["poisson_only", "physical"],
                        "ssl_seeds": [0, 1], "batch": 32},
           "data_plan": {"readout": {"layers": [2], "fit_updates": 500}, "orientation": {"updates": 500}}}
    m = dataplan.run_matrix(cfg, design(), rates(), 1.3)
    assert len(m) == 2 * 2 * 2 * 2 * 2 + 2
    core = m[m["run"] == "core-f21-p21-u500-global-physical-s0"].iloc[0]
    assert (core["exposures"], core["updates_per_epoch"], core["tail"]) == (1575, 50, 7)
    assert core["reuse"] and core["ssl_gpu_h"] == pytest.approx(500 * 0.36 / 3600)
    o = m[m["experiment"] == "orientation"].iloc[0]
    assert (o["exposures"], o["objective"], o["views"]) == (62 * 75, "global_patch", "physical")
    assert o["ssl_gpu_h"] == pytest.approx(500 * 0.36 * 1.3 / 3600)


def test_coverage_counts() -> None:
    sets = {"q": {"families": 2, "structures": 2, "orientations": 6, "fields_per_pool": 4,
                  "clean_views_per_exposure": 5, "status": "s", "description": "d"},
            "n": {"families": 3, "structures": 3, "orientations": 3, "fields_per_pool": 1,
                  "clean_views_per_exposure": 1, "status": "s", "description": "d"}}
    t = dataplan.coverage(sets, [1, 2, 4], list(range(20, 520, 20)), {"a": [20, 80], "b": [600, 700]}).set_index("set")
    assert (t.loc["q", "exposures"], t.loc["q", "fields"], t.loc["q", "stacks"]) == (6 * 75, 24, 90)
    assert t.loc["q", "realized_views_per_epoch"] == 6 * 75 * 4 and t.loc["n", "clean_views_poisson"] == 0
    assert t.loc["q", "depth_bands"] == "a"


def test_distance_matrices_own_and_rival() -> None:
    gen = torch.Generator().manual_seed(0)
    base = torch.rand(3, 16, generator=gen)
    pixel = torch.stack([base, base + 0.01, base + 0.5, base])               # slot 1 close to its own slot 0
    cls = torch.stack([base, base + 0.01 * torch.randn(3, 16, generator=gen), -base, base])
    patch = cls[:, :, None, :].repeat(1, 1, 4, 1)
    d = stage03.distance_matrices({"pixel": pixel, "cls": cls, "patch": patch}, 1)
    assert np.allclose(np.diag(d["pixel"]), 0.01)
    assert d["cls"].shape == (3, 3) and np.allclose(d["patch"], d["cls"])
    assert (np.diag(d["pixel"]) < np.sort(d["pixel"], axis=1)[:, 1]).all()


def test_survival_summary_bins() -> None:
    peaks = pd.DataFrame({"slot": "1", "role": "defocus_p_B", "nominal_alpha_mrad": 2,
                          "I_G": [1.0, 2.0, 5.0, 9.0], "survived": [False, True, True, True]})
    s = stage03.survival_summary(peaks, [1.5, 6.0]).set_index("strength_bin")
    assert s.loc["weak", "survival"] == 0.0 and s.loc["middle", "peaks"] == 2 and s.loc["strong", "survival"] == 1
