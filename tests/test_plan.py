"""Stage 1 plan: leakage families, split selection, panels and budget arithmetic on synthetic catalogs."""

import pandas as pd
import pytest

from dinoexplora_pilot.__main__ import main
from dinoexplora_pilot.plan import (
    PROMPT_REFERENCE,
    frame_table,
    generation_costs,
    leakage_families,
    leakage_intersections,
    reduced_composition,
    select_panels,
    select_split,
    training_budget,
)

KEYS = ["pretty_formula", "mat_id", "xyz_sha256", "composition"]
BANDS = {"20-80": [20, 80], "100-300": [100, 300], "320-500": [320, 500]}
DEPTHS = list(range(20, 501, 20))
BUDGET = {
    "arms": ["pretrained", "poisson_only", "physical_fixed"], "ssl_seeds": [0, 1], "stress_regime": False,
    "ssl": {"cycles": 2, "epochs_per_cycle": 5, "effective_batch": 32, "microbatch": 32, "accumulation": 1,
            "tail": "include"},
    "probe": {"epochs": 5, "effective_batch": 64, "microbatch": 64, "accumulation": 1, "tail": "include"},
}


def _specimens(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    """Synthetic specimens from (uuid, formula, mat_id, xyz digest, crystal system); all eligible."""
    spec = pd.DataFrame(rows, columns=["uuid", "pretty_formula", "mat_id", "xyz_sha256", "space_group_system"])
    return spec.assign(composition=spec["pretty_formula"], eligible=True,
                       **{f"sim_id_a{a}": spec["uuid"] + f"-sim{a}" for a in (1, 2, 4)})


def _catalog() -> pd.DataFrame:
    """Two systems with six singleton families each, a two-member training family and a dev/QA family."""
    rows = [(f"{s}{i}", f"F{s}{i}", f"mp-{s}{i}", f"x{s}{i}", system)
            for s, system in (("c", "cubic"), ("t", "triclinic")) for i in range(6)]
    rows += [("train-1", "Tr", "mp-tr", "xtr", "cubic"), ("train-alias", "Tr2", "mp-tr", "xtr", "cubic"),
             ("dev-1", "Dv", "mp-dv", "xdv", "triclinic")]
    return _specimens(rows)


def _cohort(**overrides: int) -> dict:
    return {"split_seed": 0, "family_keys": KEYS, "systems": ["cubic", "triclinic"],
            "validation_groups_per_system": 1, "test_groups_per_system": 2} | overrides


def test_reduced_composition_divides_by_common_factor() -> None:
    assert reduced_composition([12, 27, 27, 8, 8, 8, 8]) == reduced_composition([12] * 2 + [27] * 4 + [8] * 8)
    assert reduced_composition([12, 27, 27, 8, 8, 8, 8]) == "8:4;12:1;27:2"


def test_families_join_transitively_across_keys() -> None:
    spec = _specimens([("a", "AB", "mp-1", "x1", "cubic"), ("b", "AB", "mp-2", "x2", "cubic"),
                       ("c", "CD", "mp-2", "x3", "cubic"), ("d", "EF", "mp-4", "x4", "cubic"),
                       ("e", "GH", "mp-5", "x5", "cubic"), ("f", "IJ", "mp-6", "x5", "cubic")])
    family = dict(zip(spec["uuid"], leakage_families(spec, KEYS)))
    assert family["a"] == family["b"] == family["c"]
    assert family["e"] == family["f"]
    assert len({family["a"], family["d"], family["e"]}) == 3


def test_split_keeps_families_whole_and_dev_qa_out_of_test() -> None:
    spec, strata = select_split(_catalog(), ["train-1"], {"dev-1": "QA"}, _cohort())
    by_uuid = spec.set_index("uuid")
    # The alias shares mat_id and structure with the training specimen: same family, train, but not selected.
    assert by_uuid.at["train-alias", "split"] == "train" and not by_uuid.at["train-alias", "selected"]
    assert by_uuid.at["dev-1", "split"] != "test"
    assert leakage_intersections(spec, KEYS)["shared"].sum() == 0
    assert strata[["validation_selected", "test_selected"]].to_numpy().tolist() == [[1, 2], [1, 2]]
    selected = spec[spec["selected"]]
    assert selected.groupby("split").size().to_dict() == {"test": 4, "train": 1, "validation": 2}


def test_selection_does_not_depend_on_row_order() -> None:
    catalog = _catalog()
    first, _ = select_split(catalog, ["train-1"], {"dev-1": "QA"}, _cohort())
    second, _ = select_split(catalog.sample(frac=1, random_state=3), ["train-1"], {"dev-1": "QA"}, _cohort())
    columns = ["uuid", "family_id", "split", "selected"]
    pd.testing.assert_frame_equal(first[columns].sort_values("uuid").reset_index(drop=True),
                                  second[columns].sort_values("uuid").reset_index(drop=True))


def test_short_stratum_is_reported() -> None:
    catalog = _catalog()
    catalog = catalog[~catalog["uuid"].isin(["t2", "t3", "t4", "t5"])]
    _, strata = select_split(catalog, ["train-1"], {"dev-1": "QA"}, _cohort())
    triclinic = strata.set_index("system").loc["triclinic"]
    # Two non-QA families fill test first; the dev/QA family is still allowed in validation.
    assert (triclinic["test_selected"], triclinic["validation_selected"]) == (2, 1)
    _, strata = select_split(catalog[catalog["uuid"] != "dev-1"], ["train-1"], {}, _cohort())
    triclinic = strata.set_index("system").loc["triclinic"]
    assert (triclinic["test_selected"], triclinic["validation_missing"]) == (2, 1)


def test_one_panel_frame_per_populated_stratum() -> None:
    spec, _ = select_split(_catalog(), ["train-1"], {"dev-1": "QA"}, _cohort())
    frames = frame_table(spec[spec["selected"]], [1, 2, 4], DEPTHS, BANDS)
    assert len(frames) == 7 * 3 * 25 and frames["frame_id"].is_unique
    # Remove the thick band at 4 mrad from validation: that stratum is reported empty.
    frames = frames[~((frames["split"] == "validation") & (frames["alpha_mrad"] == 4)
                      & (frames["depth_band"] == "320-500"))]
    panels = select_panels(frames, [1, 2, 4], BANDS, seed=0)
    assert len(panels) == 3 * 3 * 3
    empty = panels[~panels["populated"]]
    assert empty[["split", "alpha_mrad", "depth_band"]].values.tolist() == [["validation", 4, "320-500"]]
    chosen = panels[panels["populated"]].merge(frames, on="frame_id", suffixes=("", "_frame"))
    assert (chosen["split"] == chosen["split_frame"]).all() and (chosen["alpha_mrad"] == chosen["alpha_mrad_frame"]).all()
    assert (chosen["depth_band"] == chosen["depth_band_frame"]).all()
    assert panels.equals(select_panels(frames.sample(frac=1, random_state=1), [1, 2, 4], BANDS, seed=0))


def test_budget_matches_the_prompt_for_the_declared_cohort() -> None:
    clock = training_budget(PROMPT_REFERENCE["frames"], BUDGET)
    assert clock["ssl_updates_per_epoch"] == 50 and clock["ssl_tail"] == 7
    assert clock["ssl_milestones"] == [{"epoch": 5, "update": 250}, {"epoch": 10, "update": 500}]
    assert (clock["head_updates_per_epoch"], clock["head_tail"], clock["head_updates_per_fit"]) == (25, 39, 125)
    assert (clock["head_fits"], clock["head_updates_total"]) == (9, 1125)
    assert clock["frame_evaluations"] == 9 * 525 + 5 * 1050 == 9975


def test_generation_counts_for_the_declared_cohort() -> None:
    timing = {"potential_mean_s": 3.0, "potential_p90_s": 4.0, "stack_mean_s": 1.0, "stack_p90_s": 1.5}
    smoke = {"specimens": 2, "alphas_mrad": [2], "potentials_per_specimen": 4, "stacks_per_specimen_alpha": 5}
    quartets = pd.DataFrame({"uuid": ["u"] * 2, "slot": ["0", "audit"], "bytes": [10, 10]})
    _, totals = generation_costs({"validation": 7, "test": 14}, 3, 25, 19_933_336, timing, smoke, quartets)
    assert (totals["new_potentials"], totals["new_stacks"]) == (21, 63)
    assert totals["new_bytes"] == (63 + 10) * 19_933_336
    assert totals["gpu_hours_mean"] == pytest.approx((21 * 3.0 + 63 * 1.0 + 8 * 3.0 + 10 * 1.0) / 3600)


def test_cli_lists_the_plan_action(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["plan", "--help"])
    assert exit_info.value.code == 0 and "--config" in capsys.readouterr().out
