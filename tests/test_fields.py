"""Archive sampler port: stream seeds, field moments, controls and digests."""

import numpy as np
import pytest

from dinoexplora_pilot.fields import displacements, field_digest, field_statistics, group_normals, stream_seed

THB6 = "f248f1b7-8c86-494a-95d6-7f4b0379156a"


def test_stream_seed_matches_the_archive_sidecar() -> None:
    # rho_grid_v1 sidecar of ThB6 (draw 0, rho 0.95): identity.sampler.stream_seeds.
    assert f"{stream_seed(20261129, THB6, 0, 'shared'):064x}" == (
        "f25df0cb76b3bb2c7676734dde50d9b0355d8eed51d73e278d5a73fb8ea39c22")
    assert f"{stream_seed(20261129, THB6, 0, 'slot-3'):064x}" == (
        "e63c215a9e17deabf7d58e6aa542f68f071e5fde7a19a75926b86f71edee799a")


@pytest.mark.parametrize("rho", [0.0, 0.95, 1.0])
def test_moments_pass_at_the_drawn_rho(rho: float) -> None:
    sigmas = np.full(30000, 0.078)
    sigmas[::7] = 0.055
    normals = group_normals(1, "toy", 0, len(sigmas))
    rows = field_statistics(sigmas, rho, displacements(sigmas, rho, normals))
    assert len(rows) == 4 * 3 + 6 * 3 + 6
    assert all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]


def test_moments_fail_for_a_mismatched_rho() -> None:
    sigmas = np.full(30000, 0.078)
    normals = group_normals(1, "toy", 0, len(sigmas))
    rows = field_statistics(sigmas, 0.95, displacements(sigmas, 0.5, normals))
    failed = {r["statistic"] for r in rows if not r["passed"]}
    assert failed == {"correlation", "difference RMS (A)"}


def test_rho_one_gives_identical_fields_and_bad_rho_is_refused() -> None:
    sigmas = np.full(10, 0.078)
    normals = group_normals(1, "toy", 0, 10)
    fields = displacements(sigmas, 1.0, normals)
    assert all(np.array_equal(fields[0], f) for f in fields[1:])
    with pytest.raises(ValueError, match="rho"):
        displacements(sigmas, 1.5, normals)


def test_field_digest_tracks_positions() -> None:
    from ase import Atoms

    atoms = Atoms("Si2", positions=[[0, 0, 0], [1, 1, 1]], cell=[5, 5, 5])
    moved = atoms.copy()
    moved.positions[1, 2] += 1e-12
    assert field_digest(atoms) == field_digest(atoms.copy()) != field_digest(moved)
