"""Step 18. Crystal structure of each analysed crystal, where it can be found: ``outputs/crystals.csv``.

The diffraction files carry no structure metadata. The simulation dataset stores it beside each crystal's files, in
``<crystal folder>/simulation_dataframe.pkl`` (Materials Project ID, formula, space group, crystal system), but the
archives analysed here were packed without those files. This script collects what is available:

1. ``metadata/catalog_structures.md``: a table of the catalog phase of each crystal (Materials Project ID, formula,
   crystal system, space group, point group), made from the Stage 1 specimen table of the DINOexploraNewDataset
   pipeline and joined by folder UUID.
2. ``simulation_dataframe.pkl`` of the crystal, searched under ``metadata/`` in this folder, the data folder, and any
   folder given with ``--roots``.
3. A row for the crystal in the tracked text of the DINOexploraNewDataset repository (crystal system, Materials
   Project ID and formula; no space group).

The first source that has the crystal is used. Every other source that has it must agree on the fields it gives, or
the script stops. Crystals found nowhere are written with empty fields. The table is read by ``17_umap_interactive.py`` (colourings
and hover text) and ``06_report.py`` (appendix). A pickle runs code when loaded: only point this at dataset folders.

    .venv/bin/python scripts/18_crystals.py
"""

import argparse
import csv
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/opt/dlami/nvme/unrotated_h5_000001-000100")
REPO = Path("/mnt/data/DINOexploraNewDataset")
# Other copies of the same simulation dataset on this machine that kept their metadata files.
ROOTS = (ROOT / "metadata", DATA, Path("/mnt/data/DINOV3/dinov3/dummy_data/selected_folders"),
         Path("/mnt/data/sim_diffraction_gdrive"))
OUT = ROOT / "outputs" / "crystals.csv"
TABLE = ROOT / "metadata" / "catalog_structures.md"
FIELDS = ("number", "uuid", "formula", "mat_id", "crystal_system", "space_group_number", "space_group_symbol", "point_group",
          "lattice", "note", "source")
SHARED = ("formula", "mat_id", "crystal_system", "space_group_number", "space_group_symbol")
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SYSTEMS = ("cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic")
CUBIC = {"P": "cubic P (simple cubic)", "I": "cubic I (bcc lattice)", "F": "cubic F (fcc lattice)"}


def lattice_of(system: str, symbol: str) -> str:
    """Crystal system with the centering letter of the space group: the Bravais lattice, in the setting of the symbol."""
    if not system or not symbol:
        return ""
    letter = symbol.strip()[0]
    if system == "cubic":
        return CUBIC.get(letter, f"cubic {letter}")
    if system == "trigonal":
        return "trigonal R (rhombohedral)" if letter == "R" else "trigonal P (hexagonal lattice)"
    return f"{system} {letter}"


def from_table() -> dict:
    """Rows of ``metadata/catalog_structures.md`` by folder UUID. A cell with two assignments, written
    ``catalog / corrected``, keeps the catalog one and records the other in ``note``."""
    out = {}
    if not TABLE.exists():
        return out
    group = re.compile(r"(\S+) \((\d+)\)")
    for line in TABLE.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 8 or not cells[0].isdigit():
            continue
        _, uuid, _, mat_id, formula, system, space_group, point_group = cells
        systems = [x.split(" (")[0].strip() for x in system.split(" / ")]
        groups = [group.fullmatch(x.strip().translate(SUBSCRIPTS)) for x in space_group.split(" / ")]
        points = [x.strip() for x in point_group.split(" / ")]
        if not (len(systems) == len(groups) == len(points)) or not all(groups) or systems[0] not in SYSTEMS:
            raise ValueError(f"{TABLE}: cannot read the row of {uuid}")
        note = ""
        if len(systems) == 2:
            note = f"corrected-structure manifest: {systems[1]}, {groups[1].group(1)} ({groups[1].group(2)}), point group {points[1]}"
        out[uuid.strip("`")] = {
            "formula": formula.translate(SUBSCRIPTS), "mat_id": mat_id, "crystal_system": systems[0],
            "space_group_number": int(groups[0].group(2)), "space_group_symbol": groups[0].group(1), "point_group": points[0],
            "lattice": lattice_of(systems[0], groups[0].group(1)), "note": note, "source": "catalog table"}
    return out


def from_pkl(path: Path) -> dict:
    import pandas as pd
    frame = pd.read_pickle(path)
    keys = ["pretty_formula", "mat_id", "space_group_system", "space_group_number", "space_group_symbol"]
    if any(frame[k].nunique() != 1 for k in keys):
        raise ValueError(f"{path}: rows disagree on the structure")
    row = frame.iloc[0]
    system, symbol = str(row["space_group_system"]), str(row["space_group_symbol"])
    return {"formula": str(row["pretty_formula"]), "mat_id": str(row["mat_id"]), "crystal_system": system,
            "space_group_number": int(row["space_group_number"]), "space_group_symbol": symbol,
            "lattice": lattice_of(system, symbol), "source": "simulation_dataframe.pkl"}


def from_repo(uuid: str) -> dict | None:
    """A catalog row in the repository's tracked text: ``<system> fam-... <uuid> mp-... <formula>``."""
    if not (REPO / ".git").exists():
        return None
    lines = subprocess.run(["git", "-C", str(REPO), "grep", "-h", "-I", "-F", uuid, "origin/main", "--", "*.txt", "*.md"],
                           capture_output=True, text=True).stdout.splitlines()
    pattern = re.compile(rf"\b({'|'.join(SYSTEMS)})\s+fam-\w+\s+{re.escape(uuid)}\s+(mp-\d+)\s+(\S+)")
    found = {m.groups() for m in map(pattern.search, lines) if m}
    if len(found) != 1:
        return None
    system, mat_id, formula = found.pop()
    return {"formula": formula, "mat_id": mat_id, "crystal_system": system, "space_group_number": "",
            "space_group_symbol": "", "lattice": "", "source": "repository text"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="*", default=[], help="more folders that hold <uuid>/simulation_dataframe.pkl")
    args = parser.parse_args()
    roots = [Path(r) for r in args.roots] + list(ROOTS)
    specimens = [str(s) for s in np.load(ROOT / "outputs" / "labels.npz")["specimens"]]
    table = from_table()
    rows = []
    for i, uuid in enumerate(specimens):
        row = dict.fromkeys(FIELDS, "") | {"number": i, "uuid": uuid}
        pkl = next((r / uuid / "simulation_dataframe.pkl" for r in roots if (r / uuid / "simulation_dataframe.pkl").exists()), None)
        found = [f for f in (table.get(uuid), from_pkl(pkl) if pkl else None, from_repo(uuid)) if f]
        if found:
            first = found[0]
            for other in found[1:]:
                differ = [k for k in SHARED if str(other[k]) and str(other[k]) != str(first[k])]
                if differ:
                    raise SystemExit(f"crystal {i} ({uuid}): {first['source']} and {other['source']} disagree on {differ}: "
                                     f"{[first[k] for k in differ]} against {[other[k] for k in differ]}")
            agree = [f["source"] for f in found[1:]]
            row |= first | {"source": first["source"] + (f"; agrees with {', '.join(agree)}" if agree else "")}
        rows.append(row)
    with open(OUT, "w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    known = [r for r in rows if r["crystal_system"]]
    print(f"wrote {OUT}: crystal system known for {len(known)} of {len(rows)}, "
          f"space group for {sum(1 for r in rows if r['space_group_symbol'])}")
    for r in known:
        print(f"  {r['number']:>2} {r['uuid'][:8]} {r['formula']:<14} {r['crystal_system']:<12} "
              f"{r['space_group_symbol'] or '-':<8} {r['mat_id']:<11} {r['lattice']:<30} {r['source']}"
              + (f"  [{r['note']}]" if r["note"] else ""))


if __name__ == "__main__":
    main()
