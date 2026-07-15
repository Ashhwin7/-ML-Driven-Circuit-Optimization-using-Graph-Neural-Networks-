"""
Generate synthetic ISPD-style DEF files for pipeline testing.

Creates 15 circuit designs in data_raw/<design_name>/<design_name>.def
Each design has realistic:
  - DIEAREA bounding box
  - COMPONENTS section with placed cells
  - NETS section with multi-pin connections

This replaces actual ISPD benchmarks for local testing.
Run once before executing the full pipeline.
"""

import os
import random
import math

random.seed(42)

DESIGNS = [
    ("ispd_superblue1",  150, 80),
    ("ispd_superblue2",  200, 120),
    ("ispd_superblue3",  300, 60),
    ("ispd_adaptec1",    180, 100),
    ("ispd_adaptec2",    220, 90),
    ("ispd_adaptec3",    260, 110),
    ("ispd_adaptec4",    190, 75),
    ("ispd_bigblue1",    350, 130),
    ("ispd_bigblue2",    280, 95),
    ("ispd_bigblue3",    240, 85),
    ("ispd_newblue1",    160, 70),
    ("ispd_newblue2",    320, 140),
    ("ispd_newblue3",    210, 105),
    ("ispd_ibm01",       120, 50),
    ("ispd_ibm02",       170, 88),
]

CELL_TYPES = [
    "INV_X1", "INV_X2", "NAND2_X1", "NAND3_X1", "NOR2_X1", "NOR3_X1",
    "AND2_X1", "OR2_X1", "XOR2_X1", "DFF_X1", "DFF_X2", "BUF_X1",
    "BUF_X4", "MUX2_X1", "AOI21_X1", "OAI21_X1", "FA_X1", "HA_X1",
    "MACRO_A", "MACRO_B",
]

ORIENTS = ["N", "S", "E", "W", "FN", "FS", "FE", "FW"]


def make_def(design_name: str, n_comps: int, n_nets: int) -> str:
    """Generate a well-formed DEF file string."""
    # Die dimensions (in DEF database units, ~1 unit = 1 nm)
    die_w = random.randint(800_000, 3_000_000)
    die_h = random.randint(600_000, 2_000_000)

    lines = [
        f"VERSION 5.8 ;",
        f"DIVIDERCHAR \"/\" ;",
        f"BUSBITCHARS \"[]\" ;",
        f"DESIGN {design_name} ;",
        f"UNITS DISTANCE MICRONS 1000 ;",
        f"DIEAREA ( 0 0 ) ( {die_w} {die_h} ) ;",
        "",
        f"COMPONENTS {n_comps} ;",
    ]

    comp_names = [f"U{i}" for i in range(n_comps)]
    comp_positions = {}

    for name in comp_names:
        cell   = random.choice(CELL_TYPES)
        orient = random.choice(ORIENTS)
        x      = random.randint(0, die_w - 1)
        y      = random.randint(0, die_h - 1)
        comp_positions[name] = (x, y)

        status = random.choice(["PLACED", "FIXED"])
        lines.append(f"  - {name} {cell} + {status} ( {x} {y} ) {orient} ;")

    lines += ["END COMPONENTS", ""]

    # Generate nets — random multi-pin connections
    lines.append(f"NETS {n_nets} ;")
    for ni in range(n_nets):
        # Each net connects 2–8 random components
        fanout = random.randint(2, min(8, n_comps))
        members = random.sample(comp_names, fanout)

        pin_names = [f"pin{p}" for p in range(fanout)]
        conn_str  = " ".join(f"( {m} {p} )" for m, p in zip(members, pin_names))
        lines.append(f"  - net{ni} {conn_str} ;")

    lines += ["END NETS", "", "END DESIGN"]
    return "\n".join(lines)


if __name__ == "__main__":
    out_root = "data_raw"
    os.makedirs(out_root, exist_ok=True)

    for design_name, n_comps, n_nets in DESIGNS:
        folder = os.path.join(out_root, design_name)
        os.makedirs(folder, exist_ok=True)

        def_content = make_def(design_name, n_comps, n_nets)
        def_path    = os.path.join(folder, f"{design_name}.def")

        with open(def_path, "w") as f:
            f.write(def_content)

        print(f"  ✅ {design_name:25s} — {n_comps} comps, {n_nets} nets → {def_path}")

    print(f"\n✅ Created {len(DESIGNS)} synthetic DEF files in {out_root}/")