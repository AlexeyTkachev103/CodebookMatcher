"""Write fictional manufacturing workbooks for either version of the app."""

from argparse import ArgumentParser
from pathlib import Path

from openpyxl import Workbook


DEMO = {
    "classificator.xlsx": (
        ("category", "describing", "note"),
        ("M01", "Conveyor belt misalignment", "Tracking rollers"),
        ("M02", "Compressed air leak", "Pneumatic fittings"),
        ("Q01", "Inspection gauge calibration overdue", "Metrology"),
        ("Q02", "Batch traceability label missing", "Lot identification"),
        ("P01", "Outdated work instruction at assembly station", "Document revision"),
    ),
    "expert.xlsx": (
        ("code", "description"),
        ("M01", "Belt drifts toward the guard on conveyor four"),
        ("M02", "Air escaping at the pneumatic coupling"),
        ("Q01", "Micrometer calibration sticker expired"),
        ("Q02", "Unmarked tote cannot be traced to its lot"),
        ("P01", "Operator using an obsolete torque sheet"),
    ),
    "input.xlsx": (
        ("description",),
        ("Conveyor belt misalignment",),
        ("Air escaping at pneumatic coupling",),
        ("Micrometer calibration sticker overdue",),
        ("Batch label missing on the tote",),
        ("Outdated work instruction left at the assembly station",),
    ),
}
DEMO["expected.xlsx"] = (
    ("code", "description"),
    *zip((row[0] for row in DEMO["classificator.xlsx"][1:]), (row[0] for row in DEMO["input.xlsx"][1:]), strict=True),
)


def make_demo(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in DEMO.items():
        path = directory / name
        with path.open("xb") as output:
            workbook = Workbook()
            for row in rows:
                workbook.active.append(row)
            workbook.save(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo-workbooks"))
    args = parser.parse_args()
    if any((args.output_dir / name).exists() for name in DEMO):
        parser.error("Demo files already exist; choose a new --output-dir")
    make_demo(args.output_dir)
    print(f"Wrote fictional workbooks to {args.output_dir}")
