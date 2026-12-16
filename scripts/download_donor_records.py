#!/usr/bin/env python3
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "external_data/raw/donor_tables"
ELSEVIER = "https://ars.els-cdn.com/content/image/1-s2.0-"
TABLES = [
    (
        "Kong",
        ELSEVIER + "S1074761323000122-mmc2.xlsx",
        "edda31d86501602beaa3ce8417e01adec922e019504b3a12ffc4c621dc2725eb",
        "Donors (Patients) - corrected",
        2,
        0,
        7,
    ),
    (
        "Smillie",
        ELSEVIER + "S0092867419307329-mmc1.xlsx",
        "307a38a893cf8c1f3386612b15195d2757a414c8a1d9f42ceb4ed6e60cb54ded",
        "Subject_Metadata",
        2,
        0,
        3,
    ),
    (
        "Fasolino",
        "https://static-content.springer.com/esm/art%3A10.1038%2F"
        "s42255-022-00531-x/MediaObjects/42255_2022_531_MOESM3_ESM.xlsx",
        "afbeb8db7deb43991ae2bf6f7983e525a5a73ae42ca440c4d77bb150a3cf650b",
        "Table S1",
        4,
        1,
        2,
    ),
]


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    rows = {}
    for study, url, digest, sheet, start, donor_col, sex_col in TABLES:
        path = DIRECTORY / f"{study.lower()}.xlsx"
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=60) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected workbook version: {study}")
        if not path.exists():
            path.write_bytes(data)
        book = openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=True)
        for row in book[sheet].iter_rows(min_row=start, values_only=True):
            if row[donor_col] is None:
                continue
            donor = str(row[donor_col]).strip()
            value = str(row[sex_col]).lower().split("/")[0].strip()
            sex = {"m": "male", "f": "female"}.get(value, value)
            if sex not in {"male", "female"}:
                continue
            if donor in rows and (rows[donor][0], rows[donor][2]) != (
                study,
                sex,
            ):
                raise ValueError(f"Conflicting donor records: {donor}")
            rows[donor] = (
                study,
                "Gender" if study == "Smillie" else "Sex",
                sex,
            )
        book.close()
    with (DIRECTORY / "annotations.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["donor", "study", "source_field", "reported_sex"])
        for donor, fields in sorted(rows.items()):
            writer.writerow([donor, *fields])


if __name__ == "__main__":
    main()
