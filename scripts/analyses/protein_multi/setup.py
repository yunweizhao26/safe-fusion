import argparse
from pathlib import Path
import shutil
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--antibodies", type=Path, required=True)
parser.add_argument("--hgnc", type=Path, required=True)
args = parser.parse_args()
O = Path("artifacts/paper_evidence/transductive_analyses/protein_multi/blood_pairs")
assert not O.exists(), "the output folder already exists"
for name in ["sources", "selection", "prepared", "evaluation", "logs"]:
    (O / name).mkdir(parents=True, exist_ok=True)
shutil.copyfile(args.antibodies, O / "sources/hao_antibodies.xlsx")
shutil.copyfile(args.hgnc, O / "sources/hgnc_complete_set.txt")
annotation = pd.read_excel(args.antibodies, sheet_name="228 antibody panel (3')", keep_default_na=False)
assert {"#protein", "Ensembl Gene Id"} <= set(annotation.columns)
assert len(annotation) == 228
annotation.to_csv(O / "sources/hao_antibodies.csv", index=False)
