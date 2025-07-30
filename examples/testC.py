"""
sdf_to_test_csv.py
Create a two-column CSV (Name,SMILES) from your SDF.

Usage:
    python sdf_to_test_csv.py -s "dummy (1).sdf" -o test.csv
"""
import argparse, csv
from rdkit import Chem

def main(sdf_path: str, out_csv: str):
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Name", "SMILES"])       # header exactly as pipeline expects
        for mol in filter(None, suppl):
            if not mol.HasProp("ID"):              # skip if no tag
                continue
            name  = mol.GetProp("ID")
            smile = Chem.MolToSmiles(mol, isomericSmiles=True)
            w.writerow([name, smile])
    print(f"✓  Wrote {out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-s", "--sdf", required=True)
    p.add_argument("-o", "--out", default="test.csv")
    args = p.parse_args()
    main(args.sdf, args.out)
