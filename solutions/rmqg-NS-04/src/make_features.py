import argparse
import csv
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse


TOKEN_RE = re.compile(r"Cl|Br|Si|Na|Li|Mg|Ca|Al|@@?|\[[^\]]+\]|[A-Za-z]|\d|\(|\)|=|#|-|\+|\\|/|\.|:")
ATOM_RE = re.compile(r"Cl|Br|Si|Na|Li|Mg|Ca|Al|[BCNOPSFIKH]|[bcnops]")


def tokens(smiles):
    toks = TOKEN_RE.findall(str(smiles))
    return toks if toks else list(str(smiles))


def atom_counts(smiles):
    counts = Counter(ATOM_RE.findall(str(smiles)))
    aromatic = sum(counts[x] for x in ["c", "n", "o", "s", "p"])
    carbon = counts["C"] + counts["c"]
    hetero = sum(v for k, v in counts.items() if k not in {"C", "c", "H"})
    return {
        "length": len(smiles),
        "atoms": sum(counts.values()),
        "carbon": carbon,
        "hetero": hetero,
        "aromatic": aromatic,
        "halogen": counts["Cl"] + counts["Br"] + counts["F"] + counts["I"],
        "rings": sum(ch.isdigit() for ch in smiles),
        "branches": smiles.count("(") + smiles.count(")"),
        "double_bonds": smiles.count("="),
        "triple_bonds": smiles.count("#"),
        "charged": smiles.count("+") + smiles.count("-"),
        "chiral": smiles.count("@"),
    }


def hashed_features(smiles_list, n_features=2048, seed=202604):
    rows, cols, vals = [], [], []
    for i, smiles in enumerate(smiles_list):
        toks = tokens(smiles)
        feats = []
        for n in (1, 2, 3, 4):
            feats.extend("".join(toks[j:j + n]) for j in range(max(0, len(toks) - n + 1)))
        for name, value in atom_counts(smiles).items():
            feats.append(f"{name}:{min(15, int(value))}")
        counts = Counter(feats)
        for feat, count in counts.items():
            digest = hashlib.blake2b(f"{seed}:{feat}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % n_features
            sign = 1.0 if digest[0] % 2 == 0 else -1.0
            rows.append(i)
            cols.append(idx)
            vals.append(sign * math.log1p(count))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(smiles_list), n_features), dtype=np.float32)


def read_smiles(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if "smiles" not in rows[0]:
        raise SystemExit("input CSV must contain smiles column")
    return [row["smiles"] for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_npz")
    parser.add_argument("--n-features", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=202604)
    args = parser.parse_args()
    X = hashed_features(read_smiles(args.input_csv), args.n_features, args.seed)
    Path(args.output_npz).parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(args.output_npz, X)
    print(f"saved {args.output_npz} shape={X.shape} nnz={X.nnz}")


if __name__ == "__main__":
    main()
