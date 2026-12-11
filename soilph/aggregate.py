"""Collapse the ASV abundance table to bacterial families.

Input  (raw, not committed): abundance-table.csv  rows = ASV sequences, columns = samples
                             meta-ASV.csv         taxonomy per ASV sequence
                             meta-samples.csv     one row per sample
Output (small, committed):   family_table.csv     rows = samples, columns = taxa
                             aggregate_checks.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RANKS = ["taxonomy_1", "taxonomy_2", "taxonomy_3", "taxonomy_4"]  # phylum, class, order, family


def taxon_label(row: pd.Series) -> str:
    """Deepest named rank down to family, e.g. 'p__Acidobacteria;c__...;o__...;f__Koribacteraceae'.

    Unnamed ranks ('f__', empty, NaN) stop the label, so an ASV known only to
    order level is counted under its order.
    """
    parts = []
    for rank in RANKS:
        value = row.get(rank)
        if not isinstance(value, str) or len(value) <= 3:
            break
        parts.append(value.strip())
    return ";".join(parts) if parts else "unclassified"


def aggregate(abundance_csv: Path, asv_csv: Path, samples_csv: Path, chunksize: int = 5000):
    meta = pd.read_csv(samples_csv)
    sample_ids = meta["#SampleID"].astype(str).tolist()

    tax = pd.read_csv(asv_csv, usecols=["sequence", *RANKS])
    labels = pd.Series(tax.apply(taxon_label, axis=1).values, index=tax["sequence"].values)

    header = pd.read_csv(abundance_csv, nrows=0).columns.tolist()
    table_samples = header[1:]
    checks = {
        "samples_in_metadata": len(sample_ids),
        "samples_in_abundance_table": len(table_samples),
        "samples_only_in_metadata": sorted(set(sample_ids) - set(table_samples)),
        "samples_only_in_abundance_table": sorted(set(table_samples) - set(sample_ids)),
        "asvs_in_taxonomy": int(len(labels)),
    }

    totals: dict[str, np.ndarray] = {}
    n_asv = n_unmatched = 0
    unmatched_abundance = np.zeros(len(table_samples))
    for chunk in pd.read_csv(abundance_csv, chunksize=chunksize):
        seqs = chunk.iloc[:, 0].values
        values = chunk.iloc[:, 1:].to_numpy(dtype=np.float64)
        n_asv += len(seqs)
        lab = labels.reindex(seqs).values
        missing = pd.isna(lab)
        if missing.any():
            n_unmatched += int(missing.sum())
            unmatched_abundance += values[missing].sum(axis=0)
            lab = np.where(missing, "unclassified", lab)
        for name in np.unique(lab):
            block = values[lab == name].sum(axis=0)
            if name in totals:
                totals[name] += block
            else:
                totals[name] = block

    family = pd.DataFrame(totals, index=table_samples)
    family = family.loc[[s for s in sample_ids if s in family.index]]
    family = family[sorted(family.columns)]
    family.index.name = "sample_id"

    sums = family.sum(axis=1)
    checks.update(
        {
            "asvs_in_abundance_table": n_asv,
            "asvs_without_taxonomy_row": n_unmatched,
            "max_abundance_share_without_taxonomy": float(unmatched_abundance.max()),
            "taxa_after_aggregation": int(family.shape[1]),
            "row_sum_min": float(sums.min()),
            "row_sum_max": float(sums.max()),
        }
    )
    return family, checks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--abundance", type=Path, required=True)
    p.add_argument("--asv", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checks", type=Path, required=True)
    a = p.parse_args()
    family, checks = aggregate(a.abundance, a.asv, a.samples)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    family.round(8).to_csv(a.out)
    a.checks.write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
