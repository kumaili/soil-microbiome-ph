import json

import numpy as np
import pandas as pd
import pytest

from soilph.aggregate import aggregate, taxon_label
from soilph.cv import cross_validate, folds
from soilph.data import Preprocessor, clr, spatial_groups
from soilph.null import permutation_test


def test_taxon_label_stops_at_first_unnamed_rank():
    row = pd.Series({"taxonomy_1": "p__Acidobacteria", "taxonomy_2": "c__Solibacteres", "taxonomy_3": "o__", "taxonomy_4": "f__Whatever"})
    assert taxon_label(row) == "p__Acidobacteria;c__Solibacteres"
    assert taxon_label(pd.Series({"taxonomy_1": float("nan")})) == "unclassified"


def test_aggregate_keeps_every_sample_summing_to_one(tmp_path):
    seqs = ["AAA", "CCC", "GGG", "TTT"]
    pd.DataFrame({"sequence": seqs, "s1": [0.1, 0.2, 0.3, 0.4], "s2": [0.4, 0.3, 0.2, 0.1]}).to_csv(tmp_path / "ab.csv", index=False)
    pd.DataFrame({"sequence": seqs + ["EXTRA"], "confidence": 1.0,
                  "taxonomy_1": ["p__A", "p__A", "p__B", "p__B", "p__C"], "taxonomy_2": ["c__A"] * 5, "taxonomy_3": ["o__A"] * 5,
                  "taxonomy_4": ["f__One", "f__One", "f__Two", "f__", "f__Zed"]}).to_csv(tmp_path / "asv.csv", index=False)
    pd.DataFrame({"#SampleID": ["s2", "s1"]}).to_csv(tmp_path / "meta.csv", index=False)
    family, checks = aggregate(tmp_path / "ab.csv", tmp_path / "asv.csv", tmp_path / "meta.csv", chunksize=3)
    assert list(family.index) == ["s2", "s1"]                    # metadata order
    assert family.shape[1] == 3                                  # f__One, f__Two, order-level remainder
    assert np.allclose(family.sum(axis=1), 1.0)
    assert family.loc["s1", "p__A;c__A;o__A;f__One"] == pytest.approx(0.3)
    assert checks["asvs_without_taxonomy_row"] == 0 and not checks["samples_only_in_metadata"]


def test_clr_rows_sum_to_zero():
    x = np.array([[0.5, 0.3, 0.2, 0.0], [0.25, 0.25, 0.25, 0.25]])
    z = clr(x, 1e-5)
    assert np.allclose(z.sum(axis=1), 0.0)
    assert np.allclose(z[1], 0.0)


def test_preprocessor_is_fitted_on_training_data_only(toy):
    table, _, cfg = toy
    x = table.to_numpy()
    prep = Preprocessor(cfg["prevalence"], cfg["pseudocount"]).fit(x[:60])
    assert not prep.keep_[11]                       # the rare taxon is dropped
    assert np.allclose(prep.transform(x[:60]).mean(axis=0), 0.0, atol=1e-9)
    assert prep.transform(x[60:]).shape == (len(x) - 60, int(prep.keep_.sum()))


def test_spatial_groups_keep_a_site_together(toy):
    _, meta, cfg = toy
    groups = spatial_groups(meta, "PH", cfg["grid_degrees"])
    site = meta.index.str.split("_").str[0]
    assert pd.Series(groups).groupby(site.values).nunique().max() == 1
    assert groups.max() + 1 == 30


def test_identical_site_values_are_grouped_even_when_far_apart(toy):
    _, meta, _ = toy
    meta = meta.copy()
    meta.loc[meta.index[:4], "lon"] = [0, 40, 80, 120]          # same study, same PH and ORC, far apart
    groups = spatial_groups(meta, "PH", 1.0)
    assert len(set(groups[:4])) == 1


def test_block_folds_never_share_a_group(toy):
    table, meta, cfg = toy
    groups = spatial_groups(meta, "PH", cfg["grid_degrees"])
    study = meta["study"].to_numpy()
    for train, test in folds("block", len(meta), groups, study, cfg):
        assert not set(groups[train]) & set(groups[test])
    for train, test in folds("study", len(meta), groups, study, cfg):
        assert not set(study[train]) & set(study[test])


def test_models_learn_the_planted_signal_and_baseline_does_not(toy):
    table, meta, cfg = toy
    preds, metrics = cross_validate(table, meta, cfg, "block", cfg["models"])
    overall = metrics[metrics.fold == "all"].set_index("model")["r2"]
    assert overall["ridge"] > 0.6
    assert overall["mlp"] > 0.3
    assert overall["mean"] < 0.05
    assert not preds[cfg["models"]].isna().any().any()


def test_permutation_test_separates_signal_from_shuffled(toy):
    table, meta, cfg = toy
    result = permutation_test(table, meta, cfg)
    assert result["observed_r2"] > max(result["null_r2"])
    assert result["p_value"] == pytest.approx(1 / 6)
