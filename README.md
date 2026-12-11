# Can soil bacteria tell you the soil's pH?

A small, fully reproducible study: predict soil pH from the relative abundance of bacterial families in 844 soil samples from three published global surveys, and test the model three ways to show how much the answer depends on the test.

**Report (all figures and numbers):** https://kumaili.github.io/soil-microbiome-ph/

## Result

| Test | What is held out | Ridge | Random forest | Neural network (PyTorch) |
|---|---|---|---|---|
| Random folds | random samples | R² 0.86 | 0.87 | 0.84 |
| Whole sites held out | spatial groups of samples | R² 0.79 | 0.77 | 0.76 |
| Whole study held out | one of three studies | R² 0.57 | 0.54 | 0.48 |

- The pH values in this dataset are site-level: neighbouring samples share the identical value. Random folds therefore leak, and the first row overstates what the model can do.
- A permutation test that shuffles pH between spatial groups gives p = 0.005 (200 permutations; the best shuffled run reached R² 0.10 against 0.74 for the real data).
- The neural network does not beat ridge regression on the pooled score of any test. With 844 samples and a mostly linear signal, that is the expected outcome, and the report says so.

## What is in here

| Part | Tool | Where |
|---|---|---|
| Workflow: download, aggregate, cross-validate, permutation test, final model, report | Snakemake | `workflow/Snakefile` |
| Models: mean and study-mean baselines, ridge, random forest, feed-forward network with early stopping | scikit-learn, PyTorch | `soilph/models.py` |
| Leakage-safe splitting: spatial groups, leave-one-study-out | NumPy, scikit-learn | `soilph/data.py`, `soilph/cv.py` |
| Report with every figure rebuilt from the results | Quarto | `report/index.qmd` |
| Prediction service (`/health`, `/predict`) | FastAPI, Pydantic | `soilph/api.py` |
| Container that serves the final model (CPU-only PyTorch) | Docker | `Dockerfile` |
| Tests on a synthetic dataset with a planted signal | pytest | `tests/` |
| CI: tests, full pipeline, report to GitHub Pages, image to the GitHub Container Registry | GitHub Actions | `.github/workflows/ci.yml` |

## Run it

```bash
uv sync
uv run snakemake -s workflow/Snakefile --cores 2     # about two minutes; writes results/ and report/index.html
uv run pytest -q
```

The repository includes the aggregated family table (4 MB), so the pipeline starts from there. To rebuild it from the raw data (21 MB download, 780 MB unpacked):

```bash
uv run snakemake -s workflow/Snakefile --cores 2 --forceall
```

With Docker:

```bash
docker run -p 8000:8000 ghcr.io/kumaili/soil-microbiome-ph:latest
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"abundances": {"p__Acidobacteria;c__Acidobacteriia;o__Acidobacteriales;f__Koribacteraceae": 0.2, "p__Proteobacteria;c__Alphaproteobacteria;o__Rhizobiales;f__Hyphomicrobiaceae": 0.1}}'
```

All settings (target, seeds, folds, network size) are in `config.yaml`. Set `target: ORC` to predict soil organic carbon instead.

## Limits

- The target is a site-level value supplied with the dataset, not a pH measurement of each sequenced sample.
- Three studies only, so leave-one-study-out has three folds.
- Family-level taxonomy; the published table is already rarefied to relative abundances.
- Nothing was tuned beyond sensible defaults. The aim is a fair comparison, not the best possible score.
- The prediction service is a demonstration of packaging, not a soil-testing tool.

## Data

`data/processed/family_table.csv` and `data/processed/samples.csv` are derived from:

> Bickel S, Or D (2021). Dataset for "The Chosen Few: Variations in Common and Rare Soil Bacteria across Biomes". Zenodo. https://doi.org/10.5281/zenodo.5088491 (CC BY 4.0)

Changes made: amplicon sequence variants were summed to family level (or the deepest named rank above it); the sample table is unchanged. Please cite Bickel & Or (2021, *ISME Journal*, doi:10.1038/s41396-021-00981-3) and Bickel et al. (2019, *Scientific Reports*, doi:10.1038/s41598-019-48571-w), and the three original surveys: Bahram et al. 2018 (*Nature*), Thompson et al. 2017 (*Nature*), Zhou et al. 2016 (*Nature Communications*).

## About

A personal project (2026) by Syed Ali Komail Raza. I built it by directing an AI coding agent (Claude Code) and checking its work: I chose the question and the dataset, and the validation design follows the leakage and batch problems I dealt with in my PhD on plant microbiomes.

## Licence

Code: MIT, see [LICENSE](LICENSE). Data: CC BY 4.0, see above.
