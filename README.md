# DBARNet for plant-derived compound combinations

DBARNet estimates in vitro inflammatory responses to combinations of plant-derived compounds. It combines molecular features and optional biological measurements through nine pathway channels and a symmetric interaction layer. The study used 3,164 layered observations representing 3,139 distinct measurement keys.

## Held-out evaluation

Averaging predictions across three seeds, the biology-assisted model achieved a mean absolute error of **0.450** on 221 held-out pair observations and **0.710** on 58 held-out study observations. Cross-study residual rank correlation was −0.250 on 51 observations with usable references. Synergy rankings and clinical efficacy require independent experimental validation.

![Held-out response errors by evaluation split and input mode](figures/held-out-performance.png)

## Reproduce the figures and check the weights

From the repository root, using Python 3.12, run

```sh
python -m pip install -r requirements.txt
python scripts/check_weights.py
python scripts/plot_results.py
```

- **[Weights](weights/)** contains the 40 archived main-model checkpoints from the leave-pair-out evaluation (seed 17). The check verifies each SHA-256 digest, loads the complete state on CPU and runs a synthetic two-member forward pass. Real predictions require fold-specific chemical and context features.
- **[Results](results/)** includes benchmark metrics, held-out predictions, evidence counts and combination forecasts. The forecasts average eligible leave-pair-out folds within each of three seeds, then average across seeds. Reproducing that ensemble from scratch requires the other seeds’ checkpoints and historical training inputs.
- **[Source](src/monomer_pair_synergy/)** and **[scripts](scripts/)** include the model, feature processing, training and evaluation implementation. Historical training scripts expect the original research workspace and its input data. The two commands above run directly from this release.
- **[Figures](figures/)** contains PNG and editable SVG figures. The forecast panels show model estimates grouped by combination size, cell context and dose. The selected compounds differ across group sizes, so these curves cannot isolate the effect of adding a compound.

![Predicted combination responses by dose and cell context](figures/combination-forecasts.png)
