![HTR · Pixel Variance and Handwritten Character Recognition · 23,992 images · Urdu, Arabic and Central Kurdish](overview.png)

[**Explore the results ↗**](https://inshal-rabbani.github.io/HTR/) · [Reproduce the experiments](#reproduce-the-experiments) · [Run settings](results/run.json) · [Check the results](verify_results.py)

**Pixel Variance and Handwritten Character Recognition in Urdu, Arabic, and Central Kurdish**  
National University of Technology, Islamabad

How much of a handwritten character can a classifier still read after reconstruction? We tested two ways of choosing PCA components, then compared five encoders to see whether their feature alignment predicted classification error.

[Read the final paper (PDF)](paper/HTR_Research_Paper_F24607109.pdf) · [Executed notebook](HTR_NonLatin_Experiments_v3_Executed.ipynb) · [Results](results/) · [Earlier Word draft](paper/HTR_Research_Paper_F24607109.docx)

## Explore the data

[![HTR dashboard comparing original, top 32 and bottom 32 Urdu reconstructions with test accuracy](preview.jpg)](https://inshal-rabbani.github.io/HTR/)

Run `python test_dashboard.py` to compare every plotted accuracy with the underlying runs, verify count-matched averages and check the reported mean-gap rank tests. This uses the Python standard library. The dashboard reads the archived tables directly. Run `python -m http.server 8000 --bind 127.0.0.1` and visit [the local dashboard](http://127.0.0.1:8000/).

## Experiment 1 · Does the selection rule matter?

The classifier performed much better with the top 32 components than with the bottom 32. At a target of 10% variance, the order reversed on all three datasets. For Urdu, reaching 10% required only two leading components but 821 trailing components.

| Dataset | Original | Top 32 | Bottom 32 | Top at 10% variance | Bottom at 10% variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Urdu | 77.52% | 73.53% | 2.26% | 14.37% | 61.82% |
| Arabic | 66.38% | 67.21% | 3.56% | 14.10% | 37.65% |
| Central Kurdish | 41.68% | 36.61% | 2.88% | 10.47% | 25.87% |

Values are mean test accuracies over three training seeds on a fixed sample. A new CNN was trained on each type of reconstruction.

![Accuracy against target variance for the three datasets](figures/profile.png)

## Experiment 2 · Does a larger R² gap predict lower error?

We froze five encoder configurations and trained a logistic regression classifier on each. The SimCLR-style encoder gave the lowest mean error for Urdu (21.54%), Arabic (27.46%) and Central Kurdish (62.95%).

The R² gap measures how much better leading PCA components predict the frozen features than trailing components. Each encoder gave Spearman’s ρ = +0.50 across datasets after averaging the gaps over five targets. With just three datasets, the exact two-sided p-value was 1.00. These results do not establish a reliable relationship.

![Mean R² gaps versus classification error for each encoder](figures/ranks.png)

For Central Kurdish, the reconstruction models ended within 0.4% of the training loss of a blank prediction. See the [training curves](figures/mse.png) and [baseline comparison](results/background_check.csv).

## Reproduce the experiments

The [notebook](HTR_NonLatin_Experiments_v3_Executed.ipynb) includes the saved CPU outputs. The original execution used local IPython, Python 3.12.16, seeds 0, 1 and 2, and sampling seed 2026. See [run.json](results/run.json) for the recorded settings and [samples.csv](results/samples.csv) for the selected image paths.

1. On Kaggle, import the notebook and attach [UHaT](https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset), [AHCD](https://www.kaggle.com/datasets/mloey1/ahcd1) and [Central Kurdish Handwritten Characters](https://www.kaggle.com/datasets/rebinma/central-kurdish-handwritten-characters) using **Add Input**.
2. Run the cells in order. For local execution, use Python 3.12, install the dependencies below and open the notebook in Jupyter. It looks for the three original ZIP archives in `data/` and attempts to download missing archives. If dataset access is restricted, obtain the archives through Kaggle and use the dataset slugs as their filenames.
3. Compare the new outputs in `htr_results/` with the saved [results](results/). Different hardware, package versions and dataset updates can affect the scores. Full dataset archives are excluded from this repository.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

To check the saved CSVs without downloading images or retraining, install NumPy, pandas and SciPy and run the following command from the repository root.

```bash
python verify_results.py
```

## Scope and credit

The [10-page PDF](paper/HTR_Research_Paper_F24607109.pdf) is the final manuscript. Please cite the PDF when referring to this work.

> M. I. Rabbani, M. Ismail Shah, M. Rehan Siddique, M. Anas and M. Moeen (2026). *Pixel Variance and Handwritten Character Recognition in Urdu, Arabic, and Central Kurdish*. National University of Technology, Islamabad. [Project repository](https://github.com/Inshal-Rabbani/HTR).

This project adapts the PCA and feature-alignment experiments in [Garrido-Munoz and Calvo-Zaragoza (2026)](https://arxiv.org/abs/2609.35473v2). We use isolated characters and small CNNs. Their study measures edit errors on handwritten lines. The metrics are not directly comparable.

**Team**  
Muhammad Inshal Rabbani (lead), M. Ismail Shah, M. Rehan Siddique, M. Anas and M. Moeen  
BS Artificial Intelligence, AI-24(B), National University of Technology, Islamabad
