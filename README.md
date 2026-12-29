# Fur Circle

![Fur Circle cover](docs/cover.png)

Fur Circle is a digital fundraising prototype for the PetFinder.my "AI Fur Good" Kaggle competition. Donors give to animal-care campaigns, supporters unlock sponsor-funded credits through verified community actions, and supporters can buy a digital Story Card. All payments in the demo are simulated. Fur Circle is not affiliated with or endorsed by PetFinder.my.

- Live demo: https://fur-circle-demo.pages.dev/
- GitHub repository: {{GITHUB_REPO_URL}}
- Kaggle notebook: {{KAGGLE_NOTEBOOK_URL}}
- Demo video: {{YOUTUBE_URL}}
- Competition: https://www.kaggle.com/competitions/petfinder-ai-fur-good
- [Competition writeup](docs/WRITEUP.md)
- [Data card](DATA-CARD.md)
- [December 28, 2026 validation](ml/artifacts/validation-2026-12-28.md)

The listing-priority model is trained on real PetFinder.my adoption data. The photo-appeal model is trained on real Pawpularity data and is weak; it is not used for fundraising claims. The campaign, donor and bot models, and the economic projections, use synthetic data and assumptions.

## Run the demo

The demo is a static site with no build step. Open `demo/index.html` in a browser, or run:

```bash
python3 -m http.server 8000 --directory demo
```

Then visit http://localhost:8000. All inference runs in the browser using the bundled models.

## Set up Python

Use Python 3.12 and run these commands from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

## Train the models

Competition data is not included. Join the competition on Kaggle, configure the Kaggle CLI, and download the official starter data:

```bash
.venv/bin/kaggle competitions download -c petfinder-ai-fur-good -p ml/data/official
unzip ml/data/official/petfinder-ai-fur-good.zip -d ml/data/official
```

The extracted files must include `ml/data/official/petfinder-adoption-prediction/train/train.csv` and `ml/data/official/petfinder-pawpularity-score/train.csv`. See [DATA-CARD.md](DATA-CARD.md).

```bash
.venv/bin/python ml/train_and_eval.py
.venv/bin/python ml/train_official.py
.venv/bin/python ml/economics.py
```

The first command generates the synthetic fundraising data and trains the synthetic models. The second trains the two models on official data and updates the exported bundle.

To reproduce the additional validation:

```bash
.venv/bin/python ml/validation_2026_12_28/extract_first_photo.py
.venv/bin/python ml/validation_2026_12_28/validate_listing_priority.py
.venv/bin/python ml/validation_2026_12_28/render_md.py
```

### Notebook

[`notebooks/fur_circle_kaggle_submission.ipynb`](notebooks/fur_circle_kaggle_submission.ipynb) is self-contained on Kaggle. Import it into Kaggle, attach the `petfinder-ai-fur-good` competition data, and run all cells on a CPU. It retrains the models from scratch; neither a GPU nor internet access is needed.

Locally, complete the data download and the three training commands above before running the notebook or its test.

## Run tests

With Node.js installed:

```bash
node tests/test_parity.js
.venv/bin/python tests/test_chrome.py
.venv/bin/python tests/test_live_chrome.py
```

The browser tests need Google Chrome or Chromium. Set `CHROME_PATH` if it is not on your PATH. The parity test uses the included synthetic and generated test inputs unless you have regenerated local parity vectors by training.

After downloading the data and training the models:

```bash
.venv/bin/python tests/test_notebook.py
```

This executes the notebook and saves its outputs back into the notebook file.

## Deploy

Publish the four files in `demo/` (`index.html`, `app.js`, `model.js`, `model_bundle.js`) to any static host.

## Data and license

Source code and trained model artifacts are licensed under the [MIT License](LICENSE). Written documentation is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Starter data credit: PetFinder.my Adoption Prediction and Pawpularity datasets, provided by PetFinder.my through Kaggle. Those datasets are not included here and remain subject to the competition rules. Do not commit downloaded or regenerated competition data to this repository.
