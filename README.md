# Diabetes Risk Explainer

A web app that takes a few health numbers and shows a diabetes risk estimate in plain English,
including what raised or lowered it.

> **Educational project, not a medical device.** The model learned from 614 adult women of Pima
> Native American heritage. It may not fit you, and it cannot diagnose anything.

![A high-risk result with its reasons](reports/figures/app_high_risk.png)

## What it does

- Asks for 2-hour glucose, BMI and age. Pregnancies, diastolic blood pressure and 2-hour insulin
  are optional.
- Returns a risk "in 100", a Low / Moderate / High band, and each input's effect in percentage
  points (SHAP). The effects add up from a typical starting point to your result.
- Explains each number against published reference ranges and suggests what to check next.
- Saves nothing that you type.

## Results at a glance

Final model: logistic regression with sigmoid calibration.

| Check | People | ROC-AUC (95% interval) | Cases caught |
|---|---|---|---|
| Cross-validated predictions on training data | 614 | 0.841 | 80% |
| Held-out Pima test set | 154 | 0.800 (0.725 to 0.862) | 78% |
| NHANES women 21+ (shared-inputs model) | 5,351 | 0.898 (0.873 to 0.922) | 92% |
| NHANES all adults 21+ (shared-inputs model) | 10,625 | 0.905 (0.884 to 0.923) | 91% |

Read the NHANES rows with care. Only about 4% of that group had diabetes, so most people flagged
did not have it (precision 8% to 10%) and the predicted percentages were far too high (about 30%
to 32% on average). The model ranks people well there, but its percentages do not transfer. Its
NHANES label also uses HbA1c, which moves closely with glucose.

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
source .venv/bin/activate
```

The trained model is included, so the app and the tests run straight away:

```bash
streamlit run app/streamlit_app.py --server.address localhost
```

```bash
pytest
```

## Rebuild everything from scratch

Run these in order from the project root. The download is about 78 MB.

```bash
python -m src.download_data
```

```bash
python -m src.preprocess
```

```bash
python -m src.eda
```

```bash
python -m src.train
```

```bash
python -m src.evaluate
```

```bash
python -m src.external_validation
```

```bash
python scripts/build_docx.py
```

```bash
python scripts/build_pptx.py
```

## Folders

| Path | Contents |
|---|---|
| `src/` | Download, cleaning, EDA, training, evaluation, NHANES check, explanations |
| `app/` | Streamlit app |
| `models/` | Trained model and its settings |
| `reports/figures/`, `reports/results/` | Every figure and number used in the documents |
| `docs/` | Preparation guide, slide content, report text, viva questions |
| `scripts/`, `deliverables/` | Builders for the Word report and the slides, and their output |
| `tests/` | Automated checks |

## Data

- [Pima Indians Diabetes, OpenML dataset 37](https://www.openml.org/d/37), originally from the US
  National Institute of Diabetes and Digestive and Kidney Diseases.
- [NHANES 2005 to 2016](https://wwwn.cdc.gov/nchs/nhanes/), US Centers for Disease Control and
  Prevention.

Raw data is not stored in this repository; the download script fetches it.

## Limits

- Small training set from one narrow population.
- "Glucose" means the 2-hour oral glucose tolerance test, not fasting sugar or HbA1c.
- The what-if slider shows how the model reacts. It does not show cause and effect.
