# AI-Powered Healthcare Diagnosis Assistant

**Python | scikit-learn | Streamlit**

A Streamlit app that takes age, sex and symptoms and shows the three most likely of 49 conditions.

> **Medical disclaimer:** This is an educational demo trained on synthetic patients. It has not been validated on real patients and is not a medical diagnosis. Always consult a qualified doctor.

**Live app:** (https://healthcare-diagnosis-assistant.streamlit.app/)

## Features

- Searchable symptom questions
- Top 3 conditions with probabilities
- Symptoms that support the first prediction
- Urgent-care warning for serious conditions
- Downloadable report
- Model Testing page using patients the model never trained on

## App pages

Overview, Data Exploration, Prediction, Model Comparison, Model Testing

## Screenshots

![Overview](ScreenShots/overview.png)
![Prediction](ScreenShots/prediction.png)
![Model Testing](ScreenShots/model_testing.png)

## Data

[DDXPlus](https://github.com/mila-iqia/ddxplus) (English), by Fansi Tchango et al., NeurIPS 2022, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All patients are synthetic.

- 49 conditions, 223 evidences. Target: `PATHOLOGY`. Inputs: `AGE`, `SEX`, `EVIDENCES`.
- 29,823 repeated training rows removed (995,779 kept).
- Validation and test rows whose inputs also appear in training were removed (127,977 validation and 129,628 test rows kept).
- Changes made to the data: the filtering above, plus encoding into 981 binary features.

## Method

- 300,000 training patients (sampled within each condition), each used twice: with all evidences and with some randomly hidden. This imitates users who enter only a few symptoms.
- The foreign travel answer is always kept, and the app sends "No" by default.
- The best model was chosen on validation data with hidden evidences (macro F1).

## Test results

| Model | Top-1 (full) | Top-1 (hidden) | Top-3 (hidden) | Macro F1 (hidden) |
|---|---:|---:|---:|---:|
| Majority baseline | 6.7% | 6.7% | 18.5% | 0.003 |
| Naive Bayes | 99.7% | 75.1% | 85.5% | 0.745 |
| **Logistic Regression** | **99.7%** | **86.0%** | **95.1%** | **0.853** |
| Random Forest | 99.6% | 84.9% | 94.8% | 0.832 |

The very high full-evidence scores come from the synthetic data. Do not read them as real-world accuracy.

Hardest conditions for Logistic Regression with hidden evidences (F1): Acute rhinosinusitis (0.57), Larygospasm (0.60), Acute otitis media (0.65). Full per-condition results are in `DataSet/per_condition.csv` and on the Model Comparison page.

## Project structure

```text
├── DataSet/          small files used by the app
├── ScreenShots/
├── tests/test_app.py
├── app.py
├── model.pkl
├── encoder.pkl
├── notebook.ipynb
├── requirements.txt
└── README.md
```

## Run locally

Built with Python 3.15. Run these from the folder that contains `app.py`:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests:

```bash
pip install pytest
pytest tests
```

To retrain, download DDXPlus, place the release files in `Datasets/DataSet/` next to the notebook, and run `notebook.ipynb`. The raw data is not included in this repository.

## Limitations

- Only knows 49 conditions, so it will pick one of them even if the real cause is something else.
- Synthetic patients answer more completely and consistently than real people.
- The supporting symptoms show what influenced the model, not medical causes.

## Author

**Ashish**
