import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


@pytest.fixture
def prediction_page():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Prediction").run()
    assert not at.exception
    return at


def test_model_and_encoder_load():
    model, encoder = app.load_model()
    assert len(model.classes_) == 49
    assert len(encoder.classes_) == 981


def test_prediction_returns_three_conditions():
    # A patient from the test split, never used for training
    row = pd.read_csv(ROOT / "DataSet" / "test_sample.csv").iloc[0]
    top3 = app.predict_top3(row.AGE, row.SEX, app.parse(row.EVIDENCES))
    assert len(top3) == 3
    assert len({name for name, _ in top3}) == 3
    assert all(0 <= p <= 1 for _, p in top3)


def test_no_symptoms_shows_message(prediction_page):
    messages = [i.value for i in prediction_page.info]
    assert any("at least one symptom" in m for m in messages)
    assert not any("Top 3" in s.value for s in prediction_page.subheader)


def test_travel_defaults_to_no(prediction_page):
    travel = prediction_page.selectbox[0]
    assert travel.value == app.NO_TRAVEL
    assert app.answer_text(app.TRAVEL, travel.value) == "No"


def test_unknown_evidence_code_does_not_crash():
    top3 = app.predict_top3(30, "M", ["E_999", "E_91"])
    assert len(top3) == 3
    assert app.predict_top3(30, "M", ["E_999"]) is None
