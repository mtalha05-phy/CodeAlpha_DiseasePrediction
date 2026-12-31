import pytest
from streamlit.testing.v1 import AppTest
from core import DISEASES, load, train


@pytest.mark.parametrize("disease", DISEASES)
def test_data_and_model(disease):
    X, y = load(disease)
    assert len(X) == len(y) and set(y) == {0, 1}
    r = train(disease)
    assert r["scores"]["Test ROC-AUC"].min() > 0.75
    p = r["model"].predict_proba(X.head(20))[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize("disease", DISEASES)
def test_app_predicts(disease):
    app = AppTest.from_file("app.py", default_timeout=200).run()
    app.sidebar.radio[0].set_value(disease).run()
    assert not app.exception
    assert any("aria-label=\"Risk" in m.value for m in app.markdown)
    box = app.number_input[0]
    before = box.value
    box.increment().run()
    assert app.number_input[0].value > before
