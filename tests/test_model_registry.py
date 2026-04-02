from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.model_registry import get_model_specs


def test_expected_models_present():
    specs = get_model_specs()
    assert {"logreg", "naive_bayes", "svm", "distilbert"}.issubset(specs.keys())
