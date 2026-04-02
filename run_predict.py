from __future__ import annotations

import argparse
import json

from src.predict import predict_texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-text sentiment prediction")
    parser.add_argument("text", type=str)
    parser.add_argument("--model", default="logreg")
    args = parser.parse_args()
    result = predict_texts([args.text], model_name=args.model)[0]
    print(json.dumps(result, indent=2))
