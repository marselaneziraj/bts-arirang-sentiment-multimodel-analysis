from __future__ import annotations

import argparse

from src.build_dataset import build_demo_dataset
from src.train_distilbert import train_distilbert
from src.train_ml import train_all_baselines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the BTS ARIRANG sentiment models")
    parser.add_argument("--dataset", type=str, default=None, help="Path to a labeled CSV with text and label columns")
    parser.add_argument("--train-distilbert", action="store_true", help="Also fine-tune DistilBERT")
    parser.add_argument("--distilbert-epochs", type=int, default=2)
    parser.add_argument("--distilbert-batch-size", type=int, default=8)
    args = parser.parse_args()

    build_demo_dataset()
    comparison_df = train_all_baselines(dataset_path=args.dataset)
    print("Baseline training complete")
    print(comparison_df)

    if args.train_distilbert:
        metrics = train_distilbert(
            dataset_path=args.dataset,
            epochs=args.distilbert_epochs,
            batch_size=args.distilbert_batch_size,
        )
        print("DistilBERT training complete")
        print(metrics)
