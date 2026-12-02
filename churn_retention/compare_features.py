"""Compare the incremental value of listening history on the March validation split."""

import argparse
import json
from pathlib import Path

import pandas as pd

from churn_retention.baseline import (
    SPLIT_SEED,
    logistic_baseline,
    prepare_sample,
    probability_metrics,
    split_customers,
)
from churn_retention.features import FEATURE_COLUMNS

TRANSACTION_COLUMNS = (
    "latest_auto_renew_status",
    "cancellation_events_28d",
    "transaction_events_28d",
    "days_since_last_transaction",
)


def load_sample(directory):
    """Load notebook 03's exports and apply the same source checks as notebook 05."""
    features = pd.read_csv(directory / "customer_features.csv", dtype={"customer_id": "string"})
    labels = pd.read_csv(directory / "supplied_labels_sample.csv", dtype={"customer_id": "string"})
    metadata = json.loads((directory / "feature_metadata.json").read_text())
    return prepare_sample(features, labels, metadata)


def score_model(train, validation, train_labels, validation_labels, columns):
    """Fit on the training slice and return aggregate scores on validation only."""
    model = logistic_baseline(columns)
    model.fit(train.loc[:, list(columns)], train_labels)
    probabilities = model.predict_proba(validation.loc[:, list(columns)])[:, 1]
    return probability_metrics(validation_labels, probabilities)


def compare_feature_sets(predictors, outcomes):
    """Compare locked feature sets on the identical seeded customers; never score test."""
    splits = split_customers(outcomes)
    train, validation = (predictors.loc[splits[name]] for name in ("train", "validation"))
    train_labels = outcomes.loc[train.index]
    validation_labels = outcomes.loc[validation.index]
    scores = {
        "training_rate_reference": probability_metrics(
            validation_labels, [float(train_labels.mean())] * len(validation)
        ),
    }
    for name, columns in (
        ("transactions_only", TRANSACTION_COLUMNS),
        ("transactions_and_listening", FEATURE_COLUMNS),
    ):
        scores[name] = score_model(train, validation, train_labels, validation_labels, columns)

    return {
        "experiment": "March same-month validation only",
        "split_seed": SPLIT_SEED,
        "training_customers": len(train),
        "validation_customers": len(validation),
        "scores": scores,
    }


def main():
    """Print the validation comparison without saving any customer-level outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    try:
        predictors, outcomes = load_sample(args.data_dir)
        results = compare_feature_sets(predictors, outcomes)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Could not use notebook 03 exports in {args.data_dir}: {error}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
