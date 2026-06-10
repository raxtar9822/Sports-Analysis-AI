"""Command-line orchestrator for the Sports Analysis AI project."""

from __future__ import annotations

import argparse

from src.data_preprocessing import SportsDataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.sample_data import create_sample_data
from src.train_model import ModelTrainer
from src.utils import LOGGER


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the IPL sports analytics pipeline.")
    parser.add_argument("--create-sample", action="store_true", help="Create synthetic raw data for smoke tests.")
    parser.add_argument("--preprocess", action="store_true", help="Clean raw data and generate EDA plots.")
    parser.add_argument("--features", action="store_true", help="Create match and player feature datasets.")
    parser.add_argument("--train", action="store_true", help="Train and save the best models.")
    parser.add_argument("--all", action="store_true", help="Run sample creation if needed, preprocessing, features, and training.")
    return parser.parse_args()


def main() -> None:
    """Run selected pipeline stages."""
    args = parse_args()
    if args.all:
        LOGGER.info("Running complete pipeline.")
        if args.create_sample:
            create_sample_data()
        SportsDataPreprocessor().run()
        FeatureEngineer().run()
        ModelTrainer().run()
        return

    if args.create_sample:
        create_sample_data()
    if args.preprocess:
        SportsDataPreprocessor().run()
    if args.features:
        FeatureEngineer().run()
    if args.train:
        ModelTrainer().run()


if __name__ == "__main__":
    main()

