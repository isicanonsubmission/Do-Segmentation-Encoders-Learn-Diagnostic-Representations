from argparse import ArgumentParser
from pathlib import Path
import sys

import optuna
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.MedMNIST3D.config import DATASETS, OPTIMIZATION_ROOT


def parse_args():
    parser = ArgumentParser(
        description="Print and export MEDMNIST3D Optuna hyperparameter search results."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        help="Datasets to export. Defaults to all MEDMNIST3D datasets in config.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OPTIMIZATION_ROOT,
        help="Directory that contains the Optuna .db files and where CSV files will be written.",
    )
    return parser.parse_args()


def load_study(dataset: str, output_dir: Path) -> optuna.Study:
    db_path = output_dir / f"{dataset}.db"
    if not db_path.exists():
        raise FileNotFoundError(f"Study DB not found for {dataset}: {db_path}")

    return optuna.load_study(
        study_name=dataset,
        storage=f"sqlite:///{db_path}",
    )


def build_best_row(dataset: str, study: optuna.Study) -> dict:
    best_trial = study.best_trial
    row = {
        "dataset": dataset,
        "best_trial_number": best_trial.number,
        "best_value": best_trial.value, 
        "selection_name": best_trial.user_attrs.get("selection_name"),
        "best_epoch": best_trial.user_attrs.get("best_epoch"),
    }

    for key, value in best_trial.params.items():
        row[f"param_{key}"] = value

    return row


def print_study_summary(dataset: str, study: optuna.Study, trials_df: pd.DataFrame) -> None:
    state_counts = trials_df["state"].value_counts(dropna=False).to_dict()
    best_row = build_best_row(dataset, study)

    print(f"\nDataset: {dataset}")
    print(f"  trials: {len(trials_df)}")
    print(f"  states: {state_counts}")
    print(f"  best_trial: {best_row['best_trial_number']}")
    print(f"  best_value: {best_row['best_value']:.6f}")
    print(f"  selection_name: {best_row['selection_name']}")
    print(f"  best_epoch: {best_row['best_epoch']}")
    print("  params:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")


def export_results(datasets: list[str], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    all_trials = []
    best_rows = []

    for dataset in datasets:
        study = load_study(dataset, output_dir)
        trials_df = study.trials_dataframe().copy()
        trials_df.insert(0, "dataset", dataset)

        print_study_summary(dataset, study, trials_df)

        all_trials.append(trials_df)
        best_rows.append(build_best_row(dataset, study))

    all_trials_df = pd.concat(all_trials, ignore_index=True)
    best_trials_df = pd.DataFrame(best_rows).sort_values(
        by=["dataset"]
    ).reset_index(drop=True)

    trials_csv_path = output_dir / "medmnist3d_optuna_trials.csv"
    best_csv_path = output_dir / "medmnist3d_optuna_best_trials.csv"

    all_trials_df.to_csv(trials_csv_path, index=False)
    best_trials_df.to_csv(best_csv_path, index=False)

    return trials_csv_path, best_csv_path


def main():
    args = parse_args()
    trials_csv_path, best_csv_path = export_results(args.datasets, args.output_dir)

    print(f"\nSaved full trials CSV to: {trials_csv_path}")
    print(f"Saved best-trials CSV to: {best_csv_path}")


if __name__ == "__main__":
    main()
