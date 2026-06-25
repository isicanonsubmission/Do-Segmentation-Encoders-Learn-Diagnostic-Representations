from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import optuna
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.isic2020.config import OUTDIR


DEFAULT_DISCOVER_PATTERN = "isic2020_*"
OPTUNA_DIR_NAMES = ("optuna_deep_mlp", "optuna")


def parse_args():
    parser = ArgumentParser(description="Print and export ISIC 2020 Optuna hyperparameter search results.")
    parser.add_argument(
        "--experiment-dirs",
        nargs="+",
        type=Path,
        default=None,
        help=(
            "Experiment output directories to export. Each can be either the experiment "
            "directory or an optuna subdirectory. Defaults to the active ISIC 2020 OUTDIR."
        ),
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Export every outputs/isic2020_* directory that contains an ISIC 2020 Optuna study DB.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Root used with --discover. Defaults to outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory where exported CSV files will be written. Defaults to the active "
            "experiment optuna directory for a single experiment, or outputs/isic2020_exports "
            "when exporting several experiments."
        ),
    )
    return parser.parse_args()


def normalize_experiment_dir(path: Path) -> tuple[Path, Path]:
    path = path.expanduser()
    if (path / "optuna_study.db").exists():
        return path.parent, path

    for optuna_dir_name in OPTUNA_DIR_NAMES:
        optuna_dir = path / optuna_dir_name
        if (optuna_dir / "optuna_study.db").exists():
            return path, optuna_dir

    searched = ", ".join(str(path / name) for name in OPTUNA_DIR_NAMES)
    raise FileNotFoundError(f"No optuna_study.db found in {path} or any of: {searched}")


def discover_experiment_dirs(outputs_root: Path) -> list[Path]:
    candidates = []
    for path in sorted(outputs_root.glob(DEFAULT_DISCOVER_PATTERN)):
        if any((path / name / "optuna_study.db").exists() for name in OPTUNA_DIR_NAMES):
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(
            f"No ISIC 2020 studies found under {outputs_root} matching {DEFAULT_DISCOVER_PATTERN}"
        )
    return candidates


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_backbone(experiment_dir: Path, metadata: dict) -> str | None:
    name = experiment_dir.name
    dataset = metadata.get("dataset", "isic2020")
    target = metadata.get("target")

    if target:
        prefix = f"{dataset}_{target}_"
        if name.startswith(prefix):
            return name[len(prefix) :]

    parts = name.split("_")
    return parts[-1] if parts else None


def load_study(optuna_dir: Path) -> optuna.Study:
    db_path = optuna_dir / "optuna_study.db"
    storage = f"sqlite:///{db_path}"
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        raise RuntimeError(f"No studies found in {db_path}")
    if len(summaries) > 1:
        study_names = [summary.study_name for summary in summaries]
        raise RuntimeError(f"Expected one study in {db_path}, found: {study_names}")
    return optuna.load_study(study_name=summaries[0].study_name, storage=storage)


def infer_head_type(optuna_dir: Path, final_metrics: dict | None = None) -> str:
    if final_metrics and final_metrics.get("head_type"):
        return final_metrics["head_type"]
    if optuna_dir.name == "optuna_deep_mlp":
        return "deep_mlp"
    return "linear"


def state_counts_as_columns(trials_df: pd.DataFrame) -> dict:
    counts = trials_df["state"].value_counts(dropna=False).to_dict()
    return {f"state_{state.lower()}": count for state, count in counts.items()}


def build_best_row(
    experiment_dir: Path,
    optuna_dir: Path,
    study: optuna.Study,
    trials_df: pd.DataFrame,
) -> dict:
    metadata = load_json(experiment_dir / "dataset_metadata.json")
    final_metrics = load_json(optuna_dir / "final_test_metrics.json")
    test_metrics = final_metrics.get("test", {})
    best_trial = study.best_trial
    head_type = infer_head_type(optuna_dir, final_metrics)

    row = {
        "experiment": experiment_dir.name,
        "experiment_dir": str(experiment_dir),
        "optuna_dir": str(optuna_dir),
        "study_name": study.study_name,
        "head_type": head_type,
        "dataset": metadata.get("dataset"),
        "target": metadata.get("target"),
        "backbone": infer_backbone(experiment_dir, metadata),
        "n_trials": len(trials_df),
        "best_trial_number": best_trial.number,
        "best_value": best_trial.value,
        "selection_name": best_trial.user_attrs.get("selection_name")
        or final_metrics.get("selection_name"),
        "best_epoch": best_trial.user_attrs.get("best_epoch"),
        "final_trial_number": final_metrics.get("trial"),
        "final_val_metric": final_metrics.get("val_metric"),
        "test_loss": test_metrics.get("loss"),
        "test_accuracy": test_metrics.get("accuracy"),
        "test_macro_f1": test_metrics.get("macro_f1"),
        "test_balanced_accuracy": test_metrics.get("balanced_accuracy"),
        "class_count": len(final_metrics.get("class_names") or metadata.get("class_names") or []),
    }
    row.update(state_counts_as_columns(trials_df))

    for key, value in best_trial.params.items():
        row[f"param_{key}"] = value

    return row


def print_study_summary(row: dict, study: optuna.Study) -> None:
    print(f"\nExperiment: {row['experiment']}")
    print(f"  study_name: {row['study_name']}")
    print(f"  target: {row['target']}")
    print(f"  backbone: {row['backbone']}")
    print(f"  head_type: {row['head_type']}")
    print(f"  trials: {row['n_trials']}")
    print(f"  best_trial: {row['best_trial_number']}")
    print(f"  best_value: {row['best_value']:.6f}")
    print(f"  selection_name: {row['selection_name']}")
    print(f"  best_epoch: {row['best_epoch']}")
    print("  metrics:")
    if row.get("test_accuracy") is not None:
        print(f"    accuracy: {row['test_accuracy']:.6f}")
    if row.get("test_macro_f1") is not None:
        print(f"    macro_f1: {row['test_macro_f1']:.6f}")
    if row.get("test_balanced_accuracy") is not None:
        print(f"    balanced_accuracy: {row['test_balanced_accuracy']:.6f}")
    print("  params:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")


def build_trials_df(experiment_dir: Path, optuna_dir: Path, study: optuna.Study) -> pd.DataFrame:
    metadata = load_json(experiment_dir / "dataset_metadata.json")
    final_metrics = load_json(optuna_dir / "final_test_metrics.json")
    trials_df = study.trials_dataframe().copy()
    trials_df.insert(0, "experiment", experiment_dir.name)
    trials_df.insert(1, "head_type", infer_head_type(optuna_dir, final_metrics))
    trials_df.insert(2, "dataset", metadata.get("dataset"))
    trials_df.insert(3, "target", metadata.get("target"))
    trials_df.insert(4, "backbone", infer_backbone(experiment_dir, metadata))
    return trials_df


def build_best_params_metrics_df(best_rows: list[dict]) -> pd.DataFrame:
    rows = []
    for row in best_rows:
        concise_row = {
            "experiment": row.get("experiment"),
            "dataset": row.get("dataset"),
            "target": row.get("target"),
            "backbone": row.get("backbone"),
            "head_type": row.get("head_type"),
            "best_trial_number": row.get("best_trial_number"),
            "selection_name": row.get("selection_name"),
            "best_value": row.get("best_value"),
            "best_epoch": row.get("best_epoch"),
            "accuracy": row.get("test_accuracy"),
            "macro_f1": row.get("test_macro_f1"),
            "balanced_accuracy": row.get("test_balanced_accuracy"),
        }
        for key, value in row.items():
            if key.startswith("param_"):
                concise_row[key] = value
        rows.append(concise_row)

    df = pd.DataFrame(rows)
    param_columns = sorted(column for column in df.columns if column.startswith("param_"))
    metric_columns = [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
    ]
    metadata_columns = [
        "experiment",
        "dataset",
        "target",
        "backbone",
        "head_type",
        "best_trial_number",
        "selection_name",
        "best_value",
        "best_epoch",
    ]
    ordered_columns = [
        column
        for column in metadata_columns + metric_columns + param_columns
        if column in df.columns
    ]
    return df.loc[:, ordered_columns]


def export_results(experiment_dirs: list[Path], output_dir: Path) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    all_trials = []
    best_rows = []

    for raw_dir in experiment_dirs:
        experiment_dir, optuna_dir = normalize_experiment_dir(raw_dir)
        study = load_study(optuna_dir)
        trials_df = build_trials_df(experiment_dir, optuna_dir, study)
        best_row = build_best_row(experiment_dir, optuna_dir, study, trials_df)

        print_study_summary(best_row, study)

        all_trials.append(trials_df)
        best_rows.append(best_row)

    all_trials_df = pd.concat(all_trials, ignore_index=True)
    best_trials_df = pd.DataFrame(best_rows).sort_values(
        by=["target", "backbone", "head_type", "experiment"]
    ).reset_index(drop=True)
    best_params_metrics_df = build_best_params_metrics_df(best_rows).sort_values(
        by=["target", "backbone", "head_type", "experiment"]
    ).reset_index(drop=True)

    trials_csv_path = output_dir / "isic2020_optuna_trials.csv"
    best_csv_path = output_dir / "isic2020_optuna_best_trials.csv"
    best_params_metrics_csv_path = output_dir / "isic2020_best_params_metrics.csv"

    all_trials_df.to_csv(trials_csv_path, index=False)
    best_trials_df.to_csv(best_csv_path, index=False)
    best_params_metrics_df.to_csv(best_params_metrics_csv_path, index=False)

    return trials_csv_path, best_csv_path, best_params_metrics_csv_path


def resolve_experiment_dirs(args) -> list[Path]:
    if args.discover:
        return discover_experiment_dirs(args.outputs_root)
    if args.experiment_dirs:
        return args.experiment_dirs
    return [OUTDIR]


def resolve_output_dir(args, experiment_dirs: list[Path]) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    if len(experiment_dirs) == 1:
        _, optuna_dir = normalize_experiment_dir(experiment_dirs[0])
        return optuna_dir
    return args.outputs_root / "isic2020_exports"


def main():
    args = parse_args()
    experiment_dirs = resolve_experiment_dirs(args)
    output_dir = resolve_output_dir(args, experiment_dirs)
    trials_csv_path, best_csv_path, best_params_metrics_csv_path = export_results(
        experiment_dirs,
        output_dir,
    )

    print(f"\nSaved full trials CSV to: {trials_csv_path}")
    print(f"Saved best-trials CSV to: {best_csv_path}")
    print(f"Saved best-params metrics CSV to: {best_params_metrics_csv_path}")


if __name__ == "__main__":
    main()
