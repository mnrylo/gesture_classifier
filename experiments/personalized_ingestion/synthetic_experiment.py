from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import train_test_split

from experiments.personalized_ingestion.data import Episode, load_episodes
from experiments.personalized_ingestion.models import (
    DTWKNNClassifier,
    build_feature_matrix,
    build_logistic_model,
)


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 42
    hard_fraction: float = 0.25
    min_cycles: int = 2
    max_cycles: int = 6
    g4_probability: float = 0.35
    synthetic_test_size: int = 60
    repetitions: int = 10
    generator_version: str = "eating_semantic_v2"


def gesture_runs(sequence: list[str]) -> list[tuple[str, int]]:
    if not sequence:
        return []
    runs, current, length = [], sequence[0], 1
    for gesture in sequence[1:]:
        if gesture == current:
            length += 1
        else:
            runs.append((current, length))
            current, length = gesture, 1
    runs.append((current, length))
    return runs


def empirical_run_lengths(episodes: list[Episode]) -> dict[str, list[int]]:
    lengths: dict[str, list[int]] = defaultdict(list)
    for episode in episodes:
        for gesture, length in gesture_runs(episode.viterbi_sequence):
            lengths[gesture].append(length)
    return dict(lengths)


def _sample_run(
    gesture: str, lengths: dict[str, list[int]], rng: np.random.Generator
) -> list[str]:
    return [gesture] * max(int(rng.choice(lengths.get(gesture, [1]))), 1)


def generate_eating_sequence(
    lengths: dict[str, list[int]],
    rng: np.random.Generator,
    config: SyntheticConfig,
) -> tuple[list[str], str]:
    """Gera um negativo contrafactual com G3 no nível da sequência Viterbi."""
    sequence = _sample_run("G5", lengths, rng)
    if rng.random() < config.hard_fraction:
        # Uma única ação mão-boca; pode haver água, mas nunca frasco/comprimido.
        sequence.extend(_sample_run("G3", lengths, rng))
        if rng.random() < config.g4_probability:
            sequence.extend(_sample_run("G5", lengths, rng))
            sequence.extend(_sample_run("G4", lengths, rng))
        sequence.extend(_sample_run("G5", lengths, rng))
        return sequence, "hard_single_cycle"

    cycles = int(rng.integers(config.min_cycles, config.max_cycles + 1))
    for _ in range(cycles):
        # Comer: repetições mão-boca (G3), separadas por repouso/transição (G5).
        sequence.extend(_sample_run("G3", lengths, rng))
        sequence.extend(_sample_run("G5", lengths, rng))
        if rng.random() < config.g4_probability:
            sequence.extend(_sample_run("G4", lengths, rng))
            sequence.extend(_sample_run("G5", lengths, rng))
    return sequence, "repeated_eating"


def generate_synthetic_episodes(
    count: int,
    lengths: dict[str, list[int]],
    config: SyntheticConfig,
    seed: int,
    prefix: str,
) -> list[Episode]:
    rng = np.random.default_rng(seed)
    episodes = []
    for index in range(count):
        sequence, profile = generate_eating_sequence(lengths, rng, config)
        episodes.append(
            Episode(
                filename=f"synthetic://{prefix}/{profile}/{index:04d}",
                subject="synthetic",
                target=0,
                sequence_name=f"EATING_{profile}",
                viterbi_sequence=sequence,
            )
        )
    return episodes


def _fit_predict(
    model_name: str, train: list[Episode], test: list[Episode], seed: int
) -> np.ndarray:
    train_targets = np.asarray([episode.target for episode in train])
    if model_name == "logistic":
        train_x, _ = build_feature_matrix(
            [episode.viterbi_sequence for episode in train]
        )
        test_x, _ = build_feature_matrix(
            [episode.viterbi_sequence for episode in test]
        )
        return build_logistic_model(seed).fit(train_x, train_targets).predict(test_x)
    model = DTWKNNClassifier(n_neighbors=3).fit(
        [episode.viterbi_sequence for episode in train], train_targets
    )
    return model.predict([episode.viterbi_sequence for episode in test])


def run_impact_experiment(
    real_episodes: list[Episode],
    synthetic_train_sizes: list[int],
    config: SyntheticConfig,
) -> tuple[pd.DataFrame, list[Episode]]:
    lengths = empirical_run_lengths(real_episodes)
    rows, exported = [], []
    indices = np.arange(len(real_episodes))
    targets = np.asarray([episode.target for episode in real_episodes])

    for repetition in range(config.repetitions):
        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.30,
            stratify=targets,
            random_state=config.seed + repetition,
        )
        real_train = [real_episodes[index] for index in train_idx]
        real_test = [real_episodes[index] for index in test_idx]
        synthetic_test = generate_synthetic_episodes(
            config.synthetic_test_size,
            lengths,
            config,
            config.seed + 10_000 + repetition,
            f"test_r{repetition}",
        )
        if repetition == 0:
            exported.extend(synthetic_test)

        max_size = max(synthetic_train_sizes, default=0)
        synthetic_pool = generate_synthetic_episodes(
            max_size,
            lengths,
            config,
            config.seed + 20_000 + repetition,
            f"train_r{repetition}",
        )
        if repetition == 0:
            exported.extend(synthetic_pool)

        for size in synthetic_train_sizes:
            synthetic_train = synthetic_pool[:size]
            train, test = real_train + synthetic_train, real_test + synthetic_test
            test_targets = np.asarray([episode.target for episode in test])

            for model_name in ("logistic", "dtw"):
                predictions = _fit_predict(
                    model_name, train, test, config.seed + repetition
                )
                real_predictions = predictions[: len(real_test)]
                synthetic_predictions = predictions[len(real_test) :]
                real_targets = targets[test_idx]
                rows.append(
                    {
                        "repetition": repetition,
                        "model": model_name,
                        "synthetic_training_examples": size,
                        "real_balanced_accuracy": balanced_accuracy_score(
                            real_targets, real_predictions
                        ),
                        "real_sensitivity": recall_score(
                            real_targets, real_predictions, pos_label=1
                        ),
                        "real_specificity": recall_score(
                            real_targets, real_predictions, pos_label=0
                        ),
                        "synthetic_eating_specificity": float(
                            np.mean(synthetic_predictions == 0)
                        ),
                        "synthetic_false_positive_rate": float(
                            np.mean(synthetic_predictions == 1)
                        ),
                        "combined_balanced_accuracy": balanced_accuracy_score(
                            test_targets, predictions
                        ),
                    }
                )
    return pd.DataFrame(rows), exported


def summarize_and_plot(history: pd.DataFrame, output_dir: Path) -> Path:
    summary = (
        history.groupby(["model", "synthetic_training_examples"], as_index=False)
        .agg(
            eating_specificity=("synthetic_eating_specificity", "mean"),
            eating_specificity_std=("synthetic_eating_specificity", "std"),
            real_balanced_accuracy=("real_balanced_accuracy", "mean"),
            real_balanced_accuracy_std=("real_balanced_accuracy", "std"),
            real_sensitivity=("real_sensitivity", "mean"),
        )
    )
    summary.to_csv(output_dir / "impact_summary.csv", index=False)
    labels = {"logistic": "Regressão logística", "dtw": "DTW/k-NN"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    specifications = (
        ("eating_specificity", "eating_specificity_std", "Especificidade nos sintéticos"),
        (
            "real_balanced_accuracy",
            "real_balanced_accuracy_std",
            "Balanced accuracy nos episódios reais",
        ),
    )
    for model_name, group in summary.groupby("model"):
        group = group.sort_values("synthetic_training_examples")
        x = group["synthetic_training_examples"].to_numpy()
        for ax, (metric, deviation, title) in zip(axes, specifications):
            mean = group[metric].to_numpy()
            std = group[deviation].fillna(0).to_numpy()
            ax.plot(x, mean, marker="o", label=labels[model_name])
            ax.fill_between(x, mean - std, mean + std, alpha=0.15)
            ax.set_title(title)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.25)
            ax.set_xlabel("Negativos sintéticos no treinamento")
            ax.legend()
    fig.tight_layout()
    path = output_dir / "synthetic_impact.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--subject", default="subject01")
    parser.add_argument(
        "--synthetic-train-sizes", nargs="+", type=int, default=[0, 5, 10, 20, 40, 80]
    )
    parser.add_argument("--synthetic-test-size", type=int, default=60)
    parser.add_argument("--hard-fraction", type=float, default=0.25)
    parser.add_argument("--min-cycles", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=6)
    parser.add_argument("--g4-probability", type=float, default=0.35)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="experiments/personalized_ingestion/synthetic_results/eating_g3",
    )
    args = parser.parse_args()
    if not 0 <= args.hard_fraction <= 1 or not 0 <= args.g4_probability <= 1:
        raise ValueError("As probabilidades devem estar entre 0 e 1.")
    config = SyntheticConfig(
        seed=args.seed,
        hard_fraction=args.hard_fraction,
        min_cycles=args.min_cycles,
        max_cycles=args.max_cycles,
        g4_probability=args.g4_probability,
        synthetic_test_size=args.synthetic_test_size,
        repetitions=args.repetitions,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.results_json, args.subject)
    sizes = sorted(set(args.synthetic_train_sizes))
    history, synthetic = run_impact_experiment(episodes, sizes, config)
    history.to_csv(output_dir / "impact_repetitions.csv", index=False)
    synthetic_path = output_dir / "synthetic_sequences.jsonl"
    with synthetic_path.open("w", encoding="utf-8") as stream:
        for episode in synthetic:
            stream.write(json.dumps(asdict(episode), ensure_ascii=False) + "\n")
    plot_path = summarize_and_plot(history, output_dir)
    metadata = {
        "source_results_json": args.results_json,
        "subject": args.subject,
        "generator_assumption": (
            "G1=abrir frasco, G2=pegar comprimido, G3=levar à boca, "
            "G4=tomar água, G5=repouso/transição. Alimentação sintética não "
            "contém G1/G2; contém G3 repetido e G4 opcional. Ainda é um "
            "contrafactual Viterbi, não uma simulação inercial validada."
        ),
        "config": asdict(config),
        "synthetic_train_sizes": sizes,
        "artifacts": {
            "synthetic_dataset": str(synthetic_path),
            "repetitions": str(output_dir / "impact_repetitions.csv"),
            "summary": str(output_dir / "impact_summary.csv"),
            "plot": str(plot_path),
        },
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
