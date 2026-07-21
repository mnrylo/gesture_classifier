from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from experiments.personalized_ingestion.data import Episode, load_episodes
from experiments.personalized_ingestion.models import (
    DTWKNNClassifier,
    build_feature_matrix,
    build_logistic_model,
)


def _effect_size(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Diferença de médias normalizada pelo desvio global do atributo."""
    positive = features[targets == 1]
    negative = features[targets == 0]
    global_std = features.std(axis=0)
    return np.abs(positive.mean(axis=0) - negative.mean(axis=0)) / (
        global_std + 1e-9
    )


def plot_feature_overview(
    features: np.ndarray,
    targets: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    top_n: int = 20,
) -> list[Path]:
    effects = _effect_size(features, targets)
    varying = np.flatnonzero(features.std(axis=0) > 0)
    ranking = varying[np.argsort(effects[varying])[::-1]]
    selected = ranking[: min(top_n, len(ranking))]

    selected_data = features[:, selected]
    means = selected_data.mean(axis=0)
    stds = selected_data.std(axis=0)
    standardized = (selected_data - means) / np.where(stds == 0, 1.0, stds)
    episode_order = np.argsort(targets, kind="stable")
    ordered_targets = targets[episode_order]
    negative_count = int(np.sum(ordered_targets == 0))
    row_labels = [
        f"N{index + 1:02d}" if target == 0 else f"I{index - negative_count + 1:02d}"
        for index, target in enumerate(ordered_targets)
    ]

    heatmap_path = output_dir / "feature_heatmap.png"
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.heatmap(
        standardized[episode_order],
        cmap="vlag",
        center=0,
        xticklabels=[feature_names[index] for index in selected],
        yticklabels=row_labels,
        ax=ax,
    )
    ax.axhline(negative_count, color="black", linewidth=2.5)
    ax.set_title(
        "Atributos padronizados por episódio\n"
        "Não ingestão no topo; ingestão na parte inferior"
    )
    ax.set_xlabel("Atributos com maior separação entre as classes")
    ax.set_ylabel("Episódios: N = não ingestão, I = ingestão")
    ax.tick_params(axis="x", rotation=60)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    distribution_path = output_dir / "feature_distributions.png"
    top_for_boxplot = selected[: min(10, len(selected))]
    frame = pd.DataFrame(
        features[:, top_for_boxplot],
        columns=[feature_names[index] for index in top_for_boxplot],
    )
    frame["Classe"] = np.where(targets == 1, "Ingestão", "Não ingestão")
    long_frame = frame.melt(
        id_vars="Classe", var_name="Atributo", value_name="Valor"
    )
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.boxplot(
        data=long_frame,
        x="Atributo",
        y="Valor",
        hue="Classe",
        showfliers=False,
        ax=ax,
    )
    ax.set_title("Distribuição dos atributos mais discriminativos")
    ax.tick_params(axis="x", rotation=55)
    fig.tight_layout()
    fig.savefig(distribution_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    ranking_path = output_dir / "feature_ranking.csv"
    pd.DataFrame(
        {
            "feature": [feature_names[index] for index in ranking],
            "standardized_class_difference": effects[ranking],
        }
    ).to_csv(ranking_path, index=False)
    return [heatmap_path, distribution_path, ranking_path]


def _balanced_stream_order(
    episodes: list[Episode], seed: int, initial_per_class: int
) -> tuple[list[int], int]:
    """Cria uma chegada reproduzível, intercalando classes quando possível."""
    rng = np.random.default_rng(seed)
    by_class = {
        label: rng.permutation(
            [index for index, episode in enumerate(episodes) if episode.target == label]
        ).tolist()
        for label in (0, 1)
    }
    if min(map(len, by_class.values())) < initial_per_class:
        raise ValueError("Não há exemplos suficientes para o conjunto inicial.")

    initial = (
        by_class[0][:initial_per_class] + by_class[1][:initial_per_class]
    )
    rng.shuffle(initial)
    remainder = {
        label: by_class[label][initial_per_class:] for label in (0, 1)
    }
    stream: list[int] = []
    turn = 0
    while remainder[0] or remainder[1]:
        label = turn % 2
        if remainder[label]:
            stream.append(remainder[label].pop(0))
        elif remainder[1 - label]:
            stream.append(remainder[1 - label].pop(0))
        turn += 1
    return initial + stream, len(initial)


def simulate_continual_learning(
    episodes: list[Episode],
    seed: int = 42,
    initial_per_class: int = 3,
    selected_feature_indices: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Teste prequential: prevê o próximo evento, recebe a confirmação e retreina.

    O histórico inteiro é preservado. Isso simula a atualização segura proposta,
    sem usar a pontuação ou a decisão do detector anterior.
    """
    order, initial_size = _balanced_stream_order(
        episodes, seed=seed, initial_per_class=initial_per_class
    )
    ordered = [episodes[index] for index in order]
    all_features, _ = build_feature_matrix(
        [episode.viterbi_sequence for episode in ordered]
    )
    if selected_feature_indices is not None:
        all_features = all_features[:, selected_feature_indices]
    targets = np.asarray([episode.target for episode in ordered], dtype=int)

    records = []
    for position in range(initial_size, len(ordered)):
        train = np.arange(position)
        current = np.asarray([position])

        logistic = build_logistic_model(seed)
        logistic.fit(all_features[train], targets[train])
        logistic_probability = float(
            logistic.predict_proba(all_features[current])[0, 1]
        )
        logistic_prediction = int(logistic_probability >= 0.5)

        dtw = DTWKNNClassifier(n_neighbors=3).fit(
            [ordered[index].viterbi_sequence for index in train],
            targets[train],
        )
        dtw_probability = float(
            dtw.predict_proba([ordered[position].viterbi_sequence])[0, 1]
        )
        dtw_prediction = int(dtw_probability >= 0.5)

        records.append(
            {
                "event_number": position + 1,
                "training_examples_before_prediction": position,
                "filename": ordered[position].filename,
                "target": int(targets[position]),
                "logistic_prediction": logistic_prediction,
                "logistic_probability": logistic_probability,
                "dtw_prediction": dtw_prediction,
                "dtw_probability": dtw_probability,
            }
        )

    result = pd.DataFrame(records)
    for model in ("logistic", "dtw"):
        correct = (
            result[f"{model}_prediction"].to_numpy()
            == result["target"].to_numpy()
        ).astype(float)
        result[f"{model}_rolling_accuracy_10"] = (
            pd.Series(correct).rolling(10, min_periods=1).mean()
        )
        balanced = []
        for end in range(1, len(result) + 1):
            matrix = confusion_matrix(
                result["target"].iloc[:end],
                result[f"{model}_prediction"].iloc[:end],
                labels=[0, 1],
            )
            recalls = [
                matrix[label, label] / matrix[label].sum()
                for label in (0, 1)
                if matrix[label].sum() > 0
            ]
            balanced.append(float(np.mean(recalls)))
        result[f"{model}_cumulative_balanced_accuracy"] = balanced
    return result


def plot_learning_evolution(history: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "continual_learning_evolution.png"
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(
        history["training_examples_before_prediction"],
        history["logistic_cumulative_balanced_accuracy"],
        marker="o",
        markersize=3,
        label="Regressão logística",
    )
    axes[0].plot(
        history["training_examples_before_prediction"],
        history["dtw_cumulative_balanced_accuracy"],
        marker="o",
        markersize=3,
        label="DTW/k-NN",
    )
    axes[0].set_ylabel("Balanced accuracy acumulada")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_title(
        "Evolução prequential: prever → confirmar → incorporar ao treinamento"
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        history["training_examples_before_prediction"],
        history["logistic_rolling_accuracy_10"],
        label="Regressão logística",
    )
    axes[1].plot(
        history["training_examples_before_prediction"],
        history["dtw_rolling_accuracy_10"],
        label="DTW/k-NN",
    )
    axes[1].set_xlabel("Quantidade de exemplos confirmados disponíveis")
    axes[1].set_ylabel("Acurácia móvel (10 eventos)")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--subject", default="subject01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-per-class", type=int, default=3)
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument(
        "--exclude-features",
        nargs="+",
        default=[],
        help="Nomes exatos dos atributos que não entrarão na regressão.",
    )
    feature_group.add_argument(
        "--include-features",
        nargs="+",
        help="Se informado, somente estes atributos entrarão na regressão.",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/personalized_ingestion/visualizations",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.results_json, args.subject)
    sequences = [episode.viterbi_sequence for episode in episodes]
    targets = np.asarray([episode.target for episode in episodes], dtype=int)
    features, feature_names = build_feature_matrix(sequences)

    unknown = sorted(
        (
            set(args.exclude_features)
            | set(args.include_features or [])
        )
        - set(feature_names)
    )
    if unknown:
        raise ValueError(f"Atributos desconhecidos: {unknown}")
    if args.include_features:
        selected_names = list(args.include_features)
    else:
        excluded = set(args.exclude_features)
        selected_names = [name for name in feature_names if name not in excluded]
    if not selected_names:
        raise ValueError("A seleção não pode remover todos os atributos.")
    selected_indices = np.asarray(
        [feature_names.index(name) for name in selected_names], dtype=int
    )
    selected_features = features[:, selected_indices]

    artifacts = plot_feature_overview(
        selected_features, targets, selected_names, output_dir
    )
    history = simulate_continual_learning(
        episodes,
        seed=args.seed,
        initial_per_class=args.initial_per_class,
        selected_feature_indices=selected_indices,
    )
    history_path = output_dir / "continual_learning_history.csv"
    history.to_csv(history_path, index=False)
    artifacts.extend(
        [plot_learning_evolution(history, output_dir), history_path]
    )

    summary = {
        "subject": args.subject.lower(),
        "n_episodes": len(episodes),
        "initial_training_examples": args.initial_per_class * 2,
        "stream_order": "deterministic_balanced_interleaving",
        "seed": args.seed,
        "included_features": selected_names,
        "excluded_features": [
            name for name in feature_names if name not in selected_names
        ],
        "note": (
            "A seleção de atributos afeta somente a regressão logística; "
            "DTW usa diretamente a sequência Viterbi completa."
        ),
        "artifacts": [str(path) for path in artifacts],
    }
    summary_path = output_dir / "visualization_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
