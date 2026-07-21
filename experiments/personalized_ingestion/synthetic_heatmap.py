from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from experiments.personalized_ingestion.data import Episode, load_episodes
from experiments.personalized_ingestion.models import build_feature_matrix


GROUPS = (
    "Não ingestão real",
    "Alimentação sintética",
    "Ingestão real",
)


def load_synthetic_training_pool(path: str | Path, count: int) -> list[Episode]:
    episodes = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            document = json.loads(line)
            if "synthetic://train_r0/" not in document["filename"]:
                continue
            episodes.append(Episode(**document))
    if len(episodes) < count:
        raise ValueError(
            f"Foram solicitados {count} sintéticos, mas apenas "
            f"{len(episodes)} pertencem ao pool de treinamento."
        )
    return episodes[:count]


def prepare_data(
    real: list[Episode], synthetic: list[Episode], top_n: int
) -> tuple[np.ndarray, list[str], np.ndarray, list[int]]:
    real_negative = [episode for episode in real if episode.target == 0]
    real_positive = [episode for episode in real if episode.target == 1]
    ordered = real_negative + synthetic + real_positive
    group_sizes = [len(real_negative), len(synthetic), len(real_positive)]
    group_ids = np.asarray(
        [0] * group_sizes[0] + [1] * group_sizes[1] + [2] * group_sizes[2]
    )
    features, names = build_feature_matrix(
        [episode.viterbi_sequence for episode in ordered]
    )
    means = features.mean(axis=0)
    stds = features.std(axis=0)
    standardized = (features - means) / np.where(stds == 0, 1.0, stds)
    group_means = np.vstack(
        [standardized[group_ids == group].mean(axis=0) for group in range(3)]
    )
    separation = np.ptp(group_means, axis=0)
    varying = np.flatnonzero(stds > 0)
    selected = varying[np.argsort(separation[varying])[::-1]][:top_n]
    return standardized[:, selected], [names[i] for i in selected], group_ids, group_sizes


def plot_episode_heatmap(
    standardized: np.ndarray,
    names: list[str],
    group_sizes: list[int],
    output_dir: Path,
) -> Path:
    path = output_dir / "features_real_plus_synthetic_heatmap.png"
    boundaries = np.cumsum(group_sizes)
    centers = [
        group_sizes[0] / 2,
        group_sizes[0] + group_sizes[1] / 2,
        group_sizes[0] + group_sizes[1] + group_sizes[2] / 2,
    ]
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        standardized,
        cmap="vlag",
        center=0,
        xticklabels=names,
        yticklabels=False,
        cbar_kws={"label": "Valor padronizado"},
        ax=ax,
    )
    for boundary in boundaries[:-1]:
        ax.axhline(boundary, color="black", linewidth=2.5)
    ax.set_yticks(centers)
    ax.set_yticklabels(GROUPS, rotation=0)
    ax.set_title(
        "Atributos após inclusão dos negativos sintéticos\n"
        f"{group_sizes[0]} negativos reais, {group_sizes[1]} sintéticos e "
        f"{group_sizes[2]} positivos reais"
    )
    ax.set_xlabel("Atributos com maior diferença entre os três grupos")
    ax.set_ylabel("Origem e classe dos episódios")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_group_means(
    standardized: np.ndarray,
    names: list[str],
    group_ids: np.ndarray,
    output_dir: Path,
) -> tuple[Path, Path]:
    means = np.vstack(
        [standardized[group_ids == group].mean(axis=0) for group in range(3)]
    )
    csv_path = output_dir / "feature_group_means.csv"
    pd.DataFrame(means, index=GROUPS, columns=names).to_csv(csv_path)

    path = output_dir / "feature_group_means_heatmap.png"
    fig, ax = plt.subplots(figsize=(14, 4.5))
    sns.heatmap(
        means,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        xticklabels=names,
        yticklabels=GROUPS,
        cbar_kws={"label": "Média padronizada do grupo"},
        ax=ax,
    )
    ax.set_title("Média dos atributos por origem e classe")
    ax.set_xlabel("Atributos")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=60)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--subject", default="subject01")
    parser.add_argument("--synthetic-jsonl", required=True)
    parser.add_argument("--synthetic-count", type=int, default=80)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        default=(
            "experiments/personalized_ingestion/synthetic_results/"
            "eating_semantic_v2/heatmaps"
        ),
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    real = load_episodes(args.results_json, args.subject)
    synthetic = load_synthetic_training_pool(
        args.synthetic_jsonl, args.synthetic_count
    )
    standardized, names, group_ids, group_sizes = prepare_data(
        real, synthetic, args.top_n
    )
    episode_path = plot_episode_heatmap(
        standardized, names, group_sizes, output_dir
    )
    means_path, csv_path = plot_group_means(
        standardized, names, group_ids, output_dir
    )
    summary = {
        "real_results_json": args.results_json,
        "synthetic_jsonl": args.synthetic_jsonl,
        "synthetic_count": args.synthetic_count,
        "group_sizes": dict(zip(GROUPS, group_sizes)),
        "selected_features": names,
        "artifacts": [str(episode_path), str(means_path), str(csv_path)],
    }
    (output_dir / "heatmap_config.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

