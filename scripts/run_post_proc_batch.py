import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import json
import traceback
from typing import List, Dict, Any, Optional
from tqdm import tqdm

import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient

from src.postprocessing.postproc_runner import PostProcessingExperimentRunner
from src.postprocessing.postproc_metrics import results_dict_to_row


TEST_PATH = "/home/mnrylo/Documents/AnotacaoDataset2/labeled_output"
GLOBAL_OUTPUT_SUMMARY = "./output/postproc_summary_all_experiments.csv"


def debug_list_runs(experiment_name: str) -> None:
    """
    Lista as runs disponíveis em um experimento MLflow.
    Útil para depuração.
    """
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        print(f"[ERROR] Experimento '{experiment_name}' não encontrado.")
        return

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        output_format="pandas"
    )

    if runs.empty:
        print(f"[INFO] Nenhuma run encontrada no experimento '{experiment_name}'.")
        return

    print(f"\n[DEBUG] Experimento: {experiment_name}")
    print("[DEBUG] Colunas disponíveis:")
    print(runs.columns.tolist())

    cols = [c for c in ["run_id", "tags.mlflow.runName", "start_time", "status"] if c in runs.columns]
    if cols:
        print("\n[DEBUG] Runs encontradas:")
        print(runs[cols].head(50))
    else:
        print("\n[DEBUG] Nenhuma das colunas esperadas foi encontrada.")


def list_run_uuids_from_experiment(experiment_name: str) -> List[str]:
    """
    Retorna todos os nomes de run (tags.mlflow.runName) de um experimento.
    """
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experimento MLflow '{experiment_name}' não encontrado.")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        output_format="pandas"
    )

    if runs.empty:
        return []

    if "tags.mlflow.runName" not in runs.columns:
        raise ValueError(
            f"A coluna 'tags.mlflow.runName' não foi encontrada no experimento '{experiment_name}'."
        )

    run_names = runs["tags.mlflow.runName"].dropna().astype(str).unique().tolist()
    return sorted(run_names)


def find_run_in_experiment(experiment_name: str, run_uuid: str):
    """
    Busca a run correta dentro de um experimento MLflow usando o nome da run.
    """
    client = MlflowClient()

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experimento MLflow '{experiment_name}' não encontrado.")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        output_format="pandas"
    )

    if runs.empty:
        raise ValueError(f"Nenhuma run encontrada no experimento '{experiment_name}'.")

    if "tags.mlflow.runName" not in runs.columns:
        raise ValueError(
            "A coluna 'tags.mlflow.runName' não foi encontrada nas runs do MLflow."
        )

    matched = runs[runs["tags.mlflow.runName"] == run_uuid]

    if matched.empty:
        available = runs["tags.mlflow.runName"].dropna().astype(str).tolist()
        raise ValueError(
            f"Run com nome '{run_uuid}' não encontrada no experimento '{experiment_name}'.\n"
            f"Algumas runs disponíveis: {available[:20]}"
        )

    run_row = matched.sort_values("start_time", ascending=False).iloc[0]
    run_id = run_row["run_id"]

    run = client.get_run(run_id)
    return run_id, run


def _safe_parse_json_param(params: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    """
    Tenta converter um parâmetro salvo como string JSON.
    """
    if key not in params:
        return None

    value = params[key]
    if value in [None, "", "None", "null"]:
        return None

    try:
        return json.loads(value)
    except Exception:
        return None


def get_run_params(experiment_name: str, run_uuid: str) -> Dict[str, Any]:
    """
    Obtém os parâmetros relevantes de uma run do MLflow.
    """
    run_id, run = find_run_in_experiment(experiment_name, run_uuid)
    params = run.data.params

    if "frame_length" not in params:
        raise ValueError(f"Parâmetro 'frame_length' não encontrado na run '{run_uuid}'.")

    if "overlap" not in params:
        raise ValueError(f"Parâmetro 'overlap' não encontrado na run '{run_uuid}'.")

    frame_length = int(float(params["frame_length"]))
    overlap = float(params["overlap"])
    batch_size = float(params["batch_size"])
    lstm_units = float(params["lstm_units"])
    dropout = float(params["dropout"])
    features_preset = params["features_preset"]

    normalizer_parameters = _safe_parse_json_param(params, "normalizer")
    filter_parameters = _safe_parse_json_param(params, "filter")

    return {
        "run_id": run_id,
        "run_uuid": run_uuid,
        "frame_length": frame_length,
        "overlap": overlap,
        "batch_size": batch_size,
        "lstm_units": lstm_units,
        "dropout": dropout,
        "features_preset": features_preset,
        "normalizer_parameters": normalizer_parameters,
        "filter_parameters": filter_parameters,
        "params": params,
    }


def log_postproc_to_mlflow(results: Dict[str, Any], run_id: str) -> None:
    """
    Salva métricas e artefatos de pós-processamento na run correta.
    """
    with mlflow.start_run(run_id=run_id):
        row = results_dict_to_row(results)

        for key, value in row.items():
            if key == "experiment_uuid":
                continue

            if isinstance(value, (int, float)):
                mlflow.log_metric(f"posproc_{key}", float(value))

        posproc_dir = f"./output/{results['experiment_uuid']}/posproc"
        if os.path.exists(posproc_dir):
            mlflow.log_artifacts(posproc_dir, artifact_path="posproc")


def process_single_run(
    runner: PostProcessingExperimentRunner,
    experiment_name: str,
    run_uuid: str,
    max_workers: int = 1,
    log_to_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Processa uma única run.
    """
    cfg = get_run_params(
        experiment_name=experiment_name,
        run_uuid=run_uuid,
    )

    print("\n" + "=" * 80)
    print(f"Processing run_uuid: {run_uuid}")
    print(f"MLflow run_id: {cfg['run_id']}")
    print(f"frame_length: {cfg['frame_length']}")
    print(f"overlap: {cfg['overlap']}")
    print(f"normalizer_parameters: {cfg['normalizer_parameters']}")
    print(f"filter_parameters: {cfg['filter_parameters']}")
    print("=" * 80)

    results = runner.run_experiment(
        experiment_uuid=run_uuid,
        frame_length=cfg["frame_length"],
        overlap=cfg["overlap"],
        batch_size=cfg["batch_size"],
        lstm_units=cfg["lstm_units"],
        dropout=cfg["dropout"],
        features_preset=cfg["features_preset"],
        normalizer_parameters=cfg["normalizer_parameters"],
        filter_parameters=cfg["filter_parameters"],
        max_workers=max_workers,
    )

    if log_to_mlflow:
        log_postproc_to_mlflow(results, run_id=cfg["run_id"])

    return results


def main(
    experiment_name: str,
    run_uuids: Optional[List[str]] = None,
    process_all_runs: bool = False,
    max_workers: int = 1,
    log_to_mlflow: bool = True,
) -> pd.DataFrame:
    """
    Executa o pós-processamento para uma lista de runs ou para todas as runs do experimento.
    """
    runner = PostProcessingExperimentRunner(test_path=TEST_PATH)

    if process_all_runs:
        run_uuids = list_run_uuids_from_experiment(experiment_name)

    if not run_uuids:
        raise ValueError(
            "Nenhuma run foi informada. Defina run_uuids ou use process_all_runs=True."
        )

    all_rows = []
    failures = []

    for run_uuid in tqdm(run_uuids):
        try:
            results = process_single_run(
                runner=runner,
                experiment_name=experiment_name,
                run_uuid=run_uuid,
                max_workers=max_workers,
                log_to_mlflow=log_to_mlflow,
            )

            all_rows.append(results_dict_to_row(results))

        except Exception as e:
            print(f"\n[ERROR] Falha ao processar run '{run_uuid}': {e}")
            traceback.print_exc()

            failures.append({
                "run_uuid": run_uuid,
                "error": str(e),
            })

    df = pd.DataFrame(all_rows)

    if not df.empty:
        os.makedirs("./output", exist_ok=True)
        df.to_csv(GLOBAL_OUTPUT_SUMMARY, index=False)

        print("\nResumo final:")
        sort_col = "sequence_f1" if "sequence_f1" in df.columns else df.columns[0]
        print(df.sort_values(sort_col, ascending=False))

    if failures:
        failures_df = pd.DataFrame(failures)
        failures_df.to_csv("./output/postproc_failures.csv", index=False)

        print("\nFalhas encontradas:")
        print(failures_df)

    return df


if __name__ == "__main__":
    experiment_name = "Experiment - 010426"

    # Opção 1: processar runs específicas
    # run_uuids = [
    #     "4e1c484d-7359-4822-b37c-f1200dd13490",
    # ]

    # Opção 2: processar todas as runs do experimento
    run_uuids = None

    main(
        experiment_name=experiment_name,
        run_uuids=run_uuids,
        process_all_runs=True,   # mude para True se quiser processar todas
        max_workers=4,
        log_to_mlflow=False,
    )