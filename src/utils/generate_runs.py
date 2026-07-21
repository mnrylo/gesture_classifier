import json
import copy
import itertools
import sys


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_nested_value(d, dotted_key, value):
    keys = dotted_key.split(".")
    current = d
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def expand_grid(parameters):
    keys = list(parameters.keys())
    values_product = itertools.product(*(parameters[k] for k in keys))
    for values in values_product:
        yield dict(zip(keys, values))


def build_run_name(combo, resolved_features):
    feat_count = len(resolved_features)

    return (
        f"LSTM"
        f"__len{combo['frame_length']}"
        f"__ov{str(combo['overlap']).replace('.', 'p')}"
        f"__feat{feat_count}"
        f"__u{combo['lstm_units']}"
        f"__f{combo['filters']}"
        f"__do{str(combo['dropout']).replace('.', 'p')}"
        f"__bs{combo['batch_size']}"
    )


def generate_runs(base_config_path, grid_config_path):
    base_config = load_json(base_config_path)
    grid_config = load_json(grid_config_path)

    parameters = grid_config["parameters"]
    mapping = grid_config["mapping"]
    feature_sets = grid_config.get("feature_sets", {})

    runs = []

    for combo in expand_grid(parameters):
        config = copy.deepcopy(base_config)

        for logical_key, value in combo.items():
            mapped_paths = mapping.get(logical_key, [])

            if logical_key == "features_preset":
                resolved_value = feature_sets[value]
            else:
                resolved_value = value

            for path in mapped_paths:
                set_nested_value(config, path, resolved_value)

        resolved_features = config["processor_params"]["features"]
        run_name = build_run_name(combo, resolved_features)

        config["run_name"] = run_name
        config["mlflow"]["run_name"] = run_name

        runs.append({
            "run_name": run_name,
            "config": config,
            "combo": combo
        })

    return runs

if __name__ == "__main__":
    runs = generate_runs('./conf/base_lstm.json', './conf/sweep/lstm_grid.json')
    print(runs)
