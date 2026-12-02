import json
import os

def read_json(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Config file not found at: {json_path}")

    with open(json_path, "r") as f:
        json_data = json.load(f)

    run_name = os.path.splitext(os.path.basename(json_path))[0]
    path = json_data["path"]
    number_of_simulations_per_chunk = json_data["number_of_simulations_per_chunk"]
    number_of_chunks = json_data["number_of_chunks"]
    seed = json_data["seed"]
    parameter_configs = json_data["parameter_configs"]
    proton_cutoff = json_data["proton_cutoff"]

    return run_name, path, number_of_simulations_per_chunk, number_of_chunks, seed, parameter_configs, proton_cutoff