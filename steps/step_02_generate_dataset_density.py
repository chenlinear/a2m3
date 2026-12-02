import csv
import json
import os
import sys

import numpy as np
import pandas as pd

# a2m3, the folder above steps/, goes first on sys.path so that src can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulate.get_simulate_am3 import get_am3, simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon

def get_done_simulation_ids(log_path):
    if not os.path.exists(log_path):
        return set()
    with open(log_path, "r") as f:
        return {int(line.strip()) for line in f if line.strip()}

def simulate_and_save(
    dataset_label_path,
    dataset_density_csv_path,
    log_path,
    chunk_id,
    number_of_simulations_per_chunk,
    roton_cutoff
):
    dataset_label = pd.read_parquet(dataset_label_path)
    done_simulation_ids = get_done_simulation_ids(log_path)

    for idx_in_chunk in range(number_of_simulations_per_chunk):
        simulation_id = chunk_id * number_of_simulations_per_chunk + idx_in_chunk
        if simulation_id in done_simulation_ids:
            continue
        with open(log_path, "a") as f:
            f.write(f"{simulation_id}\n")

        dataset_label_simulation_id = dataset_label.iloc[idx_in_chunk]
        # simulate_am3() might crash the kernel, next time we skip this simulation_id that caused the crash
        result_am3 = simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon(
            am3=am3,
            mag_field=dataset_label_simulation_id["mag_field"],
            radius=dataset_label_simulation_id["radius"],
            pp_target_proton_density=dataset_label_simulation_id["pp_target_proton_density"],
            proton_injection_luminosity=dataset_label_simulation_id["proton_injection_luminosity"],
            proton_cutoff=proton_cutoff,
            proton_min_energy=dataset_label_simulation_id["proton_min_energy"],
            proton_max_energy_min_energy_ratio=dataset_label_simulation_id["proton_max_energy_min_energy_ratio"],
            proton_spectral_index=dataset_label_simulation_id["proton_spectral_index"],
            electron_injection_luminosity=dataset_label_simulation_id["electron_injection_luminosity"],
            electron_temperature=dataset_label_simulation_id["electron_temperature"],
            photon_injection_luminosity=dataset_label_simulation_id["photon_injection_luminosity"],
            photon_temperature=dataset_label_simulation_id["photon_temperature"]
        )

        neutrino_density = result_am3.get_neutrinos()
        photon_density = result_am3.get_photons()

        # we have to check if file exists before opening the file, because `with open` creates the file
        file_exists = os.path.isfile(dataset_density_csv_path)
        with open(dataset_density_csv_path, mode="a", newline="") as f:
            csv_header = ["simulation_id", "neutrino_density", "photon_density"]
            writer = csv.DictWriter(f, fieldnames=csv_header)
            if not file_exists:
                writer.writeheader()

            writer.writerow({
                "simulation_id": simulation_id,
                "neutrino_density": json.dumps(neutrino_density.tolist()),
                "photon_density": json.dumps(photon_density.tolist())
            })

    os.remove(log_path)

def csv2parquet(dataset_density_csv_path, dataset_density_parquet_path):
    df = pd.read_csv(dataset_density_csv_path)
    df["neutrino_density"] = df["neutrino_density"].apply(json.loads)
    df["photon_density"] = df["photon_density"].apply(json.loads)
    df.to_parquet(dataset_density_parquet_path, index=False)

    os.remove(dataset_density_csv_path)

if __name__ == "__main__":
    dataset_label_dir = sys.argv[1]
    dataset_density_dir = sys.argv[2]
    number_of_simulations_per_chunk = int(sys.argv[3])
    proton_cutoff = sys.argv[4]
    start_chunk_id = int(sys.argv[5])
    end_chunk_id = int(sys.argv[6])

    am3 = get_am3()
    for chunk_id in range(start_chunk_id, end_chunk_id+1):
        dataset_label_path = os.path.join(dataset_label_dir, f"{chunk_id}.parquet")
        dataset_density_csv_path = os.path.join(dataset_density_dir, f"{chunk_id}.csv")
        log_path = os.path.join(dataset_density_dir, f"{chunk_id}.log")
        dataset_density_parquet_path = os.path.join(dataset_density_dir, f"{chunk_id}.parquet")

        if os.path.exists(dataset_density_parquet_path):
            continue
        simulate_and_save(dataset_label_path, dataset_density_csv_path, log_path, chunk_id, number_of_simulations_per_chunk, proton_cutoff)
        csv2parquet(dataset_density_csv_path, dataset_density_parquet_path)