import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats.qmc import LatinHypercube

from .utils.read_json import read_json
from .utils.paths import RUNS_DIR

def map_to_range(unit_sample, distribution, low, high):
    if distribution == "linear":
        return low + (high - low) * unit_sample
    elif distribution == "logarithmic":
        log_low, log_high = np.log10(low), np.log10(high)
        return 10**(log_low + (log_high - log_low) * unit_sample)
    else:
        raise ValueError(f"Invalid distribution '{distribution}'. Use 'linear' or 'logarithmic'.")

def hypercube_parameter_sets(number_of_samples, seed, configs):
    active_configs = [c for c in configs if c["distribution"] is not None]
    inactive_configs = [c for c in configs if c["distribution"] is None]

    # when we have inactive configs, number_of_dims to generate the LatinHypercube should match the length of the active_configs
    number_of_dims = len(active_configs)

    # optimization="random-cd": minimize centered discrepancy -> more evenly distributed, but with large number_of_samples it costs too much memory
    sampler = LatinHypercube(d=number_of_dims, seed=seed)
    # have to sample all number_of_samples at once to make sure all samples are in one LatinHypercube, and can't sample by chunk, despite high memory usage
    # have to save as np.float64 despite high memory usage, because the range for our parameters is across several magnitude
    sample = sampler.random(n=number_of_samples)

    data = {"simulation_id": np.arange(number_of_samples, dtype=np.int32)}# less than 21G samples
    for column_index, config in enumerate(active_configs):
        data[config["name"]] = map_to_range(
            sample[:, column_index], 
            config["distribution"], 
            config["low"], 
            config["high"]
        )

    for config in inactive_configs:
        if config["low"] == config["high"]:
            data[config["name"]] = config["low"]
        else:
            raise ValueError(
                f"Parameter '{config['name']}' has distribution=None but "
                f"low ({config['low']}) != high ({config['high']}). "
                f"Please provide a distribution or set low and high to the same value."
            )

    df = pd.DataFrame(data)
    column_order = ["simulation_id"] + [c["name"] for c in configs]
    return df[column_order]

def test_hypercube_parameter_sets():
    _, _, number_of_simulations_per_chunk, number_of_chunks, seed, parameter_configs, _ = read_json(f"{RUNS_DIR}/run_0.json")
    parameter_sets = hypercube_parameter_sets(
        number_of_samples=number_of_simulations_per_chunk * number_of_chunks,
        seed=seed,
        configs=parameter_configs
    )
    print(parameter_sets)

    plt.scatter(parameter_sets["mag_field"], parameter_sets["radius"])
    plt.xscale("log")
    plt.yscale("log")
    plt.show()

    # in a for loop
    random_index = np.random.randint(number_of_simulations_per_chunk * number_of_chunks)

    parameter_set = parameter_sets.iloc[random_index]
    print(
        parameter_set["mag_field"],
        parameter_set["radius"],
        parameter_set["pp_target_proton_density"],
        parameter_set["proton_injection_luminosity"],
        parameter_set["proton_min_energy"],
        parameter_set["proton_max_energy_min_energy_ratio"],
        parameter_set["proton_spectral_index"],
        parameter_set["electron_injection_luminosity"],
        parameter_set["electron_temperature"],
        parameter_set["photon_injection_luminosity"],
        parameter_set["photon_temperature"]
    )