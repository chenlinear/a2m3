import numpy as np

def average(a, b, average_type, weight_on_a=None, power_exponent=None):
    assert weight_on_a is None or (0.0 <= weight_on_a <= 1.0), "weight_on_a must be None, or between 0.0 and 1.0"

    if average_type == "rms":
        return np.sqrt((np.square(a) + np.square(b)) / 2.0)
    elif average_type == "arithmetic":
        return (a + b) / 2.0
    elif average_type == "geometric":
        return np.sqrt(a * b)
    elif average_type == "harmonic":
        eps = 1e-3
        return 2.0 / (1.0 / (a + eps) + 1.0 / (b + eps))

    elif average_type == "weighted_rms":
        return np.sqrt(weight_on_a * np.square(a) + (1.0 - weight_on_a) * np.square(b))
    elif average_type == "weighted_arithmetic":
        return weight_on_a * a + (1.0 - weight_on_a) * b

    elif average_type == "power_mean":
        return ((a**power_exponent + b**power_exponent) / 2.0)**(1.0 / power_exponent)
    elif average_type == "log_average_exp_e":
        return np.logaddexp(a, b) - np.log(2.0)
    elif average_type == "log_average_exp_10":
        return np.log10((10**a + 10**b) / 2.0)

    else:
        raise ValueError(
            f"Invalid average type {average_type} provided. Expected one of: "
            "'rms', 'arithmetic', 'geometric', 'harmonic', 'weighted_rms', 'weighted_arithmetic', 'power_mean', 'log_average_exp_e', 'log_average_exp_10'."
        )