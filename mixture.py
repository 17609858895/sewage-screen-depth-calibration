"""Statistical functions for conditional detection and the capped endpoint-count likelihood."""
import numpy as np
from scipy.stats import nbinom


def updated_parameters(weight, rate, shape, screen_depth):
    """Equation 2, conditional on a zero at the supplied initial effort."""
    weight, rate, shape, depth = np.broadcast_arrays(weight, rate, shape, screen_depth)
    if not all(np.isfinite(a).all() for a in (weight, rate, shape, depth)):
        raise ValueError("Inputs must be finite.")
    if ((weight < 0) | (weight > 1) | (rate < 0) | (shape <= 0) | (depth < 0)).any():
        raise ValueError("Use a probability weight, nonnegative rates and depths, and positive shape.")
    scale = 1.0 + rate * depth / shape
    log_survival = -shape * np.log1p(rate * depth / shape)
    with np.errstate(divide="ignore"):
        log_numerator = np.log(weight) + log_survival
        log_denominator = np.logaddexp(np.log1p(-weight), log_numerator)
    return np.exp(log_numerator - log_denominator), rate / scale


def detection_probability(weight, rate, shape, screen_depth, remaining_depth):
    posterior, conditional_rate = updated_parameters(weight, rate, shape, screen_depth)
    effort = np.asarray(remaining_depth)
    if not np.isfinite(effort).all() or (effort < 0).any():
        raise ValueError("Remaining depth must be finite and nonnegative.")
    return posterior * -np.expm1(-np.asarray(shape) * np.log1p(conditional_rate * effort / shape))


def capped_count_loss(count, exposure, weight, rate, shape, screen_depth):
    """Mean negative log likelihood; positive counts of three or more are pooled."""
    posterior, conditional_rate = updated_parameters(weight, rate, shape, screen_depth)
    count, exposure = np.broadcast_arrays(count, exposure)
    if not np.isfinite(count).all() or (count < 0).any() or (count != np.floor(count)).any():
        raise ValueError("Counts must be nonnegative integers.")
    if not np.isfinite(exposure).all() or (exposure < 0).any():
        raise ValueError("Exposure must be finite and nonnegative.")
    posterior = np.clip(posterior, 1e-7, 1-1e-7)
    success = 1 / (1 + conditional_rate * exposure / shape)
    zero = np.logaddexp(np.log1p(-posterior), np.log(posterior) + nbinom.logpmf(0, shape, success))
    # The study implementation uses the same lower bound for the pooled upper tail.
    tail = np.log(np.maximum(nbinom.sf(2, shape, success), 1e-6))
    positive = np.log(posterior) + np.where(count < 3, nbinom.logpmf(count, shape, success), tail)
    return float(-np.mean(np.where(count == 0, zero, positive)))
