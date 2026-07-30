import numpy as np
from scipy.stats import norm


def RMSE(ground_truth, prediction, keepdims=()):
    r"""Compute the RMSE between ground truth and predictions.

    Args:
        ground_truth: Array of shape arbitrary shape
        prediction: Array of same shape as ground_truth
        keepdims: Dimensions over which not to average

    Returns:
        Array of ground_truth.shape[keepdims]
    """
    squared_errors = (ground_truth - prediction) ** 2
    n_dims = ground_truth.ndim
    mean_dims = [i for i in range(n_dims) if i not in keepdims]
    mean = np.mean(squared_errors, axis=mean_dims)
    return np.sqrt(mean)


def difficulty_and_error(trajectories_test, trajectories_train, means):
    if not isinstance(means, list):
        means = [means]
    test_ics = trajectories_test[:, 0, ::4][:, None, :]
    train_ics = trajectories_train[:, 0, :][None, :, :]
    rmse_test_train = RMSE(test_ics, train_ics, keepdims=(0, 1))
    sample_difficulty = rmse_test_train.min(axis=1)
    sample_RMSEs = []
    for mean in means:
        sample_RMSE = RMSE(trajectories_test, mean, keepdims=[0])
        sample_RMSEs.append(sample_RMSE)
    return sample_difficulty, sample_RMSEs


def NLL(ground_truth, predicted_mean, predicted_std):
    r"""Compute the negative log likelihood of the ground truth under the assumption
        of the model's predicted normal distribution.

    Args:
        ground_truth: Array of correct values
        predicted_mean: Array of predicted values
        predicted_std: Array of predicted standard deviations

    Note: All input arrays are flattened and expected to have the same number of elements

    Returns:
        The NLL: $\sum_i \frac{(\text{truth}_i - \text{mean}_i)^2}{2\text{std}^2} + \log(\sqrt{2\pi}\text{std})
    """
    gt = ground_truth.flatten()
    mean = predicted_mean.flatten()
    std = predicted_std.flatten()
    return np.sum(((gt - mean) / std) ** 2) / 2 + np.log(np.sqrt(2 * np.pi) * std)


def compute_calibration(ground_truth, predicted_means, predicted_stds):
    if not isinstance(predicted_means, list):
        predicted_means = [predicted_means]
    if not isinstance(predicted_stds, list):
        predicted_stds = [predicted_stds]
    conf_levels = np.linspace(0.01, 0.99, 50)

    z_threshold = norm.ppf(0.5 + conf_levels / 2)
    coverages = []
    for mean, std in zip(predicted_means, predicted_stds):
        absolute_error = np.abs(ground_truth - mean)
        std = np.clip(std, 1e-10, None)

        coverage = np.array([np.mean(absolute_error / std <= z) for z in z_threshold])
        coverages.append(coverage)
    return conf_levels, coverages


def CRPS(ground_truth, predicted_mean, predicted_std):
    gt = ground_truth.flatten()
    mean = predicted_mean.flatten()
    std = predicted_std.flatten()
    std = np.maximum(std, 1e-10)
    z = (gt - mean) / std
    phi = norm.pdf(z)
    CRPS = std * (z * (2 * phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))
    return CRPS
