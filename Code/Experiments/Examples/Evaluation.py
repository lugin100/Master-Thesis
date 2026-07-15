import numpy as np
from tqdm import tqdm
from scipy.stats import norm


def inference(posterior_model, P_test, X_test, batch_size_P=None, batch_size_X=None):
    r"""Perform inference with optional batching along A and T domains.

    Args:
        posterior_model: Model to infer with.
        P_test: Test inputs on domain P.
        X_test: Test inputs on domain X.
        batch_size_P: If not None, process P_test in batches of this size.
        batch_size_X: If not None, process X_test in batches of this size.

    Returns:
        Tuple of predictive mean and standard deviation,
        both numpy arrays (in RAM) of shape (n_P_test, n_X_test)
    """
    # Prepare result containers
    n_P_test = len(P_test)
    n_X_test = len(X_test)

    predictive_mean = np.empty((n_P_test, n_X_test), dtype=np.float64)
    predictive_std = np.empty((n_P_test, n_X_test), dtype=np.float64)

    # parse batch sizes
    b_P = batch_size_P if batch_size_P is not None else n_P_test
    b_X = batch_size_X if batch_size_X is not None else n_X_test

    range_P = range(0, n_P_test, b_P)
    range_X = range(0, n_X_test, b_X)

    # Batch along P_test
    with tqdm(total=len(range_P) * len(range_X)) as pbar:
        for x_start in range_X:
            x_end = min(x_start + b_X, n_X_test)
            X_batch = X_test[x_start:x_end]

            # Batch along P_test
            for p_start in range_P:
                p_end = min(p_start + b_P, n_P_test)
                P_batch = P_test[p_start:p_end]

                pred_dist = posterior_model.predict(
                    P_batch,
                    X_batch,
                    return_covariance_type="diagonal",
                    jitter=1e-9,
                    use_cached_functionals=True,
                )
                # Move to RAM
                mean_batch = np.array(pred_dist.mean).reshape((-1, len(X_batch)))
                var_batch = np.array(pred_dist.variance).reshape((-1, len(X_batch)))

                predictive_mean[p_start:p_end, x_start:x_end] = mean_batch
                predictive_std[p_start:p_end, x_start:x_end] = np.sqrt(var_batch)
                pbar.update(1)

    return predictive_mean, predictive_std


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
