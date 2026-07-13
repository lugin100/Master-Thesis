import numpy as np
from tqdm import tqdm
from scipy.stats import norm


def inference(posterior_model, A_test, B_test, batch_size_A=None, batch_size_B=None):
    r"""Perform inference with optional batching along A and T domains.

    Args:
        posterior_model: Model to infer with.
        A_test: Test inputs on domain A.
        B_test: Test inputs on domain B.
        batch_size_A: If not None, process A_test in batches of this size.
        batch_size_B: If not None, process B_test in batches of this size.

    Returns:
        Tuple of predictive mean and standard deviation,
        both numpy arrays (in RAM) of shape (n_A, n_B)
    """
    n_A = len(A_test)
    n_B = len(B_test)

    predictive_mean = np.empty((n_A, n_B), dtype=np.float64)
    predictive_std = np.empty((n_A, n_B), dtype=np.float64)

    b_A = batch_size_A if batch_size_A is not None else n_A
    b_B = batch_size_B if batch_size_B is not None else n_B

    range_A = range(0, n_A, b_A)
    range_B = range(0, n_B, b_B)

    # Batch along B_test
    with tqdm(total=len(range_A) * len(range_B)) as pbar:
        for b_start in range_B:
            b_end = min(b_start + b_B, n_B)
            B_batch = B_test[b_start:b_end]
            # Batch along A_test
            for a_start in range_A:
                a_end = min(a_start + b_A, n_A)
                A_batch = A_test[a_start:a_end]

                pred_dist = posterior_model.predict(
                    A_batch,
                    B_batch,
                    return_covariance_type="diagonal",
                    jitter=1e-9,
                    use_cached_functionals=True,
                )
                # Move to normal RAM
                mean_batch = np.array(pred_dist.mean).reshape((-1, len(B_batch)))
                var_batch = np.array(pred_dist.variance).reshape((-1, len(B_batch)))

                # Reshape and assign directly to the pre-allocated slices
                predictive_mean[a_start:a_end, b_start:b_end] = mean_batch

                predictive_std[a_start:a_end, b_start:b_end] = np.sqrt(var_batch)
                pbar.update(1)

    return predictive_mean, predictive_std


def RMSE(ground_truth, prediction, keepdims=()):
    r"""Compute the RMSE between ground truth and predictions.

    Args:
        ground_truth: Array of shape (n_A, n_T, n_S)
        prediction: Array of shape (n_A, n_T, n_S)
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
