import numpy as np
import gpjax as gpx
from tqdm import tqdm
from scipy.stats import norm
from matplotlib import pyplot as plt
import tueplots

c1 = tueplots.constants.color.palettes.tue_plot[0]


def inference(
    posterior_model, A_test, T_test, S_test, batch_size_A=None, batch_size_T=None
):
    r"""Perform inference with optional batching along A and T domains.

    Args:
        posterior_model: Model to infer with.
        A_test: Test inputs on domain A.
        T_test: Test inputs on domain T.
        S_test: Test inputs on domain S.
        batch_size_A: If not None, process A_test in batches of this size.
        batch_size_T: If not None, process T_test in batches of this size.

    Returns:
        Tuple of predictive mean and standard deviation,
        both numpy arrays (in RAM) of shape (n_A, n_T, n_S)
    """
    n_A = A_test.shape[0]
    n_T = len(T_test)
    n_S = len(S_test)

    predictive_mean = np.empty((n_A, n_T, n_S), dtype=np.float64)
    predictive_std = np.empty((n_A, n_T, n_S), dtype=np.float64)

    b_A = batch_size_A if batch_size_A is not None else n_A
    b_T = batch_size_T if batch_size_T is not None else n_T

    range_A = range(0, n_A, b_A)
    range_T = range(0, n_T, b_T)

    # Batch along T_test
    with tqdm(total=len(range_A) * len(range_T)) as pbar:
        for t_start in range_T:
            t_end = min(t_start + b_T, n_T)
            T_batch = T_test[t_start:t_end]

            X_batch = gpx.cartesian_concatenation(T_batch, S_test)

            # Batch along A_test
            for a_start in range_A:
                a_end = min(a_start + b_A, n_A)
                A_batch = A_test[a_start:a_end]

                pred_dist = posterior_model.predict(
                    A_batch,
                    X_batch,
                    return_covariance_type="diagonal",
                    jitter=1e-9,
                    use_cached_functionals=True,
                )
                # Move to normal RAM
                mean_batch = np.array(pred_dist.mean).reshape((-1, len(T_batch), n_S))
                var_batch = np.array(pred_dist.variance).reshape(
                    (-1, len(T_batch), n_S)
                )

                # Reshape and assign directly to the pre-allocated slices
                predictive_mean[a_start:a_end, t_start:t_end] = mean_batch

                predictive_std[a_start:a_end, t_start:t_end] = np.sqrt(var_batch)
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
    mean_dims = [i for i in range(3) if i not in keepdims]
    mean = np.mean(squared_errors, axis=mean_dims)
    return np.sqrt(mean)


def plot_RMSE(ground_truth, predictions, T, S, labels):
    if not isinstance(predictions, list):
        predictions = [predictions]
    if not isinstance(labels, list):
        labels = [labels]
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2], hspace=0.3)

    ax_a = fig.add_subplot(gs[:, 0])  # Left: full figure height
    ax_t = fig.add_subplot(gs[0, 1])  # Top right
    ax_s = fig.add_subplot(gs[1, 1])  # Bottom right
    rmse_t = np.array(
        [RMSE(ground_truth, prediction, keepdims=[1]) for prediction in predictions]
    ).T
    rmse_s = np.array(
        [RMSE(ground_truth, prediction, keepdims=[2]) for prediction in predictions]
    ).T
    rmse_a = np.array(
        [RMSE(ground_truth, prediction, keepdims=[0]) for prediction in predictions]
    ).T

    ax_a.boxplot(rmse_a, patch_artist=True, boxprops=dict(facecolor=c1), label=labels)
    # ax_a.set_xticks(range(len(predictions)))
    ax_a.set_xticklabels(labels, rotation=45, ha="right")
    ax_a.set_ylim(0, None)
    ax_a.set_title("RMSE over configurations", weight="bold")
    ax_a.set_ylabel("RMSE")
    ax_a.legend()

    ax_t.plot(T, rmse_t, label=labels)
    ax_t.set_title("RMSE over time", weight="bold")
    ax_t.set_ylim(0, None)
    ax_t.set_xlabel("T")
    ax_t.set_ylabel("RMSE")
    ax_t.legend()

    ax_s.plot(S, rmse_s, label=labels)
    ax_s.set_ylim(0, None)
    ax_s.set_title("RMSE over space", weight="bold")
    ax_s.set_xlabel("S")
    ax_s.set_ylabel("RMSE")
    ax_s.legend()

    fig.tight_layout()
    fig.show()


def plot_difficulty_vs_error(trajectories_test, trajectories_train, means, labels):
    if not isinstance(means, list):
        means = [means]
    if not isinstance(labels, list):
        labels = [labels]
    test_ics = trajectories_test[:, 0, ::4][:, None, :]
    train_ics = trajectories_train[:, 0, :][None, :, :]
    rmse_test_train = RMSE(test_ics, train_ics, keepdims=(0, 1))
    sample_difficulty = rmse_test_train.min(axis=1)
    for mean, label in zip(means, labels):
        sample_RMSE = RMSE(trajectories_test, mean, keepdims=[0])
        plt.scatter(sample_difficulty, sample_RMSE, marker="x", label=label)
    plt.tight_layout()
    plt.xlabel("Min RMSE between test IC and train ICs")
    plt.ylabel("RMSE between test trajectory and prediction")
    plt.xlim(0, None)
    plt.ylim(0, None)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()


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


def plot_calibration_curve(ground_truth, predicted_means, predicted_stds, labels):
    if not isinstance(predicted_means, list):
        predicted_means = [predicted_means]
    if not isinstance(predicted_stds, list):
        predicted_stds = [predicted_stds]
    if not isinstance(labels, list):
        labels = [labels]
    conf_levels = np.linspace(0.01, 0.99, 50)

    z_threshold = norm.ppf(0.5 + conf_levels / 2)

    for mean, std, label in zip(predicted_means, predicted_stds, labels):
        absolute_error = np.abs(ground_truth - mean)
        std = np.clip(std, 1e-10, None)

        coverage = np.array([np.mean(absolute_error / std <= z) for z in z_threshold])
        plt.plot(conf_levels, coverage, label=label)
    plt.title("Calibration curve", weight="bold")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.xlabel("Predicted Confidence Level")
    plt.ylabel("Empirical Coverage")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def CRPS(ground_truth, predicted_mean, predicted_std):
    gt = ground_truth.flatten()
    mean = predicted_mean.flatten()
    std = predicted_std.flatten()
    std = np.maximum(std, 1e-10)
    z = (gt - mean) / std
    phi = norm.pdf(z)
    CRPS = std * (z * (2 * phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))
    return CRPS
