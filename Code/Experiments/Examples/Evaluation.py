import numpy as np
import gpxjax as gpx
from tqdm import tqdm


def inference(posterior_model, A_test, T_test, S_test, batch_size=None):
    r"""Perform inference.

    Args:
        posterior_model: Model to infer with.
        A_test: Test inputs on domain A.
        X_test: Test inputs on domain X.
        batch_size: If not None, perform inference in batches of A_test.

    Returns:
        Tuple of predictive mean and standard deviation,
        both numpy arrays (in RAM) of shape (n_A, n_T, n_S)
    """
    X_test = gpx.cartesian_concatenation(T_test, S_test)
    if batch_size is None:
        results_jax = posterior_model.predict(
            A_test, X_test, return_covariance_type="diagonal", jitter=1e-9
        )
        results = np.array(results_jax)
    else:
        results_list = []
        n_total = A_test.shape[0]
        for i in tqdm(range(0, n_total, batch_size)):
            end_index = min(i + batch_size, n_total)
            A_batch = A_test[i:end_index]
            batch_results_jax = posterior_model.predict(
                A_batch, X_test, return_covariance_type="diagonal", jitter=1e-9
            )
            results_list.append(np.array(batch_results_jax))
        results = np.concatenate(results_list, axis=0)  # concatenate batches

    predictive_dist = results

    shape = (A_test.shape[0], len(T_test), len(S_test))
    predictive_mean = predictive_dist.mean.reshape(shape)
    predictive_std = np.sqrt(predictive_dist.variance).reshape(shape)
    return predictive_mean, predictive_std
