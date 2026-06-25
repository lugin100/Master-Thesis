import numpy as np
import gpxjax as gpx
from tqdm import tqdm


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

    # Batch along T_test
    for t_start in tqdm(range(0, n_T, b_T)):
        t_end = min(t_start + b_T, n_T)
        T_batch = T_test[t_start:t_end]

        X_batch = gpx.cartesian_concatenation(T_batch, S_test)

        # Batch along A_test
        for a_start in range(0, n_A, b_A):
            a_end = min(a_start + b_A, n_A)
            A_batch = A_test[a_start:a_end]

            batch_results_jax = posterior_model.predict(
                A_batch, X_batch, return_covariance_type="diagonal", jitter=1e-9
            )
            batch_results = np.array(batch_results_jax)

            # Reshape and assign directly to the pre-allocated slices
            # batch_results.mean shape: (n_A_batch, n_T_batch * n_S)
            predictive_mean[a_start:a_end, t_start:t_end] = batch_results.mean.reshape(
                (-1, len(T_batch), n_S)
            )
            predictive_std[a_start:a_end, t_start:t_end] = np.sqrt(
                batch_results.variance
            ).reshape((-1, len(T_batch), n_S))

    return predictive_mean, predictive_std
