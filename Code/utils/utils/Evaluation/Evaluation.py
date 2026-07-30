import numpy as np
from tqdm import tqdm


def inference(model, P_test, X_test, batch_size_P=None, batch_size_X=None):
    r"""Perform inference with optional batching along P and X domains.

    Args:
        model: Model to infer with.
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

                pred_dist = model.predict(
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
