import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import jax
    import jax.numpy as jnp
    import exponax as ex
    import gpjax as gpx
    from tqdm import tqdm
    from utils.Plotting import (
        plot_RMSEs,
        plot_calibration_curve,
        save,
    )
    from utils.Evaluation import (
        RMSE,
        CRPS,
        compute_calibration,
    )
    import copy
    from pathlib import Path
    from utils.Model import load_model
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Burgers-Equation/Data"  # for file storage
    return (
        CRPS,
        Path,
        RMSE,
        compute_calibration,
        copy,
        ex,
        gpx,
        jax,
        jnp,
        load_dataset,
        load_model,
        np,
        plot_RMSEs,
        plot_calibration_curve,
        prefix,
        save,
        tqdm,
    )


@app.cell
def _(ex, jnp):
    S_max = 5.0
    n_S = 80
    S = ex.make_grid(1, S_max, n_S).squeeze()

    T_max = 5.0
    n_T = 70
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    return S, T, n_S, n_T


@app.cell
def _(Path, gpx, load_dataset, prefix):
    train_data_path = Path(f"{prefix}/Train-Data/5000-ic-values.npz")
    cond_data_path = Path(f"{prefix}/Conditioning-Data/512-ic-values.npz")
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    P_train, X_train, trajectories_train = load_dataset(train_data_path)
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    D = gpx.SeparableDataset(P_cond, X_cond, trajectories_cond[:, None])

    trajectories_train = trajectories_train.reshape(5000, 14, 20)
    trajectories_test = trajectories_test.reshape(100, 70, 80)
    n_P_test = P_test.shape[0]
    return D, P_test, X_test, n_P_test, trajectories_test


@app.cell
def _(D, Path, gpx, load_model, prefix):
    run_name = "IC-Values-Even-Slower"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood

    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)

    return (cond_posterior,)


@app.cell
def _(Path, jnp, prefix):
    # Reference solution

    def load_GO_prediction():
        path = Path(
            f"{prefix}/Inference-Results/Best-Model_Sparse-Conditioning_Original-Data_No-functionals.npz"
        )
        pred = jnp.load(path)["mean"]
        return pred

    ms = load_GO_prediction()
    ms = jnp.zeros_like(ms)
    return (ms,)


@app.cell
def _(S, T, gpx, jax, jnp):
    evaluation_points = gpx.cartesian_concatenation(T, S)
    nu = 0.1

    def linearized_pde(m):
        k = 2 * jnp.pi * jnp.fft.fftfreq(len(S), d=S[1] - S[0])
        m_s = jnp.fft.ifft(1j * k[None, :] * jnp.fft.fft(m, axis=1), axis=1).real

        m_vals = m.ravel()
        m_s_vals = m_s.ravel()

        def basis(x, i):
            return jnp.zeros_like(x).at[i].set(1.0)

        def functional(u):
            def pde_at(x, m_x, m_s_x):
                e_t = basis(x, 0)
                e_s = basis(x, 1)

                u_x, du_dt = jax.jvp(u, (x,), (e_t,))

                def du_ds_fn(z):
                    return jax.jvp(u, (z,), (basis(z, 1),))[1]

                du_ds, du_dss = jax.jvp(du_ds_fn, (x,), (e_s,))

                return du_dt + m_x * du_ds + m_s_x * u_x - nu * du_dss

            return jax.lax.map(
                lambda args: pde_at(*args),
                (evaluation_points, m_vals, m_s_vals),
                batch_size=200,
            )

        rhs = m_vals * m_s_vals
        y_pde = rhs.reshape(-1, 1)
        return functional, y_pde

    return (linearized_pde,)


@app.cell
def _(copy, linearized_pde):
    def condition_on_pde(model, p, m):
        _model = copy.deepcopy(model)
        L, y = linearized_pde(m)
        _model.condition_on_functional(L, y, vectorize=True, uncertainty=0.1)
        return _model

    return (condition_on_pde,)


@app.cell
def _(
    P_test,
    Path,
    X_test,
    condition_on_pde,
    jnp,
    ms,
    n_P_test,
    n_S,
    n_T,
    np,
    prefix,
    tqdm,
):
    def infer_with_functional(model, name, batch_size_X=None):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        if path.exists():
            print(f"Skipping inference because result {name} already exists.")
            return
        print(f"Running inference for model {name}")
        n_X_test = len(X_test)
        b_X = batch_size_X if batch_size_X is not None else n_X_test
        range_X = range(0, n_X_test, b_X)

        means = np.empty((n_P_test, n_X_test), dtype=np.float64)
        stds = np.empty((n_P_test, n_X_test), dtype=np.float64)

        with tqdm(total=len(P_test) * len(range_X)) as pbar:
            for i, p in enumerate(P_test):
                print(i)
                linearization = ms[i]
                conditioned_model = condition_on_pde(model, p, linearization)
                for x_start in range_X:
                    x_end = min(x_start + b_X, n_X_test)
                    X_batch = X_test[x_start:x_end]

                    pred_dist = conditioned_model(
                        p,
                        return_covariance_type="diagonal",
                        use_cached_functionals=True,
                    )(X_batch)
                    mean_batch = np.array(pred_dist.mean).reshape((-1, len(X_batch)))
                    var_batch = np.array(pred_dist.variance).reshape((-1, len(X_batch)))

                    means[i, x_start:x_end] = mean_batch
                    stds[i, x_start:x_end] = np.sqrt(var_batch)
                    pbar.update(1)

        means = means.reshape(n_P_test, n_T, n_S)
        stds = stds.reshape(n_P_test, n_T, n_S)
        jnp.savez(path, mean=means, std=stds)

    return (infer_with_functional,)


@app.cell
def _(cond_posterior, infer_with_functional):
    infer_with_functional(
        cond_posterior, "PDE_around-previous-prediction_70x80", batch_size_X=None
    )
    return


@app.cell
def _(Path, jnp, prefix):
    means = []
    stds = []
    labels = []

    def load_result(name):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        results = jnp.load(path)
        return results["mean"], results["std"]

    _mean, _std = load_result(
        "Best-Model_Sparse-Conditioning_Original-Data_No-functionals"
    )
    means.append(_mean)
    stds.append(_std)
    labels.append(r"$\tau=\infty$")

    _mean, _std = load_result("PDE_around-previous-prediction_70x80_tau=1")
    means.append(_mean)
    stds.append(_std)
    labels.append(r"$\tau=1$")

    _mean, _std = load_result("PDE_around-previous-prediction_70x80")  # tau=0.1
    means.append(_mean)
    stds.append(_std)
    labels.append(r"$\tau=0.1$")

    _mean, _std = load_result("PDE_around-previous-prediction_70x80_tau=0")
    means.append(_mean)
    stds.append(_std)
    labels.append(r"$\tau=0$")
    return labels, means, stds


@app.cell
def _(RMSE, S, T, labels, means, plot_RMSEs, save, trajectories_test):
    _plot = plot_RMSEs(trajectories_test, means, RMSE, T, S, labels)
    save(_plot, "Experiments/Burgers-Equation/Plots/PDE/RMSE-uncertainty")
    return


@app.cell
def _(
    CRPS,
    compute_calibration,
    labels,
    means,
    plot_calibration_curve,
    save,
    stds,
    trajectories_test,
):
    print("CRPS")
    for label, mean, std in zip(labels, means, stds):
        print(f"{label}: {CRPS(trajectories_test, mean, std).mean():.3f}")

    conf_levels, coverages = compute_calibration(trajectories_test, means, stds)
    _plot = plot_calibration_curve(conf_levels, coverages, labels)
    save(_plot, "Experiments/Burgers-Equation/Plots/PDE/Calibration-uncertainty")
    return


if __name__ == "__main__":
    app.run()
