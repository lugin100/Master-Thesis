import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    import exponax as ex
    from pathlib import Path
    import gpjax as gpx
    from utils.Model import load_model
    from Plotting import (
        plot_RMSEs,
        plot_calibration_curve,
        plot_parameter_coverage_2D,
        plot_trajectory_animation_2D,
    )
    from utils.Evaluation import (
        inference,
        RMSE,
        CRPS,
        compute_calibration,
    )
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision

    prefix = "Experiments/Examples/Data/Navier-Stokes"
    return (
        CRPS,
        Path,
        RMSE,
        compute_calibration,
        ex,
        gpx,
        inference,
        jax,
        jnp,
        load_dataset,
        load_model,
        plot_RMSEs,
        plot_calibration_curve,
        plot_parameter_coverage_2D,
        plot_trajectory_animation_2D,
        prefix,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Domain configuration

    Space and time values for which the PDE is solved
    """)
    return


@app.cell
def _(ex, jnp):
    # Space domain
    S_max = 1.0
    n_S_test = 50
    n_S_train = 20
    S_test = ex.make_grid(2, S_max, n_S_test)
    S_train = ex.make_grid(2, S_max, n_S_train)

    # Time domain
    T_max = 2.0
    n_T_test = 40
    n_T_train = 20
    T_test, dT_test = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)
    T_train, dT_train = jnp.linspace(0, T_max, n_T_train, retstep=True, endpoint=False)
    return (
        S_max,
        S_test,
        S_train,
        T_test,
        T_train,
        dT_test,
        dT_train,
        n_S_test,
        n_S_train,
        n_T_test,
        n_T_train,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data generation
    """)
    return


@app.cell
def _(S_max, ex, jax, jnp):
    def generate_navier_stokes_parameters(key, n_P):
        key1, key2 = jax.random.split(key, 2)
        diffusivities = 10 ** jax.random.uniform(key1, n_P, minval=-5, maxval=-1)
        drags = 10 ** jax.random.uniform(key2, n_P, minval=-4, maxval=0)

        P = jnp.stack([diffusivities, drags], axis=1)
        params_dict = {
            "diffusivity": diffusivities,
            "drag": drags,
        }
        return P, params_dict

    def compute_numerical_ground_truth(params_dict, n_S, n_T, dT):
        u_0 = ex.ic.RandomGaussianBlobs(
            2, domain_extent=S_max, num_blobs=2, position_range=(0.3, 0.7)
        )(n_S, key=jax.random.PRNGKey(31299012))

        def compute_single_trajectory(params):
            stepper = ex.stepper.NavierStokesVorticity(
                2, S_max, n_S, dT, order=4, **params
            )
            return ex.rollout(stepper, n_T - 1, include_init=True)(u_0)

        trajectories = jax.vmap(compute_single_trajectory)(params_dict)
        return trajectories[:, :, 0]  # Squeeze channel dimension

    return compute_numerical_ground_truth, generate_navier_stokes_parameters


@app.cell
def _(
    Path,
    S_train,
    T_train,
    compute_numerical_ground_truth,
    dT_train,
    generate_navier_stokes_parameters,
    gpx,
    jax,
    jnp,
    load_dataset,
    n_S_train,
    n_T_train,
    prefix,
):
    _name = "1000"
    _path = Path(f"{prefix}/Train-Data/{_name}.npz")
    _seed = 87124926
    n_P_train = 1000

    def generate_train_data():
        key = jax.random.PRNGKey(_seed)
        X_train = gpx.cartesian_concatenation(T_train, S_train.reshape((2, -1)).mT)
        P_train, stepper_input = generate_navier_stokes_parameters(key, n_P_train)
        trajectories_train = compute_numerical_ground_truth(
            stepper_input, n_S_train, n_T_train, dT_train
        )
        trajectories_train = trajectories_train.ravel()
        jnp.savez(_path, P=P_train, X=X_train, y=trajectories_train)

    if not _path.exists():
        generate_train_data()
    P_train, X_train, y_train = load_dataset(_path)
    D = gpx.SeparableDataset(P_train, X_train, y_train)
    y_train = y_train.reshape(n_P_train, n_T_train, n_S_train, n_S_train)
    return D, P_train, X_train, n_P_train, y_train


@app.cell
def _(
    Path,
    S_train,
    T_train,
    compute_numerical_ground_truth,
    dT_train,
    generate_navier_stokes_parameters,
    gpx,
    jax,
    jnp,
    load_dataset,
    n_S_train,
    n_T_train,
    prefix,
):
    _name = "64"
    _path = Path(f"{prefix}/Validation-Data/{_name}.npz")
    _seed = 12347892
    n_P_val = 100

    def generate_val_data():
        key = jax.random.PRNGKey(_seed)
        X_val = gpx.cartesian_concatenation(T_train, S_train.reshape((2, -1)).mT)
        P_val, stepper_input = generate_navier_stokes_parameters(key, n_P_val)
        trajectories_val = compute_numerical_ground_truth(
            stepper_input, n_S_train, n_T_train, dT_train
        )
        trajectories_val = trajectories_val.ravel()
        jnp.savez(_path, P=P_val, X=X_val, y=trajectories_val)

    if not _path.exists():
        generate_val_data()
    P_val, X_val, y_val = load_dataset(_path)
    return (P_val,)


@app.cell
def _(
    Path,
    S_test,
    T_test,
    compute_numerical_ground_truth,
    dT_test,
    generate_navier_stokes_parameters,
    gpx,
    jax,
    jnp,
    load_dataset,
    n_S_test,
    n_T_test,
    prefix,
):
    _name = "100"
    _path = Path(f"{prefix}/Test-Data/{_name}.npz")
    _seed = 89409272
    n_P_test = 100

    def generate_test_data():
        key = jax.random.PRNGKey(_seed)
        X_test = gpx.cartesian_concatenation(T_test, S_test.reshape((2, -1)).mT)
        P_test, stepper_input = generate_navier_stokes_parameters(key, n_P_test)
        trajectories_test = compute_numerical_ground_truth(
            stepper_input, n_S_test, n_T_test, dT_test
        )
        trajectories_test = trajectories_test.ravel()
        jnp.savez(_path, P=P_test, X=X_test, y=trajectories_test)

    if not _path.exists():
        generate_test_data()
    P_test, X_test, y_test = load_dataset(_path)
    y_test = y_test.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
    return P_test, X_test, n_P_test, y_test


@app.cell
def _(
    P_test,
    P_train,
    X_test,
    X_train,
    n_P_test,
    n_P_train,
    n_S_test,
    n_S_train,
    n_T_test,
    n_T_train,
    y_test,
    y_train,
):
    assert P_test.shape == (n_P_test, 2)
    assert X_test.shape == (n_T_test * n_S_test**2, 3)
    assert y_test.shape == (n_P_test, n_T_test, n_S_test, n_S_test)

    assert P_train.shape == (n_P_train, 2)
    assert X_train.shape == (n_T_train * n_S_train**2, 3)
    assert y_train.shape == (n_P_train, n_T_train, n_S_train, n_S_train)
    return


@app.cell
def _(P_test, P_train, P_val, plot_parameter_coverage_2D):
    # Plot Parameter coverage
    plot_parameter_coverage_2D(
        [P_val, P_train, P_test],
        dataset_labels=["P_val", "P_train", "P_test"],
        axis_labels=["Diffusivity", "Drag"],
    )
    return


@app.cell
def _(S_test, mo, plot_trajectory_animation_2D, y_test):
    # Plot datasets
    _index_P_test = 2
    # print(P_test[_index_P_test])
    plot_trajectory_animation_2D(S_test, y_test[_index_P_test])
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell
def _():
    # Train standard GP for (X,y) to find good model for this problem
    """
    from gpjax.mean_functions import Zero
    from gpjax.kernels import Linear, RBF, Matern12
    import numpy as np

    index_P_test = 74
    y_select = y_train[index_P_test].reshape(-1, 1)
    D_X = gpx.Dataset(X_train, y_select)
    mean = Zero()
    kernel = RBF(active_dims=[0, 1, 2]) * Linear(active_dims=[0, 1, 2]) + Matern12(
        active_dims=[1, 2]
    )

    prior = gpx.gps.Prior(mean_function=mean, kernel=kernel)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D_X.n, obs_stddev=0.001)
    posterior = prior * likelihood
    opt_posterior, history = gpx.fit_scipy(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),
        train_data=D_X,
    )
    # print(opt_posterior)

    mean = np.zeros(100000)
    std = np.zeros(100000)
    batch_size = 5000
    for batch_idx in range(0, len(X_test), batch_size):
        batch = X_test[batch_idx : batch_idx + batch_size]
        latent_dist = opt_posterior.predict(
            batch, train_data=D_X, return_covariance_type="diagonal"
        )
        predictive_dist = opt_posterior.likelihood(latent_dist)
        mean[batch_idx : batch_idx + batch_size] = predictive_dist.mean
        std[batch_idx : batch_idx + batch_size] = jnp.sqrt(predictive_dist.variance)
    mean = mean.reshape(n_T_test, n_S_test, n_S_test)
    std = std.reshape(n_T_test, n_S_test, n_S_test)

    plot_RMSEs(
        y_test[index_P_test][None],
        mean,
        RMSE,
        T_test,
        jnp.linspace(0, S_max, n_S_test),
        "X Model",
    )
    """
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checkpoint loading
    """)
    return


@app.cell
def _(D, Path, gpx, load_model, prefix):
    run_name = "Baseline"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood
    return (opt_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on data
    """)
    return


@app.cell
def _(D, opt_posterior):
    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inference
    """)
    return


@app.cell
def _():
    means = []
    stds = []
    labels = []
    return labels, means, stds


@app.cell
def _(
    P_test,
    Path,
    X_test,
    cond_posterior,
    inference,
    jnp,
    labels,
    means,
    n_P_test,
    n_S_test,
    n_T_test,
    prefix,
    stds,
):
    _name = "baseline"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
    else:
        print(f"Running inference for model {_name}")
        _mean, _std = inference(
            cond_posterior, P_test, X_test, batch_size_P=1, batch_size_X=10000
        )
        _mean = _mean.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        _std = _std.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        jnp.savez(_path, mean=_mean, std=_std)

    means.append(_mean)
    stds.append(_std)
    labels.append("Baseline")
    return


@app.cell
def _(Path, jnp, labels, means, prefix, stds, y_test):
    _name = "n_P_train=5000---n_P_cond=5000"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])
    _mean = jnp.tile(y_test.mean(axis=0), (100, 1, 1, 1))
    _std = jnp.tile(y_test.std(axis=0), (100, 1, 1, 1))
    means.append(_mean)
    stds.append(_std)
    labels.append("Baseline")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualization
    """)
    return


@app.cell
def _(S_test, means, plot_trajectory_animation_2D, y_test):
    _index_P_test = 5
    plot_trajectory_animation_2D(
        S_test, y_test[_index_P_test], pred=means[0][_index_P_test]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Evaluation
    """)
    return


@app.cell
def _(RMSE, S_max, T_test, jnp, labels, means, n_S_test, plot_RMSEs, y_test):
    # RMSE
    plot_RMSEs(y_test, means, RMSE, T_test, jnp.linspace(0, S_max, n_S_test), labels)
    return


@app.cell
def _(CRPS, labels, means, stds, y_test):
    for label, _mean, _std in zip(labels, means, stds):
        print(f"{label}: {CRPS(y_test, _mean, _std).mean():.4f}")
    return


@app.cell
def _(
    compute_calibration,
    labels,
    means,
    plot_calibration_curve,
    stds,
    y_test,
):
    # Calibration
    conf_levels, coverages = compute_calibration(y_test, means, stds)
    plot_calibration_curve(conf_levels, coverages, labels)
    return


if __name__ == "__main__":
    app.run()
