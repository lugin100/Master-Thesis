import marimo

__generated_with = "0.23.16"
app = marimo.App()


app._unparsable_cell(
    r"""
    dataimport marimo as mo
    """,
    name="_",
)


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    import exponax as ex
    import gpjax as gpx
    from Plotting import (
        plot_trajectory_animation,
        plot_initial_conditions,
        plot_RMSEs,
        plot_difficulty_vs_error,
        plot_calibration_curve,
    )
    from utils.Evaluation import (
        inference,
        RMSE,
        CRPS,
        compute_calibration,
        difficulty_and_error,
    )
    from pathlib import Path
    from utils.Model import load_model
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Examples/Data/Burgers-Equation"  # for file storage
    return (
        CRPS,
        Path,
        RMSE,
        compute_calibration,
        difficulty_and_error,
        ex,
        gpx,
        inference,
        jax,
        jnp,
        load_dataset,
        load_model,
        plot_RMSEs,
        plot_calibration_curve,
        plot_difficulty_vs_error,
        plot_initial_conditions,
        plot_trajectory_animation,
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
    S_max = 5.0
    n_S_test = 80
    n_S_train = 20
    S_test = ex.make_grid(1, S_max, n_S_test).squeeze()
    S_train = ex.make_grid(1, S_max, n_S_train).squeeze()

    # Time domain
    T_max = 5.0
    n_T_test = 70
    T_test, dT = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)
    # Subsample time by slicing
    T_train = T_test[::5]
    return (
        S_max,
        S_test,
        S_train,
        T_test,
        T_train,
        dT,
        n_S_test,
        n_S_train,
        n_T_test,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data generation
    """)
    return


@app.cell
def _(S_max, S_test, dT, ex, jax, jnp, n_S_test, n_T_test):
    def generate_initial_conditions(key, n):
        sine_ic_gen = ex.ic.RandomSineWaves1d(
            1,
            domain_extent=S_max,
            cutoff=2,  # number of modes
        )
        keys = jax.random.split(key, n)

        initial_fns = [sine_ic_gen.gen_ic_fun(key=key) for key in keys]

        amplitudes = jnp.array([initial_fn.amplitudes for initial_fn in initial_fns])
        phases = jnp.array([initial_fn.phases for initial_fn in initial_fns])
        ic_params = jnp.concatenate([amplitudes, phases], axis=1)

        ic_discretizations = jnp.stack(
            [initial_fn(S_test[None, :]) for initial_fn in initial_fns]
        )
        return ic_params, ic_discretizations.squeeze()

    def compute_numerical_ground_truth(ics):
        def compute_single_trajectory(p):
            stepper = ex.stepper.Burgers(
                1, S_max, n_S_test, dT, conservative=True, order=4
            )
            return ex.rollout(stepper, n_T_test - 1, include_init=True)(p[None, :])

        trajectories = jax.vmap(compute_single_trajectory)(ics)
        return trajectories[:, :, 0, :]  # Extract displacement dimension

    return compute_numerical_ground_truth, generate_initial_conditions


@app.cell
def _(
    Path,
    S_train,
    T_train,
    compute_numerical_ground_truth,
    ex,
    generate_initial_conditions,
    gpx,
    jax,
    jnp,
    n_S_train,
    prefix,
):
    # Train data
    train_data_path = Path(f"{prefix}/Train-Data/5000-ic-values.npz")
    n_P_train = 5000

    def generate_training_data(seed, n_P_train, path):
        ic_train_key = jax.random.PRNGKey(seed)
        P_train, ics_train = generate_initial_conditions(ic_train_key, n_P_train)
        trajectories = compute_numerical_ground_truth(ics_train)
        X_train = gpx.cartesian_concatenation(T_train, S_train)
        trajectories = trajectories[:, ::5, :]

        def downsample(u):
            return ex.map_between_resolutions(u[None, :], n_S_train)

        trajectories_train = jax.vmap(jax.vmap(downsample))(trajectories).squeeze(
            -2
        )  # Subsample space with ex.map_between_resolutions
        trajectories_train = trajectories_train.ravel()
        jnp.savez(path, P=ics_train, X=X_train, y=trajectories_train)

    if not train_data_path.exists():
        generate_training_data(13278923, n_P_train, train_data_path)
    return generate_training_data, n_P_train, train_data_path


@app.cell
def _(Path, generate_training_data, prefix):
    # Validation data
    val_data_path = Path(f"{prefix}/Validation-Data/128-ic-values.npz")
    n_P_val = 128

    if not val_data_path.exists():
        generate_training_data(89342892, n_P_val, val_data_path)
    return


@app.cell
def _(Path, generate_training_data, prefix):
    # Conditioning data
    cond_data_path = Path(f"{prefix}/Conditioning-Data/1024-ic-values.npz")
    n_P_cond = 1024

    if not cond_data_path.exists():
        generate_training_data(89824903, n_P_cond, cond_data_path)
    return (cond_data_path,)


@app.cell
def _(
    Path,
    S_test,
    T_test,
    compute_numerical_ground_truth,
    generate_initial_conditions,
    gpx,
    jax,
    jnp,
    prefix,
):
    # Test data
    n_P_test = 100
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")

    def generate_test_data(seed, n_P_test, path):
        ic_test_key = jax.random.PRNGKey(_seed)
        P_test, ics_test = generate_initial_conditions(ic_test_key, n_P_test)
        X_test = gpx.cartesian_concatenation(T_test, S_test)
        trajectories_test = compute_numerical_ground_truth(ics_test)
        jnp.savez(test_data_path, P=ics_test, X=X_test, y=trajectories_test)

    if not test_data_path.exists():
        _seed = 76218727
        generate_test_data(_seed, n_P_test, test_data_path)
    return n_P_test, test_data_path


@app.cell
def _(
    cond_data_path,
    gpx,
    load_dataset,
    n_P_test,
    n_P_train,
    n_S_test,
    n_S_train,
    n_T_test,
    test_data_path,
    train_data_path,
):
    P_train, X_train, trajectories_train = load_dataset(train_data_path)
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    D = gpx.SeparableDataset(P_cond, X_cond, trajectories_cond[:, None])
    trajectories_train = trajectories_train.reshape(n_P_train, -1, n_S_train)
    trajectories_test = trajectories_test.reshape(n_P_test, n_T_test, n_S_test)
    return (
        D,
        P_test,
        P_train,
        X_test,
        X_train,
        trajectories_test,
        trajectories_train,
    )


@app.cell
def _(D, P_train, X_train, trajectories_train):
    print(P_train.shape)
    print(X_train.shape)
    print(D.y.shape)
    print(trajectories_train.shape)
    return


@app.cell
def _(S_test, plot_initial_conditions, trajectories_test):
    # Data visualizations
    plot_initial_conditions(S_test, trajectories_test[:20, 0, :], "Test set")
    return


@app.cell
def _(S_train, plot_initial_conditions, trajectories_train):
    plot_initial_conditions(S_train, trajectories_train[:20, 0, :], "Train set")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checkpoint loading
    """)
    return


@app.cell
def _(D, Path, gpx, load_model, prefix):
    run_name = "IC-Values-Even-Slower"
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
    ## Conditioning on functionals
    """)
    return


@app.cell
def _(S_max, T_train, cond_posterior, gpx, jax, jnp):
    # Solution is continuous at the boundary

    X_left = gpx.cartesian_concatenation(T_train, jnp.atleast_2d(jnp.array((0.0))))
    X_right = gpx.cartesian_concatenation(T_train, jnp.atleast_2d(jnp.array((S_max))))

    def L_cont(u):
        def diff(x_left, x_right):
            return u(x_left) - u(x_right)

        res = jax.vmap(diff)(X_left, X_right)
        return res

    y_cont = jnp.zeros((X_left.shape[0], 1))
    cond_posterior.condition_on_functional(L_cont, y_cont)
    return X_left, X_right


@app.cell
def _(X_left, X_right, cond_posterior, jax, jnp):
    # Solution is differentiable at the boundary

    def L_smooth(u):
        grad = jax.grad(u)

        def diff(x_left, x_right):
            return grad(x_left)[1] - grad(x_right)[1]

        res = jax.vmap(diff)(X_left, X_right)
        return res

    y_smooth = jnp.zeros((X_left.shape[0], 1))
    cond_posterior.condition_on_functional(L_smooth, y_smooth)
    return


@app.cell
def _(S_test, T_test, cond_posterior, gpx, jax, jnp, n_S_test, n_T_test):
    # Integral over space is constant (in our case 0, because IC's integral is always zero)
    integration_points = gpx.cartesian_concatenation(T_test, S_test)

    def space_integral(u):
        values = jax.vmap(u)(integration_points)
        values = values.reshape(n_T_test, n_S_test)
        return jax.scipy.integrate.trapezoid(values, S_test, axis=-1)

    y_int = jnp.zeros((n_T_test, 1))
    cond_posterior.condition_on_functional(space_integral, y_int)
    return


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
    _name = "Current-Best-Model_with-bc-and-integral-functionals"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
    else:
        print(f"Running inference for model {_name}")
        _mean, _std = inference(
            cond_posterior, P_test, X_test, batch_size_P=2, batch_size_X=5600
        )
        _mean = _mean.reshape(n_P_test, n_T_test, n_S_test)
        _std = _std.reshape(n_P_test, n_T_test, n_S_test)
        jnp.savez(_path, mean=_mean, std=_std)

    means.append(_mean)
    stds.append(_std)
    labels.append("With functionals")
    return


@app.cell
def _(Path, jnp, labels, means, prefix, stds):
    # Load inference results to compare against
    _name = "Current-Best-Model_Baseline"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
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
def _(S_test, means, mo, plot_trajectory_animation, stds, trajectories_test):
    index_P_test = 5
    plot_trajectory_animation(
        S_test,
        trajectories_test[index_P_test],
        pred=means[0][index_P_test],
        std=stds[0][index_P_test],
    )
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Evaluation
    """)
    return


@app.cell
def _(RMSE, S_test, T_test, labels, means, plot_RMSEs, trajectories_test):
    # RMSE
    plot_RMSEs(trajectories_test, means, RMSE, T_test, S_test, labels)
    return


@app.cell
def _(
    difficulty_and_error,
    labels,
    means,
    plot_difficulty_vs_error,
    trajectories_test,
    trajectories_train,
):
    # Sample difficulty vs. error
    difficulty, rmses = difficulty_and_error(
        trajectories_test,
        trajectories_train,
        means[0],
    )

    plot_difficulty_vs_error(difficulty, rmses, [labels[1]])
    return


@app.cell
def _(CRPS, labels, means, stds, trajectories_test):
    # CRPS
    for label, mean, std in zip(labels, means, stds):
        print(f"{label}: {CRPS(trajectories_test, mean, std).mean():.3f}")
    return


@app.cell
def _(
    compute_calibration,
    labels,
    means,
    plot_calibration_curve,
    stds,
    trajectories_test,
):
    # Calibration
    conf_levels, coverages = compute_calibration(trajectories_test, means, stds)
    plot_calibration_curve(conf_levels, coverages, labels)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Functional errors
    """)
    return


@app.cell
def _(S_test, jax, jnp, labels, means):
    def analyze_functional_errors(means, labels):
        print("Average space integral error:")
        for _mean, _label in zip(means, labels):
            integrals = jax.scipy.integrate.trapezoid(_mean, S_test, axis=-1)
            integral_error = jnp.abs(integrals).mean()
            print(f"   {_label}: {integral_error:.{3}g}")
        print("Average bc discontinuity error:")
        for _mean, _label in zip(means, labels):
            bc_diff = _mean[:, :, 0] - _mean[:, :, -1]
            bc_error = jnp.abs(bc_diff).mean()
            print(f"   {_label}: {bc_error:.{3}g}")

    analyze_functional_errors(means, labels)
    return (analyze_functional_errors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Out of distribution data
    """)
    return


@app.cell
def _(
    S_test,
    T_test,
    compute_numerical_ground_truth,
    ex,
    gpx,
    jax,
    n_P_test,
    n_S_test,
):
    S_max_new = 7.0
    S_test_new = ex.make_grid(1, S_max_new, n_S_test).squeeze()

    def generate_ood_ics(key, n):
        ic_gen = ex.ic.DiffusedNoise(
            1,
            domain_extent=S_max_new,
            intensity=0.1,
        )
        keys = jax.random.split(key, n)

        ics = jax.vmap(lambda key: ic_gen(num_points=len(S_test), key=key))(keys)
        return ics.squeeze()

    def generate_ood_test_data(seed, n_P_test):
        ic_test_key = jax.random.PRNGKey(seed)
        ics = generate_ood_ics(ic_test_key, n_P_test)
        X_test_new = gpx.cartesian_concatenation(T_test, S_test_new)
        trajectories = compute_numerical_ground_truth(ics)
        return ics, X_test_new, trajectories

    ood_ics, X_test_new, ood_trajectories = generate_ood_test_data(892489, n_P_test)
    return S_test_new, ood_ics, ood_trajectories


@app.cell
def _(S_test, plot_initial_conditions, trajectories_test):
    plot_initial_conditions(S_test, trajectories_test[:10, 0, :], "Original Test set")
    return


@app.cell
def _(S_test_new, ood_trajectories, plot_initial_conditions):
    plot_initial_conditions(S_test_new, ood_trajectories[:10, 0, :], "OOD Test set")
    return


@app.cell
def _(labels, means, stds):
    means.clear()
    stds.clear()
    labels.clear()
    return


@app.cell
def _(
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
    ood_ics,
    prefix,
    stds,
):
    _name = "Current-Best-Model_On-OOD-Data_with-BC-and-integral-functionals"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
    else:
        print(f"Running inference for model {_name}")
        _mean, _std = inference(
            cond_posterior, ood_ics, X_test, batch_size_P=2, batch_size_X=5600
        )
        _mean = _mean.reshape(n_P_test, n_T_test, n_S_test)
        _std = _std.reshape(n_P_test, n_T_test, n_S_test)
        jnp.savez(_path, mean=_mean, std=_std)

    means.append(_mean)
    stds.append(_std)
    labels.append("OOD, with functionals")
    return


@app.cell
def _(Path, jnp, labels, means, prefix, stds):
    # Load inference results to compare against
    _name = "Current-Best-Model_On-OOD-Data_without-functionals"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
    means.append(_mean)
    stds.append(_std)
    labels.append("OOD, without functionals")
    return


@app.cell
def _(
    S_test_new,
    means,
    mo,
    ood_trajectories,
    plot_trajectory_animation,
    stds,
):
    _index_P_test = 1
    plot_trajectory_animation(
        S_test_new,
        ood_trajectories[_index_P_test],
        pred=means[0][_index_P_test],
        std=stds[0][_index_P_test],
    )
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell
def _(RMSE, S_test_new, T_test, labels, means, ood_trajectories, plot_RMSEs):
    plot_RMSEs(ood_trajectories, means, RMSE, T_test, S_test_new, labels)
    return


@app.cell
def _(
    compute_calibration,
    labels,
    means,
    ood_trajectories,
    plot_calibration_curve,
    stds,
):
    _conf_levels, _coverages = compute_calibration(ood_trajectories, means, stds)
    plot_calibration_curve(_conf_levels, _coverages, labels)
    return


@app.cell
def _(analyze_functional_errors, labels, means):
    analyze_functional_errors(means, labels)
    return


if __name__ == "__main__":
    app.run()
