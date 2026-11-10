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
    import gpjax as gpx
    from utils.Plotting import (
        plot_initial_conditions,
        plot_trajectory_animation,
        plot_RMSEs,
        plot_calibration_curve,
        save,
    )
    from utils.Evaluation import (
        inference,
        RMSE,
        compute_calibration,
    )
    from pathlib import Path
    from utils.Model import load_model
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Burgers-Equation/Data"  # for file storage
    return (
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
        plot_initial_conditions,
        plot_trajectory_animation,
        prefix,
        save,
    )


@app.cell
def _(ex, jnp):
    S_max = 5.0
    n_S = 80
    S = ex.make_grid(1, S_max, n_S).squeeze()

    T_max = 5.0
    n_T = 70
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    return S, S_max, T_max, dT, n_S, n_T


@app.cell
def _(Path, gpx, load_dataset, prefix):
    cond_data_path = Path(f"{prefix}/Conditioning-Data/512-ic-values.npz")
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)
    D = gpx.SeparableDataset(P_cond, X_cond, trajectories_cond[:, None])

    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    trajectories_test = trajectories_test.reshape(100, 70, 80)
    return D, trajectories_test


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
    ## Out of distribution data
    """)
    return


@app.cell
def _(S_max, T_max, dT, ex, gpx, jax, jnp, n_S, n_T):
    S_max_new = 6.0
    n_S_new = int(n_S * S_max_new / S_max)
    S_new = ex.make_grid(1, S_max_new, n_S_new).squeeze()
    T_max_new = 5.0
    n_T_new = int(n_T * T_max_new / T_max)
    T_new = ex.make_grid(1, T_max_new, n_T_new).squeeze()

    X_new = gpx.cartesian_concatenation(T_new, S_new)

    def generate_original_ics(key, n):
        keys = jax.random.split(key, n)

        sine_ic_gen = ex.ic.RandomSineWaves1d(
            1,
            domain_extent=S_max_new,
            cutoff=2,  # number of modes
        )
        initial_fns = [sine_ic_gen.gen_ic_fun(key=key) for key in keys]
        ic_discretizations = jnp.stack(
            [initial_fn(S_new[None, :]) for initial_fn in initial_fns]
        )
        return ic_discretizations.squeeze()

    def generate_ood_ics(key, n):
        keys = jax.random.split(key, n)
        ic_gen = ex.ic.DiffusedNoise(
            1,
            domain_extent=S_max_new,
            intensity=0.1,
        )
        ics = jax.vmap(lambda key: ic_gen(num_points=n_S_new, key=key))(keys)
        ics = 3 * ics
        return ics.squeeze()

    def compute_numerical_ground_truth(ics):
        def compute_single_trajectory(p):
            stepper = ex.stepper.Burgers(
                1, S_max_new, n_S_new, dT, conservative=True, order=4
            )
            return ex.rollout(stepper, n_T_new - 1, include_init=True)(p[None, :])

        trajectories = jax.vmap(compute_single_trajectory)(ics)
        return trajectories[:, :, 0, :]  # Extract displacement dimension

    def generate_ood_data(seed, n_P):
        key = jax.random.PRNGKey(seed)
        ics = generate_original_ics(key, n_P)
        # ics = generate_ood_ics(key, n_P)
        trajectories = compute_numerical_ground_truth(ics)
        return ics, X_new, trajectories

    ood_seed = 892489
    n_P_ood = 100
    ood_ics, X_new, ood_trajectories = generate_ood_data(ood_seed, n_P_ood)
    ood_ics = ood_ics[:, :n_S]
    return (
        S_max_new,
        S_new,
        T_max_new,
        T_new,
        X_new,
        n_P_ood,
        n_S_new,
        n_T_new,
        ood_ics,
        ood_trajectories,
    )


@app.cell
def _(
    S,
    S_new,
    ood_trajectories,
    plot_initial_conditions,
    save,
    trajectories_test,
):
    plot_initial_conditions(
        S, trajectories_test[:10, 0, :], title=None, label="Original ICs"
    )
    _plot = plot_initial_conditions(
        S_new,
        ood_trajectories[:10, 0, :],
        title="Original vs OOD Test samples",
        alt_color=True,
        label="ICs on wider domain",
    )
    save(_plot, "Experiments/Burgers-Equation/Plots/OOD-S/IC-Comparison")
    return


@app.cell
def _(
    Path,
    X_new,
    cond_posterior,
    inference,
    jnp,
    n_P_ood,
    n_S_new,
    n_T_new,
    ood_ics,
    prefix,
):
    # Inference without functionals
    means = []
    stds = []
    labels = []

    _name = "Best-Model_On-OOD-S_without-functionals"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
    else:
        print(f"Running inference for model {_name}")
        _mean, _std = inference(
            cond_posterior, ood_ics, X_new, batch_size_P=1, batch_size_X=None
        )
        _mean = _mean.reshape(n_P_ood, n_T_new, n_S_new)
        _std = _std.reshape(n_P_ood, n_T_new, n_S_new)
        jnp.savez(_path, mean=_mean, std=_std)

    means.append(_mean)
    stds.append(_std)
    labels.append("u|D, OOD Space")
    return labels, means, stds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on functionals
    """)
    return


@app.cell
def _(S_max_new, T_max_new, cond_posterior, gpx, jax, jnp):
    # Solution is continuous at the boundary
    n_T_func = 100
    T_func = jnp.linspace(0, T_max_new, n_T_func)
    X_left = gpx.cartesian_concatenation(T_func, jnp.atleast_2d(jnp.array((0.0))))
    X_right = gpx.cartesian_concatenation(
        T_func, jnp.atleast_2d(jnp.array((S_max_new)))
    )

    def L_cont(u):
        def diff(x_left, x_right):
            return u(x_left) - u(x_right)

        res = jax.vmap(diff)(X_left, X_right)
        return res

    y_cont = jnp.zeros((n_T_func, 1))
    cond_posterior.condition_on_functional(L_cont, y_cont)
    return X_left, X_right, n_T_func


@app.cell
def _(X_left, X_right, cond_posterior, jax, jnp, n_T_func):
    # Solution is differentiable at the boundary

    def L_smooth(u):
        grad = jax.grad(u)

        def diff(x_left, x_right):
            return grad(x_left)[1] - grad(x_right)[1]

        res = jax.vmap(diff)(X_left, X_right)
        return res

    y_smooth = jnp.zeros((n_T_func, 1))
    cond_posterior.condition_on_functional(L_smooth, y_smooth)
    return


@app.cell
def _(S_max_new, T_max_new, cond_posterior, gpx, jax, jnp):
    # Integral over space is constant (in our case 0, because IC's integral is always zero)
    T_int = jnp.linspace(0.0, T_max_new, 100)[:, None]
    S_int = jnp.linspace(0.0, S_max_new, 200)[:, None]
    integration_points = gpx.cartesian_concatenation(T_int, S_int)

    def space_integral(u):
        values = jax.lax.map(u, integration_points, batch_size=200)
        values = values.reshape(100, 200)
        return jax.scipy.integrate.trapezoid(values, S_int.squeeze(), axis=-1)

    y_int = jnp.zeros((100, 1))
    cond_posterior.condition_on_functional(space_integral, y_int)
    return


@app.cell
def _(
    Path,
    X_new,
    cond_posterior,
    inference,
    jnp,
    labels,
    means,
    n_P_ood,
    n_S_new,
    n_T_new,
    ood_ics,
    prefix,
    stds,
):
    _name = "Best-Model_On-OOD-S_With-BC-and-Integral"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        _results = jnp.load(_path)
        _mean, _std = (_results["mean"], _results["std"])
    else:
        print(f"Running inference for model {_name}")
        _mean, _std = inference(
            cond_posterior, ood_ics, X_new, batch_size_P=1, batch_size_X=None
        )
        _mean = _mean.reshape(n_P_ood, n_T_new, n_S_new)
        _std = _std.reshape(n_P_ood, n_T_new, n_S_new)
        jnp.savez(_path, mean=_mean, std=_std)

    means.append(_mean)
    stds.append(_std)
    labels.append("u|D,BC,INT, OOD Space")
    return


@app.cell(disabled=True)
def _(Path, jnp, labels, means, prefix, stds):
    _name = "Best-Model_On-OOD-S_without-functionals"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])

    means.append(_mean)
    stds.append(_std)
    labels.append("u|D, OOD Space")

    _name = "Best-Model_On-OOD-S_With-BC-and-Integral"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])

    means.append(_mean)
    stds.append(_std)
    labels.append("u|D,BC,INT, OOD Space")

    _name = "Best-Model_On-OOD-ICs_without-functionals"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])

    means.append(_mean)
    stds.append(_std)
    labels.append("u|D, OOD ICs")

    _name = "Best-Model_On-OOD-ICs_With-BC-and-Integral"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])

    means.append(_mean)
    stds.append(_std)
    labels.append("u|D,BC,INT, OOD ICs")
    return


@app.cell(disabled=True)
def _(
    S_new,
    T_new,
    means,
    mo,
    ood_trajectories,
    plot_trajectory_animation,
    stds,
):
    _index_P_test = 1
    plot_trajectory_animation(
        T_new,
        S_new,
        ood_trajectories[_index_P_test],
        pred=means[1][_index_P_test],
        std=stds[1][_index_P_test],
    )
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell
def _(RMSE, S_new, T_new, labels, means, ood_trajectories, plot_RMSEs):
    _plot = plot_RMSEs(ood_trajectories, means, RMSE, T_new, S_new, labels)
    # save(_plot, "Experiments/Burgers-Equation/Plots/OOD-T/RMSE_Functional-Comparison")
    return


@app.cell
def _(
    compute_calibration,
    jnp,
    labels,
    means,
    ood_trajectories,
    plot_calibration_curve,
    prefix,
    stds,
):
    _conf_levels, _coverages = compute_calibration(ood_trajectories, means, stds)
    _plot = plot_calibration_curve(_conf_levels, _coverages, labels)
    jnp.save(f"{prefix}/Coverage/S.npz", _coverages)
    # save(
    #    _plot,
    #    "Experiments/Burgers-Equation/Plots/OOD-Calibration-Comparison",
    # )
    return


@app.cell
def _(jnp, plot_calibration_curve, prefix, save):
    _conf_levels = jnp.linspace(0.01, 0.99, 50)
    _coverages = []
    _coverages.append(jnp.load(f"{prefix}/Coverage/IC.npz.npy"))
    _coverages.append(jnp.load(f"{prefix}/Coverage/S.npz.npy"))
    _coverages.append(jnp.load(f"{prefix}/Coverage/T.npz.npy"))
    _labels = [
        "u|D;            OOD IC",
        "u|D,BC,INT; OOD IC",
        "u|D;            OOD S",
        "u|D,BC,INT; OOD S",
        "u|D;            OOD T",
        "u|D,BC,INT; OOD T",
    ]
    _coverages = jnp.concatenate(_coverages)
    _plot = plot_calibration_curve(_conf_levels, _coverages, _labels)
    save(
        _plot,
        "Experiments/Burgers-Equation/Plots/OOD-Calibration-Comparison",
    )
    return


@app.cell(disabled=True)
def _(S_new, jax, jnp, labels, means):
    def analyze_functional_errors(means, labels):
        print("Average space integral error:")
        for _mean, _label in zip(means, labels):
            integrals = jax.scipy.integrate.trapezoid(_mean, S_new, axis=-1)
            integral_error = jnp.abs(integrals).mean()
            print(f"   {_label}: {integral_error:.{3}g}")
        print("Average bc discontinuity error:")
        for _mean, _label in zip(means, labels):
            bc_diff = _mean[:, :, 0] - _mean[:, :, -1]
            bc_error = jnp.abs(bc_diff).mean()
            print(f"   {_label}: {bc_error:.{3}g}")

    analyze_functional_errors(means, labels)
    return


if __name__ == "__main__":
    app.run()
