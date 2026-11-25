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
    from jax.scipy.interpolate import RegularGridInterpolator
    import exponax as ex
    import gpjax as gpx
    from utils.Plotting import (
        plot_trajectory_animation,
        plot_trajectory_static,
        plot_RMSEs,
        plot_difficulty_vs_error,
        plot_calibration_curve,
        save,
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
    prefix = "Experiments/Burgers-Equation/Data"  # for file storage
    return (
        CRPS,
        Path,
        RMSE,
        RegularGridInterpolator,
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
        plot_trajectory_animation,
        plot_trajectory_static,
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
    return S, S_max, T, n_S, n_T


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
    return D, P_test, X_test, trajectories_test, trajectories_train


@app.cell
def _(P_test):
    n_P_test = P_test.shape[0]
    return (n_P_test,)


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
    ## Inference without functional conditioning
    """)
    return


@app.cell
def _(
    P_test,
    Path,
    X_test,
    cond_posterior,
    inference,
    jnp,
    n_P_test,
    n_S,
    n_T,
    prefix,
):
    means = []
    stds = []
    labels = []

    def infer(name, label):
        _path = Path(f"{prefix}/Inference-Results/{name}.npz")
        if _path.exists():
            _results = jnp.load(_path)
            _mean, _std = (_results["mean"], _results["std"])
        else:
            print(f"Running inference for model {name}")
            _mean, _std = inference(
                cond_posterior, P_test, X_test, batch_size_P=1, batch_size_X=5600
            )
            _mean = _mean.reshape(n_P_test, n_T, n_S)
            _std = _std.reshape(n_P_test, n_T, n_S)
            jnp.savez(_path, mean=_mean, std=_std)

        means.append(_mean)
        stds.append(_std)
        labels.append(label)

    _name = "Best-Model_Sparse-Conditioning_Original-Data_No-functionals"
    _label = r"$u|D$"
    infer(_name, _label)
    return infer, labels, means, stds


@app.cell(disabled=True)
def _(
    RMSE,
    S,
    T,
    compute_calibration,
    difficulty_and_error,
    labels,
    means,
    plot_RMSEs,
    plot_calibration_curve,
    plot_difficulty_vs_error,
    plot_trajectory_static,
    save,
    stds,
    trajectories_test,
    trajectories_train,
):
    # Example
    _index_P_test = 2
    _plot = plot_trajectory_static(
        T,
        S,
        trajectories_test[_index_P_test],
        pred=means[0][_index_P_test],
        std=stds[0][_index_P_test],
        title="Exemplary posterior trajectory",
    )
    save(
        _plot,
        "Experiments/Burgers-Equation/Plots/Without-functionals/Exemplary-Predicted-Trajectory",
    )

    # RMSE
    _plot = plot_RMSEs(trajectories_test, means, RMSE, T, S, labels)
    save(
        _plot,
        "Experiments/Burgers-Equation/Plots/Without-functionals/RMSE",
    )

    # Sample difficulty vs. error
    difficulty, rmses = difficulty_and_error(
        trajectories_test,
        trajectories_train,
        means[0],
    )
    _plot = plot_difficulty_vs_error(difficulty, rmses, [labels[0]])
    save(
        _plot,
        "Experiments/Burgers-Equation/Plots/Without-functionals/Difficulty",
    )

    # Calibration
    _conf_levels, _coverages = compute_calibration(trajectories_test, means, stds)
    _plot = plot_calibration_curve(_conf_levels, _coverages, labels)
    save(
        _plot,
        "Experiments/Burgers-Equation/Plots/Without-functionals/Calibration",
    )
    print(RMSE(trajectories_test, means[0]))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on functionals
    """)
    return


@app.cell
def _(RegularGridInterpolator, S, T, cond_posterior, gpx, jax, jnp, means):
    T_pde = jnp.linspace(0.1, 4.9, 100)
    S_pde = jnp.linspace(0.1, 4.9, 200)
    evaluation_points = gpx.cartesian_concatenation(T_pde, S_pde)
    nu = 0.1

    # Reference solution and its derivatives on the grid
    m_grid = jnp.zeros_like(means[0][0])
    # m_grid = trajectories_test.mean(axis=0)
    # m_grid = means[0].mean(axis=0)

    m_t_grid = jnp.gradient(m_grid, T, axis=0)
    m_s_grid = jnp.gradient(m_grid, S, axis=1)
    m_ss_grid = jnp.gradient(m_s_grid, S, axis=1)

    m = RegularGridInterpolator((T, S), m_grid, method="linear")
    m_t = RegularGridInterpolator((T, S), m_t_grid, method="linear")
    m_s = RegularGridInterpolator((T, S), m_s_grid, method="linear")
    m_ss = RegularGridInterpolator((T, S), m_ss_grid, method="linear")

    m_vals = m(evaluation_points)
    m_t_vals = m_t(evaluation_points)
    m_s_vals = m_s(evaluation_points)
    m_ss_vals = m_ss(evaluation_points)

    def pde(u):
        def basis(x, i):
            return jnp.zeros_like(x).at[i].set(1.0)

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

    rhs = m_vals * m_s_vals - nu * m_ss_vals - m_t_vals
    y_pde = rhs.reshape(-1, 1)

    cond_posterior.condition_on_functional(pde, y_pde, uncertainty=0.1, vectorize=True)
    return


@app.cell
def _(infer):
    _name = "u|D,PDE_100x200_Reproduction"
    _label = r"$u|D,PDE_{100x200}_Reproduced$"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-around-zero"
    _label = r"$u|D,PDE$ \\{lin. around zero}"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-around-previous-mean"
    _label = r"$u|D,PDE$ \\{lin. around prev. mean}"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = (
        "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-around-ground-truth-mean"
    )
    _label = r"$u|D,PDE$ \\{lin. around true mean}"
    infer(_name, _label)
    return


@app.cell
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-100x200"
    _label = r"$u|D,PDE_{100x200}$"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE"
    _label = "u|D,PDE_15x20"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-Dense"
    _label = "u|D,PDE_30x40"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-40x60"
    _label = "u|D,PDE_40x60"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-15x80"
    _label = "u|D,PDE_15x80"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-30x80"
    _label = r"$u|D,PDE_{30x80}$"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-PDE-80x30"
    _label = r"$u|D,PDE_{80x30}$"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(S_max, cond_posterior, gpx, jax, jnp):
    # Solution is continuous at the boundary
    T_BC = jnp.linspace(0.0, 5.0, 200)
    X_left = gpx.cartesian_concatenation(T_BC, jnp.atleast_2d(jnp.array((0.0))))
    X_right = gpx.cartesian_concatenation(T_BC, jnp.atleast_2d(jnp.array((S_max))))

    def L_continuous(u):
        def diff(x_left, x_right):
            return u(x_left) - u(x_right)

        res = jax.vmap(diff)(X_left, X_right)
        return res

    y_continuous = jnp.zeros((len(X_left), 1))
    cond_posterior.condition_on_functional(L_continuous, y_continuous)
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

    y_smooth = jnp.zeros((len(X_left), 1))
    cond_posterior.condition_on_functional(L_smooth, y_smooth)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-BC-Large"
    _label = "$u|D,BC$"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(cond_posterior, gpx, jax, jnp):
    # Integral over space is constant (in our case 0, because IC's integral is always zero)
    n_S_integration = 200
    n_T_integration = 100
    S_integration = jnp.linspace(0.0, 5.0, n_S_integration)
    T_integration = jnp.linspace(0.0, 5.0, n_T_integration)
    integration_points = gpx.cartesian_concatenation(T_integration, S_integration)

    def space_integral(u):
        values = jax.lax.map(u, integration_points, batch_size=500)
        values = values.reshape(n_T_integration, n_S_integration)
        return jax.scipy.integrate.trapezoid(values, S_integration, axis=-1)

    y_integral = jnp.zeros((n_T_integration, 1))
    cond_posterior.condition_on_functional(space_integral, y_integral)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-Integral-Large"
    _label = "$u|D,INT$"
    infer(_name, _label)
    return


@app.cell(disabled=True)
def _(infer):
    _name = "Best-Model_Sparse-Conditioning_Original-Data_With-BC-and-Integral-Large"
    _label = "$u|D,BC,INT$"
    infer(_name, _label)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualization
    """)
    return


@app.cell(disabled=True)
def _(S, T, means, mo, plot_trajectory_animation, stds, trajectories_test):
    index_P_test = 2
    plot_trajectory_animation(
        T,
        S,
        trajectories_test[index_P_test],
        pred=means[1][index_P_test],
        std=stds[1][index_P_test],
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
def _(RMSE, S, T, labels, means, plot_RMSEs, trajectories_test):
    # RMSE
    plot = plot_RMSEs(trajectories_test, means, RMSE, T, S, labels)

    # save(
    #    plot,
    #    "Experiments/Burgers-Equation/Plots/PDE/RMSE-Scale",
    # )
    plot
    return


@app.cell
def _(RMSE, labels, means, trajectories_test):
    print("Total RMSE:")
    for _label, _mean in zip(labels, means):
        print(f"{_label}:  {RMSE(trajectories_test, _mean):.3f}")
    return


@app.cell
def _(labels, stds):
    print("Mean of standard deviation")
    for _label, _std in zip(labels, stds):
        print(f"{_label}:  {_std.mean():.3f}")
    return


@app.cell
def _(CRPS, labels, means, stds, trajectories_test):
    print("CRPS")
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
    _plot = plot_calibration_curve(conf_levels, coverages, labels)
    # save(_plot, "Experiments/Burgers-Equation/Plots/PDE/Calibration-Scale")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Functional errors
    """)
    return


@app.cell
def _(RMSE, S, jax, jnp, labels, means):
    def analyze_functional_errors(means, labels):
        print("Average space integral error:")
        for _mean, _label in zip(means, labels):
            integrals = jax.scipy.integrate.trapezoid(_mean, S, axis=-1)
            integral_error = RMSE(integrals, 0)
            print(f"   {_label}: {integral_error:.{3}g}")
        print("Average bc discontinuity error:")
        for _mean, _label in zip(means, labels):
            bc_diff = _mean[:, :, 0] - _mean[:, :, -1]
            bc_error = RMSE(jnp.array(bc_diff), 0)
            print(f"   {_label}: {bc_error:.{3}g}")
        print("Average bc differentiability error:")
        for _mean, _label in zip(means, labels):
            bc_diff_diff = (_mean[:, :, 0] - _mean[:, :, 1]) - (
                _mean[:, :, -2] - _mean[:, :, -1]
            )
            bc_error = RMSE(jnp.array(bc_diff_diff), 0)
            print(f"   {_label}: {bc_error:.{3}g}")

    analyze_functional_errors(means, labels)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""

    """)
    return


if __name__ == "__main__":
    app.run()
