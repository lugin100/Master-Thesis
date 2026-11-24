import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp
    import exponax as ex
    from pathlib import Path
    import gpjax as gpx
    from utils.Plotting import (
        plot_parameter_coverage_2D,
        plot_trajectory_animation_2D,
        plot_2d_state,
        save,
    )
    from utils.Training import load_dataset
    import matplotlib.pyplot as plt

    jax.config.update("jax_enable_x64", True)  # Double precision

    prefix = "Experiments/Navier-Stokes/Data"
    return (
        Path,
        ex,
        gpx,
        jax,
        jnp,
        load_dataset,
        mo,
        plot_2d_state,
        plot_parameter_coverage_2D,
        plot_trajectory_animation_2D,
        plt,
        prefix,
        save,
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
def _(
    S_max,
    S_test,
    S_train,
    T_test,
    T_train,
    dT_test,
    dT_train,
    ex,
    gpx,
    jax,
    jnp,
    n_S_test,
    n_S_train,
    n_T_test,
    n_T_train,
):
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

    def generate_sparse_data(seed, n_P, path):
        key = jax.random.PRNGKey(seed)
        X_train = gpx.cartesian_concatenation(T_train, S_train.reshape((2, -1)).mT)
        P, stepper_input = generate_navier_stokes_parameters(key, n_P)
        trajectories = compute_numerical_ground_truth(
            stepper_input, n_S_train, n_T_train, dT_train
        )
        trajectories = trajectories.ravel()
        jnp.savez(path, P=P, X=X_train, y=trajectories)

    def generate_dense_data(seed, n_P, path):
        key = jax.random.PRNGKey(seed)
        X_test = gpx.cartesian_concatenation(T_test, S_test.reshape((2, -1)).mT)
        P_test, stepper_input = generate_navier_stokes_parameters(key, n_P)
        trajectories = compute_numerical_ground_truth(
            stepper_input, n_S_test, n_T_test, dT_test
        )
        trajectories = trajectories.ravel()
        jnp.savez(path, P=P_test, X=X_test, y=trajectories)

    return (
        compute_numerical_ground_truth,
        generate_dense_data,
        generate_sparse_data,
    )


@app.cell
def _(Path, generate_sparse_data, load_dataset, n_S_train, n_T_train, prefix):
    _name = "1000"
    _path = Path(f"{prefix}/Train-Data/{_name}.npz")
    _seed = 87124926
    n_P_train = 1000

    if not _path.exists():
        generate_sparse_data(_seed, n_P_train, _path)
    P_train, X_train, y_train = load_dataset(_path)
    y_train = y_train.reshape(n_P_train, n_T_train, n_S_train, n_S_train)
    return P_train, X_train, n_P_train, y_train


@app.cell
def _(Path, generate_sparse_data, load_dataset, prefix):
    _name = "64"
    _path = Path(f"{prefix}/Validation-Data/{_name}.npz")
    _seed = 12347892
    n_P_val = 100

    if not _path.exists():
        generate_sparse_data(_seed, n_P_val, _path)
    P_val, X_val, y_val = load_dataset(_path)
    return (P_val,)


@app.cell
def _(Path, generate_sparse_data, load_dataset, prefix):
    _name = "512"
    _path = Path(f"{prefix}/Conditioning-Data/{_name}.npz")
    _seed = 47573927
    n_P_cond = 512

    if not _path.exists():
        generate_sparse_data(_seed, n_P_cond, _path)
    P_cond, X_cond, y_cond = load_dataset(_path)
    return (P_cond,)


@app.cell
def _(Path, generate_dense_data, load_dataset, n_S_test, n_T_test, prefix):
    _name = "100"
    _path = Path(f"{prefix}/Test-Data/{_name}.npz")
    _seed = 89409272
    n_P_test = 100

    if not _path.exists():
        generate_dense_data(_seed, n_P_test, _path)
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
def _(P_cond, P_test, P_train, P_val, plot_parameter_coverage_2D, save):
    # Plot Parameter coverage
    _plot = plot_parameter_coverage_2D(
        [P_train, P_cond, P_val, P_test],
        dataset_labels=[
            r"$P_\textrm{train}$",
            r"$P_\textrm{cond}$",
            r"$P_\textrm{val}$",
            r"$P_\textrm{test}$",
        ],
        axis_labels=["Diffusivity", "Drag"],
    )
    save(_plot, "Experiments/Navier-Stokes/Plots/Parameter-Coverage")
    return


@app.cell(disabled=True)
def _(S_test, mo, plot_trajectory_animation_2D, y_test):
    # Plot datasets
    _index_P_test = 4
    # print(P_test[_index_P_test])
    plot_trajectory_animation_2D(S_test, y_test[_index_P_test])
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell
def _(
    S_test,
    compute_numerical_ground_truth,
    dT_test,
    jnp,
    n_S_test,
    n_T_test,
    plot_2d_state,
    plt,
    save,
):
    fig = plt.figure(figsize=(22 / 2.54, 26 / 2.54))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.1, wspace=0.01)
    # Top plot: centered, same size as the other plots
    ax_top = fig.add_subplot(gs[0, :], projection="3d")
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0)
    ax_top.remove()
    ax_top = fig.add_subplot(gs_top[0, 0])
    ax_top.remove()
    ax_top = fig.add_subplot(gs_top[0, 1])
    ax_top.remove()

    # Centered subplot using a nested grid
    gs_top = gs[0, :].subgridspec(1, 3, width_ratios=[1, 1, 1])
    ax1 = fig.add_subplot(gs_top[0, 1], projection="3d")

    # Bottom four plots
    ax2 = fig.add_subplot(gs[1, 0], projection="3d")
    ax3 = fig.add_subplot(gs[1, 1], projection="3d")
    ax4 = fig.add_subplot(gs[2, 0], projection="3d")
    ax5 = fig.add_subplot(gs[2, 1], projection="3d")

    # 1. Initial condition
    _params = {"drag": jnp.array([10**0]), "diffusivity": jnp.array([10 ** (-1)])}
    _u = compute_numerical_ground_truth(_params, n_S_test, n_T_test, dT_test)
    plot_2d_state(S_test, _u[0, 0], zmax=0.6, title=r"$t=0$", ax=ax1)
    ax1.set_zlabel(r"$u$")

    # Upper left: drag = 10^0, diffusivity = 10^-5
    _params = {"drag": jnp.array([10**0]), "diffusivity": jnp.array([10 ** (-5)])}
    _u = compute_numerical_ground_truth(_params, n_S_test, n_T_test, dT_test)
    plot_2d_state(
        S_test, _u[0, -1], zmax=3.6, title=r"$t=2,\ \lambda=10^0,\ v=10^{-5}$", ax=ax2
    )

    # Upper right: drag = 10^0, diffusivity = 10^-1
    _params = {"drag": jnp.array([10**0]), "diffusivity": jnp.array([10 ** (-1)])}
    _u = compute_numerical_ground_truth(_params, n_S_test, n_T_test, dT_test)
    plot_2d_state(
        S_test, _u[0, -1], zmax=0.6, title=r"$t=2,\ \lambda=10^0,\ v=10^{-1}$", ax=ax3
    )

    # Lower left: drag = 10^-4, diffusivity = 10^-5
    _params = {"drag": jnp.array([10 ** (-4)]), "diffusivity": jnp.array([10 ** (-5)])}
    _u = compute_numerical_ground_truth(_params, n_S_test, n_T_test, dT_test)
    plot_2d_state(
        S_test,
        _u[0, -1],
        zmax=0.6,
        title=r"$t=2,\ \lambda=10^{-4},\ v=10^{-5}$",
        ax=ax4,
    )

    # Lower right: drag = 10^-4, diffusivity = 10^-1
    _params = {"drag": jnp.array([10 ** (-4)]), "diffusivity": jnp.array([10 ** (-1)])}
    _u = compute_numerical_ground_truth(_params, n_S_test, n_T_test, dT_test)
    plot_2d_state(
        S_test,
        _u[0, -1],
        zmax=0.6,
        title=r"$t=2,\ \lambda=10^{-4},\ v=10^{-1}$",
        ax=ax5,
    )

    fig.gca()
    save(fig, "Experiments/Navier-Stokes/Plots/Problem-Examples")
    return


@app.cell
def _(jnp, y_test):
    trajectories_test = y_test

    # Test which functionals are fulfilled

    print(
        jnp.abs(
            trajectories_test[:, :, 0, :]
            + trajectories_test[:, :, -1, :]
            + trajectories_test[:, :, :, 0]
            + trajectories_test[:, :, :, -1]
        ).mean()
    )
    # -> Space interval borders are 0
    return


if __name__ == "__main__":
    app.run()
