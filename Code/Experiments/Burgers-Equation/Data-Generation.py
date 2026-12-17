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
    from utils.Training import load_dataset
    from utils.Plotting import (
        plot_initial_conditions,
        plot_trajectory_animation,
        plot_trajectory_static,
        save,
    )
    import gpjax as gpx

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Burgers-Equation/Data"  # for file storage
    return (
        Path,
        ex,
        gpx,
        jax,
        jnp,
        load_dataset,
        plot_initial_conditions,
        plot_trajectory_animation,
        plot_trajectory_static,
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
    S_max = 5.0
    n_S = 80
    S = ex.make_grid(1, S_max, n_S).squeeze()

    # Time domain
    T_max = 5.0
    n_T = 70
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    time_subsample_factor = 5  # for training, validation and conditioning data
    return S, S_max, T, dT, n_S, n_T, time_subsample_factor


@app.cell
def _(S, S_max, dT, ex, jax, jnp, n_S, n_T):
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
            [initial_fn(S[None, :]) for initial_fn in initial_fns]
        )
        return ic_params, ic_discretizations.squeeze()

    def compute_numerical_ground_truth(ics):
        def compute_single_trajectory(p):
            stepper = ex.stepper.Burgers(1, S_max, n_S, dT, conservative=True, order=4)
            return ex.rollout(stepper, n_T - 1, include_init=True)(p[None, :])

        trajectories = jax.vmap(compute_single_trajectory)(ics)
        return trajectories[:, :, 0, :]  # Extract displacement dimension

    return compute_numerical_ground_truth, generate_initial_conditions


@app.cell
def _(
    S,
    S_max,
    T,
    compute_numerical_ground_truth,
    ex,
    generate_initial_conditions,
    gpx,
    jax,
    jnp,
):
    def generate_dataset(seed, path, n_P, time_subsample_factor=None, n_S_sub=None):
        key = jax.random.PRNGKey(seed)
        P, ics = generate_initial_conditions(key, n_P)
        trajectories = compute_numerical_ground_truth(ics)

        if time_subsample_factor is not None:
            T_sub = T[::time_subsample_factor]
            trajectories = trajectories[:, ::5, :]
        else:
            T_sub = T

        if n_S_sub is not None:
            S_sub = ex.make_grid(1, S_max, n_S_sub).squeeze()

            # Subsample space with ex.map_between_resolutions
            def downsample(u):
                return ex.map_between_resolutions(u[None, :], n_S_sub)

            trajectories = jax.vmap(jax.vmap(downsample))(trajectories).squeeze(-2)
        else:
            S_sub = S

        X = gpx.cartesian_concatenation(T_sub, S_sub)
        jnp.savez(path, P=ics, X=X, y=trajectories.ravel())

    return (generate_dataset,)


@app.cell
def _(Path, generate_dataset, prefix, time_subsample_factor):
    # Train data
    train_data_path = Path(f"{prefix}/Train-Data/5000-ic-values.npz")
    n_P_train = 5000
    seed_train = 13278923
    n_S_train = 20
    if not train_data_path.exists():
        generate_dataset(
            seed_train, train_data_path, n_P_train, time_subsample_factor, n_S_train
        )
    return n_S_train, train_data_path


@app.cell
def _(Path, generate_dataset, n_S_train, prefix, time_subsample_factor):
    # Conditioning data
    cond_data_path = Path(f"{prefix}/Conditioning-Data/512-ic-values.npz")
    n_P_cond = 512
    seed_cond = 89824903
    n_S_cond = n_S_train
    if not cond_data_path.exists():
        generate_dataset(
            seed_cond, cond_data_path, n_P_cond, time_subsample_factor, n_S_cond
        )
    return (cond_data_path,)


@app.cell
def _(Path, generate_dataset, n_S_train, prefix, time_subsample_factor):
    # Validation data
    val_data_path = Path(f"{prefix}/Validation-Data/128-ic-values.npz")
    n_P_val = 128
    seed_val = 89342892
    n_S_val = n_S_train

    if not val_data_path.exists():
        generate_dataset(
            seed_val, val_data_path, n_P_val, time_subsample_factor, n_S_val
        )
    return


@app.cell
def _(Path, generate_dataset, prefix):
    # Test data
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    n_P_test = 100
    seed_test = 76218727

    if not test_data_path.exists():
        generate_dataset(seed_test, test_data_path, n_P_test)
    return (test_data_path,)


@app.cell
def _(cond_data_path, load_dataset, test_data_path, train_data_path):
    P_train, X_train, trajectories_train = load_dataset(train_data_path)
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    trajectories_train = trajectories_train.reshape(5000, 14, 20)
    trajectories_test = trajectories_test.reshape(100, 70, 80)
    return P_train, X_train, trajectories_test, trajectories_train


@app.cell
def _(P_train, X_train, trajectories_train):
    print(P_train.shape)
    print(X_train.shape)
    print(trajectories_train.shape)
    return


@app.cell
def _(S, plot_initial_conditions, save, trajectories_test):
    # Data visualizations
    plot = plot_initial_conditions(
        S, trajectories_test[:20, 0, :], "Initial Condition Test Set Samples"
    )
    save(plot, "Experiments/Burgers-Equation/Plots/IC-Samples")
    return


@app.cell
def _(S_max, jnp, n_S_train, plot_initial_conditions, trajectories_train):
    plot_initial_conditions(
        jnp.linspace(0, S_max, n_S_train), trajectories_train[:20, 0, :], "Train set"
    )
    return


@app.cell
def _(S, T, mo, plot_trajectory_animation, trajectories_test):
    plot_trajectory_animation(
        T, S, trajectories_test[2], title="Ground truth trajectory", filename="Burgers-Data-Example"
    )
    mo.video("Experiments/Animation-Buffer/Burgers-Data-Example.mp4")
    return


@app.cell
def _(S, T, plot_trajectory_static, save, trajectories_test):
    _plot = plot_trajectory_static(
        T, S, trajectories_test[2], title="Exemplary ground truth trajectory"
    )
    save(_plot, "Experiments/Burgers-Equation/Plots/Exemplary-Trajectory")
    return


if __name__ == "__main__":
    app.run()
