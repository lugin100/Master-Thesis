import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp

    import exponax as ex

    from pathlib import Path
    from utils.Training import load_dataset
    from utils.Plotting import plot_initial_conditions, save, plot_trajectory_static
    import gpjax as gpx

    return (
        Path,
        ex,
        gpx,
        jax,
        jnp,
        load_dataset,
        mo,
        plot_initial_conditions,
        plot_trajectory_static,
        save,
    )


@app.cell
def _(jax):
    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Wave/Data"  # for file storage
    return (prefix,)


@app.cell
def _(jnp):
    S_max = 4.0
    n_S = 128
    S, dS = jnp.linspace(0, S_max, n_S, retstep=True, endpoint=False)

    T_max = 1.0
    n_T = 128
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    time_subsample_factor = 8  # for training, validation and conditioning data

    v_wave = 1.0
    return S, S_max, T, dT, n_S, n_T, time_subsample_factor, v_wave


@app.cell
def _(S_max, dT, ex, jax, jnp, n_S, n_T, v_wave):
    def generate_initial_conditions(key, n):
        gb_gen = ex.ic.RandomGaussianBlobs(
            1, position_range=(0.5, 0.5), variance_range=(0.01, 0.03)
        )
        grf_gen = ex.ic.GaussianRandomField(1, powerlaw_exponent=4.5)
        v_gen = ex.ic.GaussianRandomField(1, powerlaw_exponent=5)

        gb_key, grf_key, v_key = jax.random.split(key, 3)
        gb_keys = jax.random.split(gb_key, n)
        grf_keys = jax.random.split(grf_key, n)
        v_keys = jax.random.split(v_key, n)

        n_ic = int(n_S / 4)
        gb_ics = jax.vmap(lambda key: gb_gen(n_ic, key=key))(gb_keys).squeeze(1)
        grf_ics = jax.vmap(lambda key: grf_gen(n_ic, key=key))(grf_keys).squeeze(1)
        v_ics = jax.vmap(lambda key: v_gen(n_ic, key=key))(v_keys).squeeze(1)

        initial_u = gb_ics * 100.0 * grf_ics
        initial_v = v_ics * 100
        return jnp.concatenate((initial_u, initial_v), axis=1)

    def compute_numerical_ground_truth(ics):
        h_0 = jnp.zeros((len(ics), n_S))
        bounds = (int(3.0 / 8.0 * n_S), int(5.0 / 8.0 * n_S))
        u, v = jnp.split(ics, 2, axis=1)
        h_0 = h_0.at[:, bounds[0] : bounds[1]].set(u)
        v_0 = jnp.zeros_like(h_0)
        v_0 = v_0.at[:, bounds[0] : bounds[1]].set(v)
        h_0 = h_0[:, None]
        v_0 = v_0[:, None]
        u_0 = jnp.concatenate([h_0, v_0], axis=1)
        stepper = ex.stepper.Wave(1, S_max, n_S, dT, speed_of_sound=v_wave)

        def compute_single_trajectory(p):
            return ex.rollout(stepper, n_T - 1, include_init=True)(p)

        trajectories = jax.vmap(compute_single_trajectory)(u_0)
        trajectories = trajectories[:, :, 0].squeeze()
        return trajectories

    return compute_numerical_ground_truth, generate_initial_conditions


@app.cell
def _(
    compute_numerical_ground_truth,
    ex,
    generate_initial_conditions,
    jax,
    mo,
):
    ics = generate_initial_conditions(jax.random.key(85736), 10)
    trj = compute_numerical_ground_truth(ics)
    animation = ex.viz.animate_state_1d(trj[3, :, None])
    animation.save(
        filename="Experiments/Animation-Buffer/animation.mp4", writer="ffmpeg"
    )
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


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
        ics = generate_initial_conditions(key, n_P)
        trajectories = compute_numerical_ground_truth(ics)

        if time_subsample_factor is not None:
            T_sub = T[::time_subsample_factor]
            trajectories = trajectories[:, ::time_subsample_factor]
        else:
            T_sub = T

        if n_S_sub is not None:
            S_sub = jnp.linspace(0, S_max, n_S_sub, endpoint=False)

            # Subsample space with ex.map_between_resolutions
            def downsample(u):
                return ex.map_between_resolutions(u[None, :], n_S_sub)

            trajectories = jax.vmap(jax.vmap(downsample))(trajectories).squeeze(2)
        else:
            S_sub = S
        P = ics
        X = gpx.cartesian_concatenation(T_sub, S_sub)
        y = trajectories.ravel()
        jnp.savez(path, P=P, X=X, y=y)

    return (generate_dataset,)


@app.cell
def _(Path, generate_dataset, prefix, time_subsample_factor):
    # Train data
    train_data_path = Path(f"{prefix}/Train-Data/1024.npz")
    n_P_train = 1024
    seed_train = 9375593
    n_S_train = 20
    if not train_data_path.exists():
        generate_dataset(
            seed_train, train_data_path, n_P_train, time_subsample_factor, n_S_train
        )
    return n_P_train, n_S_train, train_data_path


@app.cell
def _(Path, generate_dataset, n_S_train, prefix, time_subsample_factor):
    # Conditioning data
    cond_data_path = Path(f"{prefix}/Conditioning-Data/512.npz")
    n_P_cond = 1024
    seed_cond = 758393675
    n_S_cond = n_S_train
    if not cond_data_path.exists():
        generate_dataset(
            seed_cond, cond_data_path, n_P_cond, time_subsample_factor, n_S_cond
        )
    return (cond_data_path,)


@app.cell
def _(Path, generate_dataset, n_S_train, prefix, time_subsample_factor):
    # Validation data
    val_data_path = Path(f"{prefix}/Validation-Data/128.npz")
    n_P_val = 128
    seed_val = 10246756
    n_S_val = n_S_train

    if not val_data_path.exists():
        generate_dataset(
            seed_val, val_data_path, n_P_val, time_subsample_factor, n_S_val
        )
    return


@app.cell
def _(Path, generate_dataset, prefix):
    # Test data
    test_data_path = Path(f"{prefix}/Test-Data/100.npz")
    n_P_test = 100
    seed_test = 934566

    if not test_data_path.exists():
        generate_dataset(seed_test, test_data_path, n_P_test)
    return n_P_test, test_data_path


@app.cell
def _(
    cond_data_path,
    load_dataset,
    n_P_test,
    n_P_train,
    n_S,
    n_S_train,
    n_T,
    test_data_path,
    time_subsample_factor,
    train_data_path,
):
    P_train, X_train, trajectories_train = load_dataset(train_data_path)
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    trajectories_train = trajectories_train.reshape(
        n_P_train, int(n_T / time_subsample_factor), n_S_train
    )
    trajectories_test = trajectories_test.reshape(n_P_test, n_T, n_S)
    return P_train, X_train, trajectories_test, trajectories_train


@app.cell
def _(P_train, X_train, trajectories_test, trajectories_train):
    print(P_train.shape)
    print(X_train.shape)
    print(trajectories_train.shape)
    print(trajectories_test.shape)
    return


@app.cell
def _(S, plot_initial_conditions, save, trajectories_test):
    _plot = plot_initial_conditions(
        S, trajectories_test[:10, 0], "Initial condition test set samples"
    )
    save(_plot, "Experiments/Wave/Plots/ICs")
    return


@app.cell
def _(S, T, plot_trajectory_static, save, trajectories_test):
    _plot = plot_trajectory_static(
        T, S, trajectories_test[1], title="Exemplary Trajectory"
    )
    save(_plot, "Experiments/Wave/Plots/Example-Solution")
    return


if __name__ == "__main__":
    app.run()
