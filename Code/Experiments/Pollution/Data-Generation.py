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
    from utils.Training import load_dataset

    # from Plotting import plot_initial_conditions
    import gpjax as gpx

    return Path, ex, gpx, jax, jnp, load_dataset, mo


@app.cell
def _(jax):
    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Pollution/Data"  # for file storage
    return (prefix,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Domain configuration

    Space and time values for which the PDE is solved
    """)
    return


@app.cell
def _(jnp):
    # Space domain
    S_max = 5.0
    n_S = 50
    S, dS = jnp.linspace(0, S_max, n_S, retstep=True, endpoint=False)

    # Time domain
    T_max = 5.0
    n_T = 70
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    time_subsample_factor = 5  # for training, validation and conditioning data
    return S, S_max, T, dT, n_S, n_T, time_subsample_factor


@app.cell
def _(S_max, dT, ex, jax, jnp, n_S, n_T):
    def generate_initial_conditions(key, n):
        ic_gen = ex.ic.RandomGaussianBlobs(
            num_spatial_dims=2,
            domain_extent=S_max,
            num_blobs=1,
            position_range=(0.5, 0.5),
        )
        keys = jax.random.split(key, n)

        return jax.vmap(lambda key: ic_gen(n_S, key=key))(keys).squeeze(1)

    def compute_numerical_ground_truth(ics):
        def compute_single_trajectory(p):
            v = jnp.array((0, -0.6))
            stepper = ex.stepper.AdvectionDiffusion(
                2, S_max, n_S, dT, diffusivity=0.04, velocity=v
            )
            return ex.rollout(stepper, n_T - 1, include_init=True)(p[None, :])

        trajectories = jax.vmap(compute_single_trajectory)(ics)
        return trajectories.squeeze(2)

    return compute_numerical_ground_truth, generate_initial_conditions


@app.cell
def _(compute_numerical_ground_truth, generate_initial_conditions, jax):
    ic = generate_initial_conditions(jax.random.key(781327312), 10)
    compute_numerical_ground_truth(ic).shape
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
            trajectories = trajectories[:, ::5, :]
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
        P = ics[:, 15:35, 15:35].reshape(n_P, -1)
        X = gpx.cartesian_concatenation(
            gpx.cartesian_concatenation(T_sub, S_sub), S_sub
        )
        y = trajectories.ravel()
        jnp.savez(path, P=P, X=X, y=y)

    return (generate_dataset,)


@app.cell
def _(Path, generate_dataset, prefix, time_subsample_factor):
    # Train data
    train_data_path = Path(f"{prefix}/Train-Data/1000-ic-values.npz")
    n_P_train = 1000
    seed_train = 87128972
    n_S_train = 20
    if not train_data_path.exists():
        generate_dataset(
            seed_train, train_data_path, n_P_train, time_subsample_factor, n_S_train
        )
    return n_P_train, n_S_train, train_data_path


@app.cell
def _(Path, generate_dataset, n_S_train, prefix, time_subsample_factor):
    # Conditioning data
    cond_data_path = Path(f"{prefix}/Conditioning-Data/1024-ic-values.npz")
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
    val_data_path = Path(f"{prefix}/Validation-Data/128-ic-values.npz")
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
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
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
    test_data_path,
    train_data_path,
):
    P_train, X_train, trajectories_train = load_dataset(train_data_path)
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    trajectories_train = trajectories_train.reshape(n_P_train, 14, 20, 20)
    trajectories_test = trajectories_test.reshape(n_P_test, 70, 50, 50)
    return P_train, X_train, trajectories_test, trajectories_train


@app.cell
def _(P_train, X_train, trajectories_train):
    print(P_train.shape)
    print(X_train.shape)
    print(trajectories_train.shape)
    return


@app.cell
def _(ex, mo, trajectories_test):
    animation = ex.viz.animate_state_2d(trajectories_test.sum(axis=0)[:, None])
    animation.save(
        filename="Experiments/Animation-Buffer/animation.mp4", writer="ffmpeg"
    )
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell
def _(jnp, trajectories_test):
    # Test which functionals are fulfilled
    print(trajectories_test.sum(axis=[-1, -2]))
    # -> Space Integral is constant over time, but not across samples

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


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
