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

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Burgers-Equation/Data"  # for file storage
    return Path, ex, jax, jnp, prefix


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Domain configuration

    Space and time values for which the PDE is solved
    """)
    return


@app.cell
def _(ex, jnp, n_S_test):
    # Space domain
    S_max = 5.0
    n_S = 80
    S = ex.make_grid(1, S_max, n_S_test).squeeze()

    # Time domain
    T_max = 5.0
    n_T = 70
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    time_subsample_factor = 5  # for training, vaidation and conditioning data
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
    return (n_S_train,)


@app.cell
def _(Path, generate_training_data, n_S_train, prefix, time_subsample_factor):
    # Conditioning data
    cond_data_path = Path(f"{prefix}/Conditioning-Data/1024-ic-values.npz")
    n_P_cond = 1024
    seed_cond = 89824903
    n_S_cond = n_S_train
    if not cond_data_path.exists():
        generate_training_data(
            seed_cond, cond_data_path, n_P_cond, time_subsample_factor, n_S_cond
        )
    return


app._unparsable_cell(
    r"""
    # Validation data
    val_data_path = Path(f"{prefix}/Validation-Data/128-ic-values.npz")
    n_P_val = 128
    seed_val = 89342892
    n_S_val = n_S_train

    if not val_data_path.exists():
        generate_training_data(seed_val, val_data_path, n_P_val, ,time_subsample_factor, n_S_val)
    """,
    name="_",
)


@app.cell
def _(Path, generate_test_data, prefix):
    # Test data
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    n_P_test = 100
    seed_test = 76218727

    if not test_data_path.exists():
        generate_test_data(seed_test, test_data_path, n_P_test)
    return


if __name__ == "__main__":
    app.run()
