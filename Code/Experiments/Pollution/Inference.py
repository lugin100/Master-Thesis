import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import jax
    from jax import numpy as jnp
    import gpjax as gpx

    from pathlib import Path
    from utils.Model import load_model
    from utils.Training import load_dataset
    from utils.Evaluation import inference

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Pollution/Data"  # for file storage
    return Path, gpx, inference, jax, jnp, load_dataset, load_model, prefix


@app.cell
def _(Path, gpx, load_dataset, prefix):
    n_P_test = 100

    cond_data_path = Path(f"{prefix}/Conditioning-Data/1024-ic-values.npz")
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}-ic-values.npz")
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    D = gpx.SeparableDataset(P_cond, X_cond, trajectories_cond[:, None])
    trajectories_test = trajectories_test.reshape(n_P_test, 70, 50, 50)
    return D, P_test, X_test, n_P_test


@app.cell
def _(D, Path, gpx, load_model, prefix):
    run_name = "RBF-Test"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood

    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell
def _(gpx, jax, jnp):
    # Boundary values are zero
    X_upper = gpx.cartesian_concatenation(
        jnp.linspace(0, 5, 50, endpoint=True), jnp.array(5.0)[None]
    )
    X_right = gpx.cartesian_concatenation(
        jnp.array(5.0)[None], jnp.linspace(0, 5, 50, endpoint=False)
    )
    boundary_points = gpx.cartesian_concatenation(
        jnp.linspace(0, 5, 70), jnp.concatenate((X_upper, X_right))
    )

    def L_boundary(u):
        return jax.vmap(u)(boundary_points)

    # y_boundary = jnp.zeros((len(boundary_points), 1))
    # cond_posterior.condition_on_functional(L_boundary, y_boundary)
    return


@app.cell
def _(gpx, jax, jnp):
    # Integral over space is constant (in our case 0, because IC's integral is always zero)
    integration_points = gpx.cartesian_concatenation(
        jnp.linspace(0, 5, 70),
        gpx.cartesian_concatenation(jnp.linspace(0, 5, 50), jnp.linspace(0, 5, 50)),
    )

    def space_integral_dt(u):
        values = jax.vmap(u)(integration_points)
        values = values.reshape(70, 50, 50)
        integral = values.sum(axis=-1).sum(xis=-1)
        return jnp.gradient(integral)

    # y_int = jnp.zeros((70, 1))
    # cond_posterior.condition_on_functional(space_integral_dt, y_int)
    return


@app.cell
def _(cond_posterior, gpx, jax, jnp):
    # PDE
    T_collocation = jnp.linspace(0.1, 4.9, 5)
    S_collocation = jnp.linspace(0.1, 4.9, 5)
    collocation_points = gpx.cartesian_concatenation(
        T_collocation, gpx.cartesian_concatenation(S_collocation, S_collocation)
    )
    nu = 0.01

    def pde(u):
        jac = jax.jacfwd(u)

        def pde_at(x):
            du_dt = jac(x)[..., 0]
            du_dss1 = jax.jacfwd(lambda x: jac(x)[..., 1])(x)[..., 1]
            du_dss2 = jax.jacfwd(lambda x: jac(x)[..., 2])(x)[..., 2]
            return du_dt - nu * (du_dss1 + du_dss2)

        return jax.vmap(pde_at)(collocation_points)

    y_pde = jnp.zeros((len(collocation_points), 1))
    cond_posterior.condition_on_functional(pde, y_pde, vectorize=True)
    return


@app.cell
def _(P_test, Path, X_test, cond_posterior, inference, jnp, n_P_test, prefix):
    _name = "RBF-Test-with-L_PDE"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        raise ValueError("Inference results with this name already exist.")

    print(f"Running inference for model {_name}")
    _mean, _std = inference(
        cond_posterior, P_test, X_test, batch_size_P=10, batch_size_X=10000
    )
    _mean = _mean.reshape(n_P_test, 70, 50, 50)
    _std = _std.reshape(n_P_test, 70, 50, 50)
    jnp.savez(_path, mean=_mean, std=_std)
    return


if __name__ == "__main__":
    app.run()
