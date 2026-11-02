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
    prefix = "Experiments/Wave/Data"  # for file storage
    return Path, gpx, inference, jax, jnp, load_dataset, load_model, prefix


@app.cell
def _(Path, gpx, load_dataset, prefix):
    n_P_test = 100

    cond_data_path = Path(f"{prefix}/Conditioning-Data/512.npz")
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}.npz")
    P_test, X_test, trajectories_test = load_dataset(test_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)

    D = gpx.SeparableDataset(P_cond, X_cond, trajectories_cond[:, None])
    trajectories_test = trajectories_test.reshape(n_P_test, 128, 128)
    return D, P_test, X_test, n_P_test


@app.cell
def _(D, Path, gpx, load_model, prefix):
    model_name = "Baseline"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{model_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood

    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell
def _(P_test, Path, X_test, cond_posterior, inference, jnp, n_P_test, prefix):
    _name = "Baseline"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    # if _path.exists():
    #    raise ValueError("Inference results with this name already exist.")

    # print(f"Running inference for model {_name}")
    # _mean, _std = inference(cond_posterior, P_test, X_test, batch_size_P=1)
    # _mean = _mean.reshape(n_P_test, 128, 128)
    # _std = _std.reshape(n_P_test, 128, 128)
    # jnp.savez(_path, mean=_mean, std=_std)
    return


@app.cell
def _(cond_posterior, gpx, jax, jnp):
    # Condition on PDE

    T_pde = jnp.linspace(0.0, 1.0, 100)
    S_pde = jnp.linspace(0.0, 4.0, 200)
    evaluation_points = gpx.cartesian_concatenation(T_pde, S_pde)
    v_wave = 1.0

    def second_derivative(u, x, axis):
        e = jnp.eye(x.shape[-1], dtype=x.dtype)[axis]

        return jax.jvp(lambda z: jax.jvp(u, (z,), (e,))[1], (x,), (e,))[1]

    def pde(u):
        def pde_at(x):
            du_dtt = second_derivative(u, x, 0)
            du_dss = second_derivative(u, x, 1)

            return du_dtt - v_wave**2 * du_dss

        return jax.lax.map(pde_at, evaluation_points, batch_size=200)

    y_pde = jnp.zeros((len(evaluation_points), 1))

    cond_posterior.condition_on_functional(pde, y_pde, uncertainty=0.0, vectorize=True)
    return


@app.cell
def _(P_test, Path, X_test, cond_posterior, inference, jnp, n_P_test, prefix):
    _name = "With-PDE-100x200_uncertainty=0"
    _path = Path(f"{prefix}/Inference-Results/{_name}.npz")
    if _path.exists():
        raise ValueError("Inference results with this name already exist.")

    print(f"Running inference for model {_name}")
    _mean, _std = inference(cond_posterior, P_test, X_test, batch_size_P=1)
    _mean = _mean.reshape(n_P_test, 128, 128)
    _std = _std.reshape(n_P_test, 128, 128)
    jnp.savez(_path, mean=_mean, std=_std)
    return


if __name__ == "__main__":
    app.run()
