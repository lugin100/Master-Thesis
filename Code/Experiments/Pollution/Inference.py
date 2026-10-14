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
    return jnp, Path, gpx, inference, load_dataset, load_model, prefix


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
    run_name = "Test"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
    opt_posterior = opt_prior * likelihood

    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell
def _(P_test, Path, X_test, cond_posterior, inference, jnp, n_P_test, prefix):
    _name = "Test"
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
