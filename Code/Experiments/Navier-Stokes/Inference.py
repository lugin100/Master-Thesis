import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp
    from pathlib import Path
    import gpjax as gpx
    from utils.Model import load_model

    from utils.Training import load_dataset
    from utils.Evaluation import inference

    jax.config.update("jax_enable_x64", True)  # Double precision

    prefix = "Experiments/Navier-Stokes/Data"
    return Path, gpx, inference, jnp, load_dataset, load_model, mo, prefix


@app.cell
def _(jnp):
    # Space domain
    n_S_test = 50

    # Time domain
    T_max = 2.0
    n_T_test = 40
    n_T_train = 20
    T_test, dT_test = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)
    T_train, dT_train = jnp.linspace(0, T_max, n_T_train, retstep=True, endpoint=False)
    return n_S_test, n_T_test


@app.cell
def _(Path, gpx, load_dataset, prefix):
    n_P_cond = 512
    cond_data_path = Path(f"{prefix}/Conditioning-Data/{n_P_cond}.npz")

    P_cond, X_cond, y_cond = load_dataset(cond_data_path)
    D = gpx.SeparableDataset(P_cond, X_cond, y_cond)
    print(D)
    return (D,)


@app.cell
def _(Path, load_dataset, n_S_test, n_T_test, prefix):
    n_P_test = 100
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}.npz")

    P_test, X_test, y_test = load_dataset(test_data_path)
    y_test = y_test.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
    return P_test, X_test, n_P_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checkpoint loading
    """)
    return


@app.cell
def _(D, Path, gpx, load_model, prefix):
    run_name = "New-Test"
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
    ## Inference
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
    n_S_test,
    n_T_test,
    prefix,
):
    def infer(name):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        print(f"Running inference for model {name}")
        mean, std = inference(
            cond_posterior, P_test, X_test, batch_size_P=1, batch_size_X=-1
        )
        mean = mean.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        std = std.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        jnp.savez(path, mean=mean, std=std)

    infer("baseline")
    return


if __name__ == "__main__":
    app.run()
