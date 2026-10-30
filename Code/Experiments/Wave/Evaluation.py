import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    from pathlib import Path
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Pollution/Data"  # for file storage
    return Path, jnp, load_dataset, prefix


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    from pathlib import Path
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Wave/Data"  # for file storage
    return Path, jnp, load_dataset, prefix


@app.cell
def _(Path, load_dataset, prefix):
    n_P_test = 100
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}.npz")

    P_test, X_test, trajectories_test = load_dataset(test_data_path)

    trajectories_test = trajectories_test.reshape(n_P_test, 128, 128)
    return


@app.cell
def _(Path, jnp, prefix):
    def load_inference_result(name):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        if not path.exists():
            raise ValueError(
                "Inference result does not exist. Make sure to produce it first."
            )
        results = jnp.load(path)
        return results["mean"], results["std"]

    return (load_inference_result,)


@app.cell
def _(load_inference_result):
    means = []
    stds = []
    labels = []

    _mean, _std = load_inference_result("Baseline")
    means.append(_mean)
    stds.append(_std)
    labels.append("Baseline")

    _mean, _std = load_inference_result("Baseline-2")
    means.append(_mean)
    stds.append(_std)
    labels.append("With PDE")
    return


if __name__ == "__main__":
    app.run()
