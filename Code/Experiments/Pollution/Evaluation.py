import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    return


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from matplotlib import pyplot as plt
    from utils.Evaluation import (
        RMSE,
    )
    from pathlib import Path
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Pollution/Data"  # for file storage
    return Path, RMSE, jnp, load_dataset, np, plt, prefix


@app.cell
def _(Path, load_dataset, prefix):
    n_P_test = 100
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}-ic-values.npz")

    P_test, X_test, trajectories_test = load_dataset(test_data_path)

    trajectories_test = trajectories_test.reshape(n_P_test, 70, 50, 50)
    return (trajectories_test,)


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

    _mean, _std = load_inference_result("Test")
    means.append(_mean)
    stds.append(_std)
    labels.append("Baseline")

    _mean, _std = load_inference_result("RBF-Test-with-L_PDE")
    means.append(_mean)
    stds.append(_std)
    labels.append("With PDE")
    return labels, means


@app.cell
def _(RMSE, jnp, labels, means, np, plt, trajectories_test):
    def plot_RMSEs(ground_truth, predictions, RMSE, T_test, S_test, labels):
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(labels, list):
            labels = [labels]

        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        ax_a = axs[0, 0]
        ax_t = axs[0, 1]
        ax_sx = axs[1, 0]
        ax_sy = axs[1, 1]

        rmse_a = np.array(
            [RMSE(ground_truth, prediction, keepdims=[0]) for prediction in predictions]
        ).T
        rmse_t = np.array(
            [RMSE(ground_truth, prediction, keepdims=[1]) for prediction in predictions]
        ).T
        rmse_sx = np.array(
            [RMSE(ground_truth, prediction, keepdims=[2]) for prediction in predictions]
        ).T
        rmse_sy = np.array(
            [RMSE(ground_truth, prediction, keepdims=[3]) for prediction in predictions]
        ).T

        ax_a.boxplot(rmse_a, patch_artist=True)  # , boxprops=dict(facecolor=c1))
        ax_a.set_xticklabels(labels, rotation=45, ha="right")
        ax_a.set_ylim(0, None)
        ax_a.set_title("RMSE over configurations", weight="bold")
        ax_a.set_ylabel("RMSE")

        ax_t.plot(T_test, rmse_t, label=labels)
        ax_t.set_title("RMSE over time", weight="bold")
        ax_t.set_ylim(0, None)
        ax_t.set_xlabel("T")
        ax_t.set_ylabel("RMSE")
        ax_t.legend()

        ax_sx.plot(S_test, rmse_sx, label=labels)
        ax_sx.set_ylim(0, None)
        ax_sx.set_title("RMSE over first space coordinate", weight="bold")
        ax_sx.set_xlabel("S")
        ax_sx.set_ylabel("RMSE")
        ax_sx.legend()

        ax_sy.plot(S_test, rmse_sy, label=labels)
        ax_sy.set_ylim(0, None)
        ax_sy.set_title("RMSE over second space coordinate", weight="bold")
        ax_sy.set_xlabel("S")
        ax_sy.set_ylabel("RMSE")
        ax_sy.legend()

        fig.tight_layout()
        return fig.gca()

    print(trajectories_test.mean())
    plot_RMSEs(
        trajectories_test,
        means,
        RMSE,
        jnp.linspace(0, 5, 70),
        jnp.linspace(0, 5, 50),
        labels,
    )
    return (plot_RMSEs,)


@app.cell
def _(RMSE, jnp, labels, plot_RMSEs, trajectories_test):
    plot_RMSEs(
        trajectories_test,
        jnp.mean(trajectories_test, axis=0),
        RMSE,
        jnp.linspace(0, 5, 70),
        jnp.linspace(0, 5, 50),
        labels,
    )
    return


if __name__ == "__main__":
    app.run()
