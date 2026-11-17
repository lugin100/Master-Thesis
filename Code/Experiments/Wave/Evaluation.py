import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    from pathlib import Path
    from utils.Training import load_dataset
    from utils.Plotting import (
        plot_trajectory_static,
        plot_RMSEs,
        plot_calibration_curve,
        save,
    )
    from utils.Evaluation import (
        RMSE,
        compute_calibration,
        CRPS,
    )

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Wave/Data"  # for file storage
    return (
        CRPS,
        Path,
        RMSE,
        compute_calibration,
        jnp,
        load_dataset,
        plot_RMSEs,
        plot_calibration_curve,
        plot_trajectory_static,
        prefix,
        save,
    )


@app.cell
def _(Path, jnp, load_dataset, prefix):
    n_P_test = 100
    S = jnp.linspace(0, 4, 128)
    T = jnp.linspace(0, 1.0, 128)
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}.npz")

    P_test, X_test, trajectories_test = load_dataset(test_data_path)

    trajectories_test = trajectories_test.reshape(n_P_test, 128, 128)
    return S, T, trajectories_test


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
    labels.append("GO")

    # _mean, _std = load_inference_result("With-PDE-40x60")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 40x60")

    # _mean, _std = load_inference_result("With-PDE-40x60-T_max-half_S_max-half")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 40x60 on T_max/2, S_max/2 cube")

    # _mean, _std = load_inference_result("With-PDE-30x90_S_relevant")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 30x90 on S in [1,3] cube")

    # _mean, _std = load_inference_result("With-PDE-20x130_S_relevant")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 20x130 on S in [1,3] cube")

    # _mean, _std = load_inference_result("With-PDE-90x30_S_relevant")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 90x30 on S in [1,3] cube")

    # _mean, _std = load_inference_result("With-PDE-50x100_S-relevant")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 50x100 on S in [1,3] cube")

    # _mean, _std = load_inference_result("With-PDE-100x200_S-relevant")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 100x200 on S in [1,3] cube")

    # _mean, _std = load_inference_result("With-PDE-100x200_S-relevant_uncertainty=0")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append("With PDE 100x200 on S in #[1,3] cube, 0 uncertainty")

    _mean, _std = load_inference_result("With-PDE-100x200_uncertainty=0")
    means.append(_mean)
    stds.append(_std)
    labels.append("PIGO")
    return labels, means, stds


@app.cell
def _(RMSE, S, T, labels, means, plot_RMSEs, save, trajectories_test):
    _plot = plot_RMSEs(trajectories_test, means, RMSE, T, S, labels)
    save(_plot, "Experiments/Wave/Plots/RMSE-PIGO")
    return


@app.cell
def _(S, T, means, plot_trajectory_static, save, stds, trajectories_test):
    index_P_test = 1
    _plot = plot_trajectory_static(
        T,
        S,
        trajectories_test[index_P_test],
        pred=means[0][index_P_test],
        std=stds[0][index_P_test],
        title="Exemplary GO posterior trajectory",
    )
    save(_plot, "Experiments/Wave/Plots/GO-Example")
    return (index_P_test,)


@app.cell
def _(
    S,
    T,
    index_P_test,
    means,
    plot_trajectory_static,
    save,
    stds,
    trajectories_test,
):
    _plot = plot_trajectory_static(
        T,
        S,
        trajectories_test[index_P_test],
        pred=means[1][index_P_test],
        std=stds[1][index_P_test],
        title="Exemplary PIGO posterior trajectory",
    )
    save(_plot, "Experiments/Wave/Plots/PIGO-Example")
    return


@app.cell
def _(
    compute_calibration,
    labels,
    means,
    plot_calibration_curve,
    save,
    stds,
    trajectories_test,
):
    # Calibration
    conf_levels, coverages = compute_calibration(trajectories_test, means, stds)
    _plot = plot_calibration_curve(conf_levels, coverages, labels)
    save(_plot, "Experiments/Wave/Plots/Calibration-PIGO")
    return


@app.cell
def _(CRPS, labels, means, stds, trajectories_test):
    for label, _mean, _std in zip(labels, means, stds):
        print(f"{label}: {CRPS(trajectories_test, _mean, _std).mean():.4f}")
    return


if __name__ == "__main__":
    app.run()
