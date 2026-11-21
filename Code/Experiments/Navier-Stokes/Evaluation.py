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
    from utils.Plotting import (
        plot_RMSEs_4d,
        plot_calibration_curve,
        plot_trajectory_animation_2D,
        save,
    )
    from utils.Evaluation import (
        RMSE,
        CRPS,
        compute_calibration,
    )
    from utils.Training import load_dataset

    jax.config.update("jax_enable_x64", True)
    prefix = "Experiments/Navier-Stokes/Data"
    return (
        CRPS,
        Path,
        RMSE,
        compute_calibration,
        ex,
        jnp,
        load_dataset,
        mo,
        plot_RMSEs_4d,
        plot_calibration_curve,
        plot_trajectory_animation_2D,
        prefix,
        save,
    )


@app.cell
def _(ex, jnp):
    S_max = 1.0
    n_S_test = 50
    S_test = ex.make_grid(2, S_max, n_S_test)

    T_max = 2.0
    n_T_test = 40
    T_test, dT_test = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)
    return S_max, S_test, T_test, n_S_test, n_T_test


@app.cell
def _(Path, load_dataset, n_S_test, n_T_test, prefix):
    # Load ground truth data
    n_P_test = 100
    _path = Path(f"{prefix}/Test-Data/{n_P_test}.npz")
    P_test, X_test, y_test = load_dataset(_path)
    y_test = y_test.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
    return (y_test,)


@app.cell
def _(Path, jnp, prefix):
    def load_result(name):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        results = jnp.load(path)
        return results["mean"], results["std"]

    return (load_result,)


@app.cell
def _(Path, jnp, load_result, prefix):
    _mean1, _std1 = load_result("PDE_around-previous-prediction_20x25x25_1")
    _mean2, _std2 = load_result("PDE_around-previous-prediction_20x25x25_2")
    _mean3, _std3 = load_result("PDE_around-previous-prediction_20x25x25_3")
    _mean4, _std4 = load_result("PDE_around-previous-prediction_20x25x25_4")

    _mean1[25:50] = _mean2[:25]
    _mean1[50:75] = _mean3[:25]
    _mean1[75:] = _mean4[:25]
    _std1[25:50] = _std2[:25]
    _std1[50:75] = _std3[:25]
    _std1[75:] = _std4[:25]

    _path = Path(
        f"{prefix}/Inference-Results/PDE_around-previous-prediction_20x25x25.npz"
    )
    jnp.savez(_path, mean=_mean1, std=_std1)
    return


@app.cell
def _(load_result):
    means = []
    stds = []
    labels = []

    _mean, _std = load_result("baseline-Matern")
    means.append(_mean[:25])
    stds.append(_std[:25])
    labels.append(r"$\tau=\infty$")

    # _mean, _std = load_result("PDE_around-zero_20x25x25")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append(r"PDE lin. around zero")

    # _mean, _std = load_result("PDE_around-ground-truth_20x25x25")
    # means.append(_mean)
    # stds.append(_std)
    # labels.append(r"$u|D,PDE$ \\ lin. around true value")

    _mean, _std = load_result("PDE_around-previous-prediction_20x25x25_tau=100_1")
    means.append(_mean[:25])
    stds.append(_std[:25])
    labels.append(r"$\tau=100$")

    # _mean, _std = load_result("PDE_around-previous-prediction_20x25x25_tau=0.2_1")
    # means.append(_mean[:25])
    # stds.append(_std[:25])
    # labels.append(r"$u|D,PDE\; \tau=0.2$")

    _mean, _std = load_result("PDE_around-previous-prediction_20x25x25")
    means.append(_mean[:25])
    stds.append(_std[:25])
    labels.append(r"$\tau=0.1$")

    # _mean, _std = load_result("PDE_around-previous-prediction_20x25x25_tau=0.05_1")
    # means.append(_mean[:25])
    # stds.append(_std[:25])
    # labels.append(r"$u|D,PDE\; \tau=0.05$")

    _mean, _std = load_result("PDE_around-previous-prediction_20x25x25_tau=0.01_1")
    means.append(_mean[:25])
    stds.append(_std[:25])
    labels.append(r"$\tau=0.01$")

    _mean, _std = load_result("PDE_around-previous-prediction_20x25x25_tau=0_1")
    means.append(_mean[:25])
    stds.append(_std[:25])
    labels.append(r"$\tau=0$")
    return labels, means, stds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualization
    """)
    return


@app.cell(disabled=True)
def _(S_test, means, plot_trajectory_animation_2D, y_test):
    _index_P_test = 5
    plot_trajectory_animation_2D(
        S_test, y_test[_index_P_test], pred=means[0][_index_P_test]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Evaluation
    """)
    return


@app.cell
def _(
    RMSE,
    S_max,
    T_test,
    jnp,
    labels,
    means,
    n_S_test,
    plot_RMSEs_4d,
    save,
    y_test,
):
    _plot = plot_RMSEs_4d(
        y_test[:25], means, RMSE, T_test, jnp.linspace(0, S_max, n_S_test), labels
    )
    save(_plot, "Experiments/Navier-Stokes/Plots/RMSE_tau")
    return


@app.cell
def _(CRPS, labels, means, stds, y_test):
    for label, _mean, _std in zip(labels, means, stds):
        print(f"{label}: {CRPS(y_test[:25], _mean, _std).mean():.4f}")
    return


@app.cell
def _(
    compute_calibration,
    labels,
    means,
    plot_calibration_curve,
    save,
    stds,
    y_test,
):
    # Calibration
    conf_levels, coverages = compute_calibration(y_test[:25], means, stds)
    _plot = plot_calibration_curve(conf_levels, coverages, labels)
    save(_plot, "Experiments/Navier-Stokes/Plots/Calibration_tau")
    return


if __name__ == "__main__":
    app.run()
