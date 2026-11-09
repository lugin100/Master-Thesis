import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp
    from Plotting import (
        plot_RMSEs,
        plot_calibration_curve,
        plot_trajectory_animation_2D,
    )
    from utils.Evaluation import (
        RMSE,
        CRPS,
        compute_calibration,
    )

    jax.config.update("jax_enable_x64", True)
    # prefix = "Experiments/Navier-Stokes/Data"
    return (
        CRPS,
        RMSE,
        compute_calibration,
        jnp,
        mo,
        plot_RMSEs,
        plot_calibration_curve,
        plot_trajectory_animation_2D,
    )


app._unparsable_cell(
    r"""
    def load_result(name)
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        results = jnp.load(path)
        return results["mean"], results["std"]

    """,
    name="_",
)


@app.cell
def _(load_result):
    means = []
    stds = []
    labels = []

    _mean, _std = load_result("baseline")
    means.append(_mean)
    stds.append(_std)
    labels.append("Baseline")
    return labels, means, stds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Visualization
    """)
    return


@app.cell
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
def _(RMSE, S_max, T_test, jnp, labels, means, n_S_test, plot_RMSEs, y_test):
    plot_RMSEs(y_test, means, RMSE, T_test, jnp.linspace(0, S_max, n_S_test), labels)
    return


@app.cell
def _(CRPS, labels, means, stds, y_test):
    for label, _mean, _std in zip(labels, means, stds):
        print(f"{label}: {CRPS(y_test, _mean, _std).mean():.4f}")
    return


@app.cell
def _(
    compute_calibration,
    labels,
    means,
    plot_calibration_curve,
    stds,
    y_test,
):
    # Calibration
    conf_levels, coverages = compute_calibration(y_test, means, stds)
    plot_calibration_curve(conf_levels, coverages, labels)
    return


if __name__ == "__main__":
    app.run()
