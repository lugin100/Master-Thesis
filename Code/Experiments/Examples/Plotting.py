import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import jax.numpy as jnp
import tueplots
from tueplots import bundles

import matplotlib.style
from matplotlib.ticker import FixedLocator, ScalarFormatter

matplotlib.style.use("default")
plt.rcParams.update(bundles.beamer_moml())
plt.rcParams.update({"figure.dpi": 150})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": "DejaVu Sans"})
c0 = tueplots.constants.color.palettes.tue_plot[1]
c1 = tueplots.constants.color.palettes.tue_plot[0]


def plot_trajectory_animation(
    S_test, truth, S_train=None, y_train=None, pred=None, std=None
):
    fig, ax = plt.subplots()
    (line1,) = ax.plot(S_test, truth[0, :], label="True Solution", color=c0)
    if S_train is not None and y_train is not None:
        y_train = y_train.reshape((-1, len(S_train)))
        sparse_factor = truth.shape[0] / y_train.shape[0]
        points = ax.scatter(S_train, y_train[0, :], label="Training data", color=c0)
    if pred is not None:
        (line2,) = ax.plot(S_test, pred[0, :], label="Posterior mean", color=c1)
    if std is not None:
        fill = ax.fill_between(
            S_test,
            pred[0, :] - std[0, :],
            pred[0, :] + std[0, :],
            label="Posterior Uncertainty",
            alpha=0.4,
            color=c1,
        )
    ax.grid()
    ax.set_xlabel("S")
    ax.set_ylabel("u")
    fig.legend(loc="upper right")

    def update(frame):
        line1.set_ydata(truth[frame, :])
        output = [line1]
        if S_test is not None and y_train is not None:
            if frame % sparse_factor == 0:
                train_index = int(frame / sparse_factor)
                new = jnp.column_stack((S_train, y_train[train_index, :]))
                points.set_offsets(new)
                points.set_alpha(1.0)
                output.append(points)
            else:
                points.set_alpha(0.0)
        if pred is not None:
            line2.set_ydata(pred[frame, :])
            output.append(line2)
        if std is not None:
            deviation = 2 * std[frame, :]
            dummy = ax.fill_between(
                S_test, pred[frame, :] - deviation, pred[frame, :] + deviation
            )
            dp = dummy.get_paths()[0]
            dummy.remove()
            fill.set_paths([dp.vertices])
            output.append(fill)
        return output

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=200, blit=True)
    animation.save(
        filename="Experiments/Animation-Buffer/animation.mp4", writer="ffmpeg"
    )


def plot_trajectory_animation_2D(S, truth, pred=None, std=None):
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    # ax.view_init(elev=65, azim=-60)
    S0, S1 = S[0], S[1]
    # Scale z axis such that truth and pred are always visible
    vmin, vmax = truth.min(), truth.max()
    if pred is not None:
        vmin = min(pred.min(), vmin)
        vmax = min(pred.max(), vmax)

    truth_kwargs = {
        "label": "True Solution",
        "color": c0,
        "vmin": vmin,
        "vmax": vmax,
        "alpha": 0.7,
    }
    ax.plot_surface(S0, S1, truth[0], **truth_kwargs)

    if pred is not None:
        pred_kwargs = {
            "label": "Mean prediction",
            "color": c1,
            "vmin": vmin,
            "vmax": vmax,
            "alpha": 0.7,
        }
        ax.plot_surface(S0, S1, pred[0], **pred_kwargs)
    if std is not None:
        deviation_kwargs = {"label": "Posterior Uncertainty", "alpha": 0.4, "color": c1}
        ax.fill_between(
            S0,
            S1,
            pred[0, :] - 2 * std[0, :],
            S0,
            S1,
            pred[0, :] + 2 * std[0, :],
            **deviation_kwargs,
        )
    ax.grid(True)
    ax.set_xlabel("S0")
    ax.set_ylabel("S1")
    ax.set_zlabel("u")
    ax.set_zlim(vmin, vmax)

    def update(frame):
        # Have to redwraw each frame because plot_surface does not return
        # an object where the plot data can be modified
        ax.clear()
        surface_truth = ax.plot_surface(S0, S1, truth[frame], **truth_kwargs)
        ax.set_xlabel("S0")
        ax.set_ylabel("S1")
        ax.set_zlabel("u")
        ax.set_zlim(vmin, vmax)
        output = [surface_truth]

        if pred is not None:
            surface_mean = ax.plot_surface(S0, S1, pred[frame], **pred_kwargs)
            output.append(surface_mean)
        if std is not None:
            fill = ax.fill_between(
                S0,
                S1,
                pred[0, :] - 2 * std[0, :],
                S0,
                S1,
                pred[0, :] + 2 * std[0, :],
                **deviation_kwargs,
            )
            output.append(fill)
        return output

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=200, blit=False)
    animation.save(
        filename="Experiments/Animation-Buffer/animation.mp4", writer="ffmpeg"
    )


def plot_initial_conditions(S, ics, title):
    plt.plot(S, ics.mT, c=c1)
    plt.xlabel("S")
    plt.ylabel("u")
    plt.grid()
    if title is not None:
        plt.title(title)
    return plt.gca()


def plot_training(loss):
    plt.plot(loss)
    plt.ylabel("NLL")
    plt.xlabel("Iterations")
    plt.grid()
    return plt.gca()


def plot_RMSEs(ground_truth, predictions, RMSE, T_test, S_test, labels):
    if not isinstance(predictions, list):
        predictions = [predictions]
    if not isinstance(labels, list):
        labels = [labels]
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2], hspace=0.3)

    ax_a = fig.add_subplot(gs[:, 0])  # Left: full figure height
    ax_t = fig.add_subplot(gs[0, 1])  # Top right
    ax_s = fig.add_subplot(gs[1, 1])  # Bottom right
    rmse_t = np.array(
        [RMSE(ground_truth, prediction, keepdims=[1]) for prediction in predictions]
    ).T
    rmse_a = np.array(
        [RMSE(ground_truth, prediction, keepdims=[0]) for prediction in predictions]
    ).T
    rmse_s = np.array(
        [RMSE(ground_truth, prediction, keepdims=[2]) for prediction in predictions]
    )
    if ground_truth.ndim == 4:
        rmse_s1 = np.array(
            [RMSE(ground_truth, prediction, keepdims=[3]) for prediction in predictions]
        )
        rmse_s = np.concatenate(
            np.array([(rmse_s[i], rmse_s1[i]) for i in range(len(rmse_s))]), axis=0
        )
    ax_a.boxplot(rmse_a, patch_artist=True, boxprops=dict(facecolor=c1), label=labels)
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
    if ground_truth.ndim == 4:
        labels = sum([[label + "_S_0", label + "_S_1"] for label in labels], [])
    ax_s.plot(S_test, rmse_s.T, label=labels)
    ax_s.set_ylim(0, None)
    ax_s.set_title("RMSE over space", weight="bold")
    ax_s.set_xlabel("S")
    ax_s.set_ylabel("RMSE")
    ax_s.legend()
    fig.tight_layout()
    return fig.gca()


def plot_difficulty_vs_error(difficulty, rmses, labels):
    lim = max(max(max(rmses)), max(difficulty)) * 1.05
    for rmse, label in zip(rmses, labels):
        plt.scatter(difficulty, rmse, marker="x", label=label)
    plt.xlabel("Min RMSE between test IC and train ICs")
    plt.ylabel("RMSE between test trajectory\n and prediction")
    plt.xlim(0, lim)
    plt.ylim(0, lim)
    plt.grid(True, alpha=0.3)
    plt.legend()
    return plt.gca()


def plot_calibration_curve(conf_levels, coverages, labels):
    for coverage, label in zip(coverages, labels):
        plt.plot(conf_levels, coverage, label=label)
    plt.title("Calibration curve", weight="bold")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.xlabel("Predicted Confidence Level")
    plt.ylabel("Empirical Coverage")
    plt.legend()
    plt.grid(True, alpha=0.3)
    return plt.gca()


def plot_parameter_coverage_2D(parameter_sets, dataset_labels, axis_labels):
    for P, label in zip(parameter_sets, dataset_labels):
        plt.scatter(P[:, 0], P[:, 1], marker=".", s=3.0, label=label)
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True)
    plt.xlabel(axis_labels[0])
    plt.ylabel(axis_labels[1])
    plt.legend(facecolor="gray")
    return plt.gca()


breakpoint = -500
focus_multiplier = 3.0


def forward(t):
    return np.where(t < breakpoint, t, breakpoint + (t - breakpoint) * focus_multiplier)


def backward(t):
    return np.where(t < breakpoint, t, (t - breakpoint) / focus_multiplier + breakpoint)


def plot_with_focus(ax, t, x, **kwargs):
    ax.plot(t, x, **kwargs)
    ax.legend(loc="upper left")
    ax.set_xscale("function", functions=(forward, backward))
    ax.grid(True, linewidth=1.0, axis="x")
    major_tick_pos = [-4000, -3500, -3000, -2500, -2000, -1500, -1000, -500, 0]
    minor_tick_pos = [-250, 100]
    ax.xaxis.set_major_locator(FixedLocator(major_tick_pos))
    ax.xaxis.set_minor_locator(FixedLocator(minor_tick_pos))
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    ax.xaxis.set_label_text("Dimensionless time")
