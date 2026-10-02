import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import jax.numpy as jnp
import tueplots
from tueplots import bundles
import numpy as np
import matplotlib.style
from matplotlib.ticker import FixedLocator, ScalarFormatter

matplotlib.style.use("default")
plt.rcParams.update(bundles.beamer_moml())
plt.rcParams.update({"figure.dpi": 150})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": "DejaVu Sans"})
c0 = tueplots.constants.color.palettes.tue_plot[1]
c1 = tueplots.constants.color.palettes.tue_plot[0]


breakpoint = -500
focus_multiplier = 3.0


def forward(t):
    return np.where(t < breakpoint, t, breakpoint + (t - breakpoint) * focus_multiplier)


def backward(t):
    return np.where(t < breakpoint, t, (t - breakpoint) / focus_multiplier + breakpoint)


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
