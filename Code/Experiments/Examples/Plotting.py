import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
import jax.numpy as jnp
import tueplots
from tueplots import bundles

plt.rcParams.update(bundles.beamer_moml())
plt.rcParams.update({"figure.dpi": 150})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": "DejaVu Sans"})
c0 = tueplots.constants.color.palettes.tue_plot[1]
c1 = tueplots.constants.color.palettes.tue_plot[0]


def plot_trajectory_animation(
    S, truth, S_train=None, y_train=None, pred=None, std=None
):
    fig, ax = plt.subplots()
    (line1,) = ax.plot(S, truth[0, :], label="True Solution", color=c0)
    if S_train is not None and y_train is not None:
        y_train = y_train.reshape((-1, len(S_train)))
        sparse_factor = truth.shape[0] / y_train.shape[0]
        points = ax.scatter(S_train, y_train[0, :], label="Training data", color=c0)
    if pred is not None:
        (line2,) = ax.plot(S, pred[0, :], label="Posterior mean", color=c1)
    if std is not None:
        fill = ax.fill_between(
            S,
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
        if S is not None and y_train is not None:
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
                S, pred[frame, :] - deviation, pred[frame, :] + deviation
            )
            dp = dummy.get_paths()[0]
            dummy.remove()
            fill.set_paths([dp.vertices])
            output.append(fill)
        return output

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=200, blit=True)
    plt.close()
    return HTML(animation.to_jshtml())


def plot_trajectory_animation_2D(S, truth, pred=None, std=None):
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    # ax.view_init(elev=65, azim=-60)
    S0, S1 = S[0], S[1]
    vmin, vmax = truth.min(), truth.max()
    plot_kwargs = {"label": "True Solution", "color": c1, "vmin": vmin, "vmax": vmax}
    ax.plot_surface(S0, S1, truth[0], **plot_kwargs)

    # if pred is not None:
    #    (line2,) = ax.plot(S, pred[0, :], label="Posterior mean", color=c1)
    # if std is not None:
    #    fill = ax.fill_between(
    #        S,
    #        pred[0, :] - std[0, :],
    #        pred[0, :] + std[0, :],
    #        label="Posterior Uncertainty",
    #        alpha=0.4,
    #        color=c1,
    #    )
    ax.grid(True)
    ax.set_xlabel("S0")
    ax.set_ylabel("S1")
    ax.set_zlabel("u")
    ax.set_zlim(vmin, vmax)

    def update(frame):
        # Have to redwraw each frame because plot_surface does not return
        # an object where the plot data can be modified
        ax.clear()
        surface = ax.plot_surface(S0, S1, truth[frame], **plot_kwargs)
        ax.set_xlabel("S0")
        ax.set_ylabel("S1")
        ax.set_zlabel("u")
        ax.set_zlim(vmin, vmax)
        return [surface]
        # if S is not None and y_train is not None:
        #    if frame % sparse_factor == 0:
        #        train_index = int(frame / sparse_factor)
        #        new = jnp.column_stack((S_train, y_train[train_index, :]))
        #        points.set_offsets(new)
        #        points.set_alpha(1.0)
        #        output.append(points)
        #    else:
        #        points.set_alpha(0.0)
        # if pred is not None:
        #    line2.set_ydata(pred[frame, :])
        #    output.append(line2)
        # if std is not None:
        #    deviation = 2 * std[frame, :]
        #    dummy = ax.fill_between(
        #        S, pred[frame, :] - deviation, pred[frame, :] + deviation
        #    )
        #    dp = dummy.get_paths()[0]
        #    dummy.remove()
        #    fill.set_paths([dp.vertices])
        #    output.append(fill)

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=200, blit=False)
    plt.close()
    return HTML(animation.to_jshtml())


def plot_initial_conditions(S, ics, title):
    plt.plot(S, ics.mT, c=c1)
    plt.xlabel("S")
    plt.ylabel("u")
    plt.grid()
    if title is not None:
        plt.title(title)
    plt.show()


def plot_training(loss):
    plt.plot(loss)
    plt.ylabel("NLL")
    plt.xlabel("Iterations")
    plt.grid()
    plt.show()
