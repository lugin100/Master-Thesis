import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
import jax.numpy as jnp


def plot_trajectory_animation(
    S, truth, S_train=None, y_train=None, pred=None, std=None
):
    fig, ax = plt.subplots()
    (line1,) = ax.plot(S, truth[0, :], label="True Solution")
    if S_train is not None and y_train is not None:
        y_train = y_train.reshape((-1, len(S_train)), order="F")
        sparse_factor = truth.shape[0] / y_train.shape[0]
        print(S.shape)
        print(y_train.shape)
        points = ax.scatter(S_train, y_train[0, :], label="Training data")
    if pred is not None:
        (line2,) = ax.plot(S, pred[0, :], label="Posterior mean")
    if std is not None:
        fill = ax.fill_between(
            S,
            pred[0, :] - std[0, :],
            pred[0, :] + std[0, :],
            label="Posterior std",
            alpha=0.6,
        )

    ax.set_xlabel("x")
    ax.set_ylabel("u")
    fig.legend(loc="upper right")
    fig.tight_layout()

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
            dummy = ax.fill_between(
                S, pred[frame, :] - std[frame, :], pred[frame, :] + std[frame, :]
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
