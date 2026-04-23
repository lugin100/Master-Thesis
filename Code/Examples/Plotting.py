import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML


def plot_trajectory_animation(grid, truth, pred=None, std=None):
    fig, ax = plt.subplots()
    (line1,) = ax.plot(grid, truth[0, :], label="True Solution")
    if pred is not None:
        (line2,) = ax.plot(grid, pred[0, :], label="Posterior mean")
    if std is not None:
        fill = ax.fill_between(
            grid, pred[0, :] - std[0, :], pred[0, :] + std[0, :], label="Posterior std"
        )

    ax.set_xlabel("x")
    ax.set_ylabel("u")
    fig.legend(loc="upper right")
    fig.tight_layout()

    def update(frame):
        line1.set_ydata(truth[frame, :])
        output = [line1]
        if pred is not None:
            line2.set_ydata(pred[frame, :])
            output.append(line2)
        if std is not None:
            dummy = ax.fill_between(
                grid, pred[frame, :] - std[frame, :], pred[frame, :] + std[frame, :]
            )
            dp = dummy.get_paths()[0]
            dummy.remove()
            fill.set_paths([dp.vertices])
            output.append(fill)
        return output

    frames = truth.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=100, blit=True)
    plt.close()
    return HTML(animation.to_jshtml())
