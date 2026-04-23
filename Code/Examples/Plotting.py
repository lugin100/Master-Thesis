import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML


def plot_trajectory_animation(grid, trajectory):
    fig, ax = plt.subplots()
    (line,) = ax.plot(grid[0, :], trajectory[0, :], label="Solution")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    fig.legend(loc="upper right")
    fig.tight_layout()

    def update(frame):
        line.set_ydata(trajectory[frame, :])
        return (line,)

    frames = trajectory.shape[0]
    animation = FuncAnimation(fig, update, frames=frames, interval=100, blit=True)
    plt.close()
    return HTML(animation.to_jshtml())
