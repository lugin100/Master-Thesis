import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Simple example of learning the 1-dimensional wave equation

    Designed to showcase the workflow.
    Contains everything from data generation, defining and training the model,
    conditioning on data & functionals, running inference and evaluation. Only the plotting code for the animations is hidden away.
    Uses <11GB of VRAM if on GPU, but is also feasible on CPU.
    Does not use deep kernel learning.
    """)
    return


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    import exponax as ex
    import gpjax as gpx
    from Examples.Plotting import plot_trajectory_animation

    jax.config.update("jax_enable_x64", True)  # Double precision
    return ex, gpx, jax, jnp, plot_trajectory_animation


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Domain setup

    The wave lives in a one-dimensional space plus time domain.

    The configuration space we learn over is one-dimensional and its values describe the speed of wave-propagation, a parameter of the PDE.
    """)
    return


@app.cell
def _(gpx, jnp):
    # Space domain
    S_max = 1.0
    n_S_test = 100
    S_test = jnp.linspace(0, S_max, n_S_test, endpoint=False)

    # Time domain
    T_max = 1.0
    n_T_test = 30
    T_test, dT = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)

    X_test = gpx.cartesian_concatenation(T_test, S_test)

    # Configuration domain
    # (Here: 'speed_of_sound' parameter)
    n_P_test = 10
    P_test = jnp.linspace(0.5, 2, n_P_test, endpoint=True)[:, None]
    return (
        P_test,
        S_max,
        S_test,
        T_test,
        X_test,
        dT,
        n_P_test,
        n_S_test,
        n_T_test,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ground truth generation

    via a numerical PDE solver (exponax)
    """)
    return


@app.cell
def _(P_test, S_max, S_test, dT, ex, jax, jnp, n_S_test, n_T_test):
    def compute_numerical_ground_truth():
        # Initial condition: Sine displacement, zero velocity
        h_0 = jnp.sin(2 * jnp.pi * S_test[None, :] / S_max)
        v_0 = jnp.zeros_like(h_0)
        u_0 = jnp.concatenate([h_0, v_0], axis=0)

        def compute_single_trajectory(v):
            stepper = ex.stepper.Wave(1, S_max, n_S_test, dT, speed_of_sound=v)
            return ex.rollout(stepper, n_T_test - 1, include_init=True)(u_0)

        # vmap over configurations
        solutions = jax.vmap(compute_single_trajectory)(P_test)
        return solutions[:, :, 0, :]  # Extract displacement dimension

    return (compute_numerical_ground_truth,)


@app.cell
def _(S_test, compute_numerical_ground_truth, mo, plot_trajectory_animation):
    solution_test = compute_numerical_ground_truth()
    plot_trajectory_animation(S_test, solution_test[0])
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return (solution_test,)


@app.cell
def _(P_test, S_test, T_test, gpx, jnp, solution_test):
    # Training data is sparse subset of test data
    P_train = P_test[::2]
    T_train = T_test[::5]
    S_train = S_test[::10]
    solution_train = solution_test[::2, ::5, ::10]

    print(solution_train.shape)
    # y_train_ravelled = solution_train.ravel()
    # y_train_multioutput = jnp.array([y_train_ravelled, 1.0*y_train_ravelled, 1.3*y_train_ravelled]).mT
    solution_train_multioutput = jnp.stack(
        [solution_train, 1.3 * solution_train, 1.5 * solution_train], axis=3
    )
    print(solution_train_multioutput.shape)
    y_train_multioutput = (
        solution_train_multioutput.reshape(5, -1, 3)
        .reshape(5, -1)
        .reshape(-1)
        .reshape(300, 3)
    )
    print(y_train_multioutput.shape)
    X_train = gpx.cartesian_concatenation(T_train, S_train)
    D = gpx.SeparableDataset(A=P_train, B=X_train, y=y_train_multioutput)
    # print(D.__repr__())
    return D, P_train, S_train, T_train, solution_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model definition

    We define a prior over the spatiotemporal domain and over the configuation space.

    They are then combined to a separable prior.
    """)
    return


app._unparsable_cell(
    r"""
    kernel_X = Matern32(active_dims=[0, 1])
    coreg_key = jax.random.key(78421782)
    coreg = gpx.parameters.CoregionalizationMatrix(num_outputs=3, rank=0, key=coreg_key)
    print(coreg.B)
    kernel_X = gpx.kernels.ICMKernel(
        base_kernel=kernel_X,
        coregionalization_matrix=coreg,
    )
    meanf_X = zero_mean()
    prior_X = gpx.gps.Prior(mean_function=meanf_X, kernel=kernel_X)
    kernel_P = Matern32(active_dims=[0])
    meanf_P = zero_mean()
    prior_P = gpx.gps.Prior(mean_function=meanf_P, kernel=kernel_P)
    prior = separable_gps.SeparablePrior(prior_P, prior_X)
    prior.
    likelihood = gpx.likelihoods.MultiOutputGaussian(num_datapoints=D.n, num_outputs=3, obs_stddev=0.001)

    posterior = prior * likelihood
    """,
    name="_",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parameter optimization (training)
    """)
    return


@app.cell
def _(D, gpx, posterior):
    nll = -gpx.objectives.separable_conjugate_mll(posterior, D)

    print("Marginal NLL before optimization: ", nll)

    opt_posterior, history = gpx.fit_scipy(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(p, d),
        train_data=D,
    )
    nll = -gpx.objectives.separable_conjugate_mll(opt_posterior, D)
    print("Marginal NLL after optimization: ", nll)
    return (opt_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on data
    """)
    return


@app.cell
def _(D, opt_posterior):
    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on functionals
    """)
    return


@app.cell
def _(T_train, gpx, jnp):
    # Middle is fixed

    middle = jnp.atleast_2d(jnp.array((0.5)))
    X_middle = gpx.cartesian_concatenation(T_train, middle)
    y_middle = jnp.zeros((len(X_middle), 1))
    # cond_posterior.condition_on_functional(lambda u: jax.vmap(u)(X_middle), y_middle)
    return


@app.cell
def _(T_train, gpx, jnp):
    # Boundaries are fixed

    boundaries = jnp.array([0.0, 1.0])
    X_BC = gpx.cartesian_concatenation(T_train, boundaries)

    y_BC = jnp.zeros((len(X_BC), 1))
    # cond_posterior.condition_on_functional(lambda u: jax.vmap(u)(X_BC), y_BC)
    return


@app.cell
def _(T_train, gpx, jax, jnp):
    # Solution is differentiable at the boundary

    X_left = gpx.cartesian_concatenation(T_train, jnp.atleast_2d(jnp.array((0.0))))
    X_right = gpx.cartesian_concatenation(T_train, jnp.atleast_2d(jnp.array((1.0))))

    def L_smooth(u):
        grad = jax.grad(u)

        def diff(x_left, x_right):
            return grad(x_left)[1] - grad(x_right)[1]

        res = jax.vmap(diff)(X_left, X_right)
        return res

    y_smooth = jnp.zeros((len(X_left), 1))
    # cond_posterior.condition_on_functional(L_smooth, y_smooth)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inference
    """)
    return


@app.cell
def _(P_test, X_test, cond_posterior, jnp, n_P_test, n_S_test, n_T_test):
    latent_dist = cond_posterior.predict(
        P_test, X_test, return_covariance_type="diagonal", jitter=1e-9
    )
    predictive_dist = latent_dist

    predictive_mean = predictive_dist.mean.reshape((n_P_test, n_T_test, n_S_test, 3))
    predictive_std = jnp.sqrt(predictive_dist.variance).reshape(
        (n_P_test, n_T_test, n_S_test, 3)
    )

    print("Mean has Nan: ", jnp.any(jnp.isnan(predictive_mean)))
    print("Min covariance value: ", predictive_dist.variance.min())
    return predictive_mean, predictive_std


@app.cell
def _(
    P_test,
    P_train,
    S_test,
    S_train,
    mo,
    plot_trajectory_animation,
    predictive_mean,
    predictive_std,
    solution_test,
    solution_train,
):
    index_P_test = 0
    index_y_test = 0
    _y_train = solution_train[P_train.squeeze() == P_test[index_P_test]].ravel()
    print(_y_train.shape)
    if len(_y_train) == 0:
        _y_train = None
    plot_trajectory_animation(
        S_test,
        solution_test[index_P_test],
        S_train,
        _y_train,
        predictive_mean[index_P_test, :, :, index_y_test],
        predictive_std[index_P_test, :, :, index_y_test],
    )
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


if __name__ == "__main__":
    app.run()
