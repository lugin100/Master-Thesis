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

    Designed to showcase the workflow. \
    Contains everything from data generation, defining and training the model,
    conditioning on data & functionals, running inference and evaluation. Only the plotting code for the animations is hidden away. \
    Uses <11GB of VRAM.
    """)
    return


@app.cell
def _():
    import jax
    import jax.numpy as jnp
    import exponax as ex
    import gpjax as gpx
    from Examples.Plotting import plot_trajectory_animation
    from gpjax.mean_functions import Zero as zero_mean
    from gpjax.kernels import Matern32
    from gpjax import separable_gps

    jax.config.update("jax_enable_x64", True)  # Double precision
    return (
        Matern32,
        ex,
        gpx,
        jax,
        jnp,
        plot_trajectory_animation,
        separable_gps,
        zero_mean,
    )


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

        # vmap over configuration space
        solutions = jax.vmap(compute_single_trajectory)(P_test)
        return solutions[:, :, 0, :]  # Extract displacement dimension

    return (compute_numerical_ground_truth,)


@app.cell
def _(S_test, compute_numerical_ground_truth, plot_trajectory_animation):
    solution_test = compute_numerical_ground_truth()

    plot_trajectory_animation(S_test, solution_test[0])
    return (solution_test,)


@app.cell
def _(P_test, S_test, T_test, gpx, jnp, solution_test):
    # Training data is sparse subset of test data
    P_train = P_test[::2]
    T_train = T_test[::5]
    S_train = S_test[::10]
    solution_train = solution_test[::2, ::5, ::10]
    X_train = gpx.cartesian_concatenation(T_train, S_train)
    _y_train = solution_train.ravel()[:, None]
    _y_train = jnp.column_stack([_y_train, 2 * _y_train])
    print(_y_train.shape)
    D = gpx.SeparableDataset(A=P_train, B=X_train, y=_y_train)
    return D, P_train, S_train, T_train, solution_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model definition

    We define a prior over the spatiotemporal domain and over the configuation space.

    They are then combined to a separable prior.
    """)
    return


@app.cell
def _(D, Matern32, gpx, jax, separable_gps, zero_mean):
    kernel_X = Matern32(active_dims=[0, 1])
    coreg = gpx.parameters.CoregionalizationMatrix(
        num_outputs=2, rank=1, key=jax.random.key(2389)
    )

    meanf_X = zero_mean()
    prior_X = gpx.gps.Prior(mean_function=meanf_X, kernel=kernel_X)
    kernel_P = Matern32(active_dims=[0])
    kernel_P = gpx.kernels.ICMKernel(kernel_P, coreg)
    meanf_P = zero_mean()
    prior_P = gpx.gps.Prior(mean_function=meanf_P, kernel=kernel_P)
    prior = separable_gps.SeparablePrior(prior_P, prior_X)
    likelihood = gpx.likelihoods.MultiOutputGaussian(
        num_datapoints=D.n, num_outputs=2, obs_stddev=0.001
    )

    return likelihood, prior


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parameter optimization (training)
    """)
    return


@app.cell
def _(D, gpx, likelihood, prior):
    nll = -gpx.objectives.separable_conjugate_mll(prior, likelihood, D)

    print("Marginal NLL before optimization: ", nll)

    opt_prior, history = gpx.fit_scipy(
        model=prior,
        objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(
            p, likelihood, d
        ),
        train_data=D,
    )
    nll = -gpx.objectives.separable_conjugate_mll(opt_prior, likelihood, D)
    print("Marginal NLL after optimization: ", nll)

    opt_posterior = opt_prior * likelihood
    return (opt_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on data
    """)
    return


@app.cell
def _(D, opt_posterior):
    opt_posterior.condition_on_data(D, jitter=1e-9)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditioning on functionals
    """)
    return


@app.cell
def _(T_train, gpx, jax, jnp, opt_posterior):
    # Middle is fixed

    middle = jnp.atleast_2d(jnp.array((0.5)))
    X_middle = gpx.cartesian_concatenation(T_train, middle)
    y_middle = jnp.zeros((len(X_middle), 1))
    opt_posterior.condition_on_functional(lambda u: jax.vmap(u)(X_middle), y_middle)
    return


@app.cell
def _(T_train, gpx, jax, jnp, opt_posterior):
    # Boundaries are fixed

    boundaries = jnp.array([0.0, 1.0])
    X_BC = gpx.cartesian_concatenation(T_train, boundaries)

    y_BC = jnp.zeros((len(X_BC), 1))
    opt_posterior.condition_on_functional(lambda u: jax.vmap(u)(X_BC), y_BC)
    return


@app.cell
def _(T_train, gpx, jax, jnp, opt_posterior):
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
    opt_posterior.condition_on_functional(L_smooth, y_smooth)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inference
    """)
    return


@app.cell
def _(P_test, X_test, jnp, n_P_test, n_S_test, n_T_test, opt_posterior):
    latent_dist = opt_posterior.predict(
        P_test, X_test, return_covariance_type="diagonal", jitter=1e-9
    )
    predictive_dist = latent_dist

    predictive_mean = predictive_dist.mean.reshape((n_P_test, n_T_test, n_S_test))
    predictive_std = jnp.sqrt(predictive_dist.variance).reshape(
        (n_P_test, n_T_test, n_S_test)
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
    plot_trajectory_animation,
    predictive_mean,
    predictive_std,
    solution_test,
    solution_train,
):
    index_P_test = 1
    _y_train = solution_train[P_train.squeeze() == P_test[index_P_test]].ravel()
    if len(_y_train) == 0:
        _y_train = None
    plot_trajectory_animation(
        S_test,
        solution_test[index_P_test],
        S_train,
        _y_train,
        predictive_mean[index_P_test],
        predictive_std[index_P_test],
    )
    return


if __name__ == "__main__":
    app.run()
