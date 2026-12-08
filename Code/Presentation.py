import marimo

__generated_with = "0.23.16"
app = marimo.App(
    width="medium",
    layout_file="layouts/Presentation.slides.json",
)


@app.cell
def _():
    import marimo as mo
    import jax
    import numpy as np
    import jax.numpy as jnp
    import exponax as ex
    import gpjax as gpx
    from utils.Plotting import plot_trajectory_animation
    from gpjax.mean_functions import Zero as zero_mean
    from gpjax.kernels import Matern52
    from gpjax import separable_gps

    jax.config.update("jax_enable_x64", True)  # Double precision
    return (
        Matern52,
        ex,
        gpx,
        jax,
        jnp,
        mo,
        np,
        plot_trajectory_animation,
        zero_mean,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # <center><span style="color:rgb(165, 30, 55)">Physics-informed Gaussian Operators</span></center>
    <br>
    <center>Master's Thesis Presentation by Luis Gindorf<br>

    Supervision by Tim Weiland</center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Motivation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    - Simulation is important across science and engineering
    - Complex dynamical systems can rarely be solved analytically
    - Recently, ML methods need large simulated datasets
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Numerical methods and ML surrogate methods have different properties:

    | Numerical methods | vs | ML surrogate models |
    | ----------------- | ---|------------- |
    | Error bounds || No error quantification |
    | Physical grounding || Unphysical solutions |
    | Do not amortize $\rightarrow$ slow || Amortized $\rightarrow$ fast inference |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PIGO: Model that combines the advantages of numerical and surrogate models
    <br>
    - Amortizes over training set of trajectories
    - Provides structured uncertainty estimate
    - Can incorporate physical information $\rightarrow$ physical grounding
    - Is differentiable
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## <center>Physics-informed Gaussian <span style="color:rgb(165, 30, 55)">Operator</span></center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    - Setup: Operator learning
    - Learn $p \mapsto u_p$, where $p$ and $u_p$ are functions on domain $\mathrm{X}$
    - Here: $p \in \mathrm{P}$ is a vector
    - Amortize over $\mathrm{P}$ by learning from examples $(p, u_p(X))$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Example: The one-dimensional wave equation
    <br>
    - Very simple, introductory example
    - Goal: Learn trajectory from wave speed parameter, with fixed initial condition
    - Generate data with numerical solver (exponax)
    """)
    return


@app.cell(hide_code=True)
def _(ex, gpx, jax, jnp, mo, np):
    # Space domain
    S_max = 1.0
    n_S_test = 100
    S_test, dS = jnp.linspace(0, S_max, n_S_test, retstep=True, endpoint=False)

    # Time domain
    T_max = 1.0
    n_T_test = 100
    T_test, dT = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)

    X_test = gpx.cartesian_concatenation(T_test, S_test)

    # Configuration domain
    # (Here: 'speed_of_sound' parameter)
    n_P_test = 50
    P_test = jnp.linspace(0.5, 2, n_P_test, endpoint=True)[:, None]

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

    solution_test = compute_numerical_ground_truth()
    values = np.array(P_test.squeeze())
    slider = mo.ui.slider(steps=values, label="Wave speed p")
    return P_test, S_test, T_test, X_test, slider, solution_test, values


@app.cell(hide_code=True)
def _(
    S_test,
    T_test,
    mo,
    np,
    plot_trajectory_animation,
    slider,
    solution_test,
    values,
):
    mo.hstack([slider, mo.md(f"p: {slider.value:.2f}")])
    p_test_index = np.where(values==slider.value)[0][0]
    plot_trajectory_animation(T_test, S_test, solution_test[p_test_index])
    mo.video("Experiments/Animation-Buffer/animation.mp4")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## <center>Physics-informed <span style="color:rgb(165, 30, 55)">Gaussian</span> Operator</center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    - Simple idea: Define $\mathcal{GP}$ on joint space $\mathrm{P}\times \mathrm{X}$
    - Model $u_p(x) \sim \mathcal{GP}(m((p,x)),\; k((p,x),(p,x))$
    - GPJax implementation follows
    """)
    return


@app.cell
def _(Matern52, P_test, S_test, T_test, X_test, gpx, solution_test, zero_mean):
    # Training data is sparse subset of test data
    P_train = P_test[::2]
    T_train = T_test[::5]
    S_train = S_test[::5]
    solution_train = solution_test[::2, ::5, ::5]
    X_train = gpx.cartesian_concatenation(T_train, S_train)
    D_train = gpx.cartesian_concatenation(P_train, X_train)
    y_train = solution_train.ravel()[:,None]
    dataset = gpx.Dataset(D_train, y_train)

    D_test = gpx.cartesian_concatenation(P_test[0], X_test)


    # Model definition
    kernel = Matern52()
    meanf = zero_mean()
    prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

    likelihood = gpx.likelihoods.Gaussian(num_datapoints=dataset.n, obs_stddev=0.001)
    posterior = prior * likelihood

    def predict():
        latent_dist = posterior.predict(D_test, dataset, return_covariance_type="diagonal")

    dataset
    #predict()
    return (predict,)


@app.cell
def _(predict):
    predict()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Efficient implementation

    - Crucial assumption: Mean and kernel split into functions on $\mathrm{P}$ and $\mathrm{X}$

        $m((p,x)) = m_\mathrm{P}(p)\; m_\mathrm{X}(x)$<br>
        $k((p,x),(p',x')) = k_\mathrm{P}(p,p')\; k_\mathrm{X}(x,x')$

    - If training data lies on grid $\{u_p(x)\; |\; p \in P_\text{train},\; x \in X_\text{train}\}$:

        $m((P,X)) = m_\mathrm{P}(P) \otimes m_\mathrm{X}(X)$<br>
        $k((P,X),(P',X')) = k_\mathrm{P}(P,P') \otimes k_\mathrm{X}(X,X')$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
