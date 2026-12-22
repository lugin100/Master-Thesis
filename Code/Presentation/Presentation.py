import marimo

__generated_with = "0.23.16"
app = marimo.App(
    width="medium",
    layout_file="layouts/Presentation.slides.json",
    css_file="colors.css",
)


@app.cell
def _():
    import marimo as mo
    import jax
    import numpy as np
    import jax.numpy as jnp
    import exponax as ex
    import gpjax as gpx
    from pathlib import Path
    from utils.Plotting import plot_trajectory_animation
    from gpjax.mean_functions import Zero as zero_mean
    from gpjax.kernels import Matern52
    from gpjax import separable_gps
    import equinox as eqx

    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Presentation/Files/"
    return (
        Matern52,
        Path,
        eqx,
        ex,
        gpx,
        jax,
        jnp,
        mo,
        np,
        plot_trajectory_animation,
        prefix,
        separable_gps,
        zero_mean,
    )


@app.cell
def _(Path, mo, prefix):
    mo.vstack(
        [
            mo.md("""##<br> <center><span style="color:rgb(165, 30, 55)">Physics-informed Gaussian Operators</span></center>

    <center>Master's Thesis Presentation by Luis Gindorf<br>

    Supervision by Tim Weiland</center>"""),
            mo.center(mo.image(Path(prefix + "QR.png"), width=200)),
            mo.md(
                """<center>https://github.com/lugin100/Master-Thesis/blob/main/Writing/Thesis/thesis.pdf"""
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    # Motivation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Simulation is important across science and engineering
    - Complex dynamical systems can rarely be solved analytically
    - Recently, ML methods need large simulated datasets
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Numerical methods and ML surrogate methods have different properties:

    <table style="border-collapse: collapse;">
      <thead>
        <tr style="border-bottom: 2px solid rgb(165, 30, 55);">
          <th>Numerical methods</th>
          <th>vs</th>
          <th>ML surrogate models</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Error bounds</td>
          <td></td>
          <td>No error quantification</td>
        </tr>
        <tr>
          <td>Physical grounding</td>
          <td></td>
          <td>Unphysical solutions</td>
        </tr>
        <tr>
          <td>Do not amortize → slow</td>
          <td></td>
          <td>Amortized → fast inference</td>
        </tr>
      </tbody>
    </table>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    #### The Physics-informed Gaussian Operator (PIGO):
    #####A model that combines the advantages of numerical and surrogate models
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
    <br>
    ## <center>Physics-informed Gaussian <span style="color:rgb(165, 30, 55)">Operator</span></center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    - Setup: Operator learning
    - An operator maps functions to functions
    - Here:
        - The input is a vector $p \in \mathbb{P}$ (that could encode a function)
        - The output is a function $u_p$ on domain $\mathbb{X}$
        - Learn mapping $p \mapsto u_p$
        - Amortize over $\mathbb{P}$ by learning from examples $(p, u_p(X))$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Example: The one-dimensional wave equation
    <br>
    - Very simple, introductory example
    - Goal: Learn trajectory from wave speed parameter, with fixed initial condition
    - Solution domain has one spatial + time dimension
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
    T_test, dT = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=True)

    X_test = gpx.cartesian_concatenation(T_test, S_test)

    # Configuration domain
    # (Here: 'speed_of_sound' parameter)
    n_P_test = 60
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
    return (
        P_test,
        S_test,
        T_test,
        X_test,
        n_P_test,
        n_S_test,
        n_T_test,
        slider,
        solution_test,
        values,
    )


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
    p_test_index = np.where(values == slider.value)[0][0]
    plot_trajectory_animation(T_test, S_test, solution_test[p_test_index])
    mo.vstack(
        [
            mo.md("<br><br>"),
            mo.hstack([slider, mo.md(f"p: {slider.value:.2f}")]),
            mo.video("Experiments/Animation-Buffer/animation.mp4"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ## <center>Physics-informed <span style="color:rgb(165, 30, 55)">Gaussian</span> Operator</center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    - Simple idea: Define $\mathrm{GP}$ on joint space $\mathbb{P}\times \mathbb{X}$
    - $\mathbb{X} = \mathbb{T}\times \mathbb{S}$
    - Model $u_p(x) \sim \mathrm{GP}(m((p,x)),\; k((p,x),(p,x))$
    - GPJax implementation follows
    """)
    return


@app.cell
def _(Matern52, P_test, S_test, T_test, gpx, mo, solution_test, zero_mean):
    # Training data is sparse subset of test data
    P_train = P_test[::3]
    T_train = T_test[::5]
    S_train = S_test[::10]
    solution_train = solution_test[::3, ::5, ::10]
    X_train = gpx.cartesian_concatenation(T_train, S_train)
    D_train = gpx.cartesian_concatenation(P_train, X_train)
    y_train = solution_train.ravel()[:, None]
    dataset = gpx.Dataset(D_train, y_train)
    # 4000 observations in total

    # Model definition
    kernel = Matern52()
    meanf = zero_mean()
    _prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)
    _likelihood = gpx.likelihoods.Gaussian(num_datapoints=dataset.n, obs_stddev=0.001)
    _posterior = _prior * _likelihood

    # D_test = gpx.cartesian_concatenation(P_test[0], X_test)
    # latent_dist = _posterior.predict(D_test, dataset, return_covariance_type="diagonal")

    mo.show_code()
    return P_train, S_train, X_train, solution_train, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    - This would produce a reasonable result
    - However: It scales badly
    - This simple example has $4000$ observations
    - $\mathrm{GP}$ inference scales cubically
    $\rightarrow$ Prohibitive for realistic settings where finer grids are needed
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Efficient implementation
    <br>
    - Crucial assumption: Mean and kernel split into functions on $\mathbb{P}$ and $\mathbb{X}$

        $m((p,x)) = m_\mathbb{P}(p)\; m_\mathbb{X}(x)$<br>
        $k((p,x),(p',x')) = k_\mathbb{P}(p,p')\; k_\mathbb{X}(x,x')$

    - If training data lies on grid $\{u_p(x)\; |\; p \in P_\text{train},\; x \in X_\text{train}\}$:

        $m((P,X)) = m_\mathbb{P}(P) \otimes m_\mathbb{X}(X)$<br>
        $k((P,X),(P',X')) = k_\mathbb{P}(P,P') \otimes k_\mathbb{X}(X,X')$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### The Kronecker linear operator

    Kronecker products speed up linear algebra with kernel matrices

    | Naive calculation | Equivalent formulation | Implementation |
    | ----------------- | ---------------------- | -------------- |
    | $(A \otimes B) (C \otimes D)$ | $(AC) \otimes (BD)$ | Multiple dispatch on KroneckerLinearOperator.\__matmul__ |
    | $(A \otimes B)^{-1} (C \otimes D)$ | $(A^{-1}C) \otimes (B^{-1}D)$ | LinearSolver dispatches to solvers for $A$ and $B$ |
    | $\text{diag}((A \otimes B)^T(A \otimes B))$ |$\left(\sum_i A_{ij}^2\right)_j \otimes \left(\sum_k B_{kl}^2\right)_l$| Squared sum on factors |
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    <br>
    - Conditioning computes Cholesky decompositions of $k_\mathbb{P}(P_\text{cond},P_\text{cond})$ and $k_\mathbb{X}(X_\text{cond},X_\text{cond})$)
    <br>$\rightarrow$ costs $\mathcal{O}\left(n_{P_\text{cond}}^3 + n_{X_\text{cond}}^3\right)$
    <br>
    <br>
    - Inference uses KroneckerLinerOperators of Cholesky factors
    <br>$\rightarrow$ $\mathcal{O}\left(n_{P_\text{cond}}^2 + n_{X_\text{cond}}^2\right)$

    <br>
    - Caveat: This assumes zero data uncertainty
    """)
    return


@app.cell
def _(Path, mo, prefix):
    mo.vstack([mo.md("<br>"), mo.image(Path(prefix + "Training.jpg"))])
    return


@app.cell
def _(Path, mo, prefix):
    mo.vstack([mo.md("<br>"), mo.image(Path(prefix + "Inference.jpg"))])
    return


@app.cell
def _(Matern52, P_train, X_train, gpx, mo, separable_gps, y_train, zero_mean):
    kernel_X = Matern52(active_dims=[0, 1])
    meanf_X = zero_mean()
    prior_X = gpx.gps.Prior(mean_function=meanf_X, kernel=kernel_X)
    kernel_P = Matern52(active_dims=[0])
    meanf_P = zero_mean()
    prior_P = gpx.gps.Prior(mean_function=meanf_P, kernel=kernel_P)

    prior = separable_gps.SeparablePrior(prior_P, prior_X)
    D = gpx.SeparableDataset(A=P_train, B=X_train, y=y_train)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)

    posterior = prior * likelihood

    mo.show_code()
    return D, posterior


@app.cell
def _(mo, values):
    slider2 = mo.ui.slider(steps=values, label="Wave speed p")
    return (slider2,)


@app.cell
def _(
    D,
    P_test,
    P_train,
    S_test,
    S_train,
    T_test,
    X_test,
    eqx,
    jnp,
    mo,
    n_P_test,
    n_S_test,
    n_T_test,
    np,
    plot_trajectory_animation,
    posterior,
    prefix,
    slider2,
    solution_test,
    solution_train,
    values,
):
    # nll = -gpx.objectives.separable_conjugate_mll(posterior, D)
    # print("Marginal NLL before optimization: ", nll)

    opt_posterior = eqx.tree_deserialise_leaves(prefix + "model.eqx", posterior)

    # nll = -gpx.objectives.separable_conjugate_mll(opt_posterior, D)
    # print("Marginal NLL after optimization: ", nll)
    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)

    _predictive_dist = cond_posterior.predict(
        P_test, X_test, return_covariance_type="diagonal", jitter=1e-9
    )

    _predictive_mean = _predictive_dist.mean.reshape((n_P_test, n_T_test, n_S_test))
    _predictive_std = jnp.sqrt(_predictive_dist.variance).reshape(
        (n_P_test, n_T_test, n_S_test)
    )

    _p_test_index = np.where(values == slider2.value)[0][0]

    _y_train = solution_train[P_train.squeeze() == P_test[_p_test_index]].ravel()
    if len(_y_train) == 0:
        _y_train = None

    plot_trajectory_animation(
        T_test,
        S_test,
        solution_test[_p_test_index],
        S_train,
        _y_train,
        _predictive_mean[_p_test_index],
        _predictive_std[_p_test_index],
    )
    mo.vstack(
        [
            mo.md("""####Result"""),
            mo.vstack(
                [
                    mo.hstack([slider2, mo.md(f"p: {slider2.value:.2f}")]),
                    mo.video("Experiments/Animation-Buffer/animation.mp4"),
                ]
            ),
        ]
    )
    return (cond_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Solution is accurate, but unphysical
    <br>
    - Does not obey boundary conditions
    - Does not know that the value at $s=0.5$ is always zero
    - Does not know about the PDE

    $\rightarrow$ Does not satisfactorily generalize over $t$ and $s$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ## <center> <span style="color:rgb(165, 30, 55)">Physics-informed</span> Gaussian Operator</center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### How to incorporate physical information?
    - Pförtner _et al._ have shown: Can condition $\mathrm{GP}$s exactly on any bounded & linear functional:
    $$y = u(X) + \epsilon \;\rightarrow\; y = \mathcal{L}[u] + \epsilon, \;\;\;\epsilon \sim \mathcal{N}(0,\Sigma)$$
    - In the standard Gaussian regression update, replace
    <br>$m(X) \rightarrow \mathcal{L}(m)$
    <br>$k(\circ,X) \rightarrow \mathcal{L}[y \mapsto k(\circ,y)]$
    <br>_etc._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Implementation
    <br>
    - Condition on functionals defined on function space $\mathbb{X} \rightarrow \mathbb{R}$
    - Functionals are enforced at test parameters:
    $$K(\mathcal{L},\mathcal{L}) = K_\mathbb{P} (P_\text{test},P_\text{test}) \otimes K_\mathbb{X} (\mathcal{L},\mathcal{L})$$
    - Condition after data conditioning via the Schur complement
    - Pitfall: Kernel must be sufficiently differentiable for functionals that entail differential operators
    """)
    return


@app.cell
def _(T_test, cond_posterior, gpx, jax, jnp, mo):
    # u(s=0.5) = 0
    S_middle = jnp.atleast_2d(jnp.array((0.5)))
    X_middle = gpx.cartesian_concatenation(T_test[::2], S_middle)
    y_middle = jnp.zeros((len(X_middle), 1))
    cond_posterior.condition_on_functional(lambda u: jax.vmap(u)(X_middle), y_middle)

    # u(s=0) = u(s=1)
    X_left = gpx.cartesian_concatenation(T_test[::2], jnp.atleast_2d(jnp.array((0.0))))
    X_right = gpx.cartesian_concatenation(T_test[::2], jnp.atleast_2d(jnp.array((1.0))))

    def L_boundary(u):
        def diff(x_left, x_right):
            return u(x_left) - u(x_right)

        return jax.vmap(diff)(X_left, X_right)

    y_BC = jnp.zeros((len(X_left), 1))
    cond_posterior.condition_on_functional(L_boundary, y_BC)

    # du/ds(s=0) = du/ds(s=1)
    def L_smooth(u):
        grad = jax.grad(u)

        def diff(x_left, x_right):
            return grad(x_left)[1] - grad(x_right)[1]

        return jax.vmap(diff)(X_left, X_right)

    cond_posterior.condition_on_functional(L_smooth, y_BC)
    mo.show_code()
    return


@app.cell
def _(mo, values):
    slider3 = mo.ui.slider(steps=values, label="Wave speed p")
    return (slider3,)


@app.cell
def _(
    P_test,
    P_train,
    S_test,
    S_train,
    T_test,
    X_test,
    cond_posterior,
    jnp,
    mo,
    n_S_test,
    n_T_test,
    np,
    plot_trajectory_animation,
    slider3,
    solution_test,
    solution_train,
    values,
):
    _p_test_index = np.where(values == slider3.value)[0][0]
    _pred_dist = cond_posterior.predict(
        P_test[_p_test_index, None],
        X_test,
        return_covariance_type="diagonal",
        jitter=1e-9,
    )

    _predictive_mean = _pred_dist.mean.reshape((1, n_T_test, n_S_test))
    _predictive_std = jnp.sqrt(_pred_dist.variance).reshape((1, n_T_test, n_S_test))

    _y_train = solution_train[P_train.squeeze() == P_test[_p_test_index]].ravel()
    if len(_y_train) == 0:
        _y_train = None
    plot_trajectory_animation(
        T_test,
        S_test,
        solution_test[_p_test_index],
        S_train,
        _y_train,
        _predictive_mean[0],
        _predictive_std[0],
    )
    mo.vstack(
        [
            mo.md("<br><br>"),
            mo.vstack(
                [
                    mo.hstack([slider3, mo.md(f"p: {slider3.value:.2f}")]),
                    mo.video("Experiments/Animation-Buffer/animation.mp4"),
                ]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### <span style="color:rgb(165, 30, 55)">Experiments</span>

    #### Burger's Equation

    - Goal: Learn mapping from sampled IC to full trajectory
    """)
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br>"), mo.image(prefix + "IC-Samples.jpg", width=700)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### The model

    - Uses Matérn-$5/2$ kernel on $\mathbb{X}$ for correct differentiability
    - Uses deep kernel learning for the kernel on $\mathbb{P}$
        - Initial condition is discretized at $80$ points
        - Mapped through MLP to $8$ dimensions
        - Features input into Matérn-$3/2$ base kernel
        - Weights and kernel parameters trained jointly with NLL
        - Learning rate schedule, early stopping on validation set
    """)
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br><br>"), mo.video(prefix + "Burgers-Animation.mp4")])
    return


@app.cell
def _(mo, prefix):
    mo.vstack(
        [mo.md("<br>"), mo.image(prefix + "Burgers_Functionals_RMSE.jpg", width=800)]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Improved physical grounding
    <br>
    <table style="border-collapse: collapse; text-align: center; width: 100%;">
      <thead>
        <tr>
          <th>Model</th>
          <th>Total RMSE</th>
          <th>CRPS</th>
          <th>Spatial integral<br> RMSE</th>
          <th>BC discontinuity<br> RMSE</th>
          <th>BC indifferentiability<br> RMSE</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td style="color: rgb(50, 65, 75);">u|D</td>
          <td>0.046</td>
          <td>0.025</td>
          <td>0.162</td>
          <td>0.034</td>
          <td>0.010</td>
        </tr>
        <tr>
          <td style="color: rgb(165, 30, 55);">u|D,BC</td>
          <td>0.042</td>
          <td>0.024</td>
          <td>0.135</td>
          <td>0.034</td>
          <td>0.011</td>
        </tr>
        <tr>
          <td style="color: rgb(180, 160, 105);">u|D,INT</td>
          <td>0.029</td>
          <td>0.017</td>
          <td>0.020</td>
          <td>0.068</td>
          <td>0.032</td>
        </tr>
        <tr>
          <td style="color: rgb(0, 105, 170);">u|D,BC,INT</td>
          <td>0.030</td>
          <td>0.015</td>
          <td>0.018</td>
          <td>0.034</td>
          <td>0.011</td>
        </tr>
      </tbody>
    </table>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ## Comparison against the FNO
    <br>
    - FNO trained on the PIGO conditioning data for comparison
    - 8 layers, 64 hidden channels, 16 Fourier modes<br>
    $\rightarrow$ 1.1 million real trainable weights
    """)
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br><br>"), mo.image(prefix + "FNO-Comparison.jpg", width=900)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ## Wave equation
    <br>
    - 1-dimensional wave equation, just like in the introductory example
    - But: Amortize over initial condition & initial velocity, with fixed wave speed
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Model trained similarly like for Burgers equation
    - Initial value & velocity are concatenated and input into deep kernel
    - Also uses Matérn-$5/2$ kernel on $\mathbb{X}\;\;$ (probably suboptimal!)
    """)
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br><br>"), mo.video(prefix + "Wave-Animation-raw.mp4")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ## Wave Equation
    <br>
    <br>
    - PDE is linear $\rightarrow$ Can encode it as a linear functional
    - Enforce it at $100$ points in $\mathbb{T}$ and $200$ points in $\mathbb{S}$
    """)
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br><br>"), mo.video(prefix + "Wave-Animation-PDE.mp4")])
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br><br>"), mo.image(prefix + "Wave-Calibration.jpg", width=900)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Navier Stokes
    <br>
    - Predict trajectories following Navier-Stokes equation
    - Fixed initial condition, varying diffusivity and drag
    - In 2-dimensional space <br>
      $\rightarrow$ Still tractable
    - Conditioning on PDE by linearization around GO prediction <br>
      $\rightarrow$ Improves accuracy
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ## Gravitational Wave Surrogate
    <br>
    - Black holes emit gravitational waves when merging
    - Scientific interest: Infer masses, spins, sky position, distance etc. from received signal
    - Methods like DINGO do this well, but require large-scale training data
    - Need to compute simulated signal from parameters
    - Numerical relativity simulations are accurate but expensive: <br>$\mathcal{O}(10^6)$ CPU hours per sample
    - Solution: Gravitational wave surrogate models
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br><br>
    - Gravitational wave signal is modelled as complex time series $h_S(t,\theta,\varphi,p)$
    - Split into measurable polarizations $h_S = h_+ - ih_\times$
    - Can be decomposed into spherical harmonic modes:
      \[h_S(t,\theta,\varphi,p) = \sum_{l=2}^\infty \sum_{m=-l}^l {h}_S^{lm}(t,p)\; \phantom{}^{-2}Y_{lm}(\theta,\varphi)\]
    - This splits parameterization into intrinsic parameters ($p$) and extrinsic parameters ($\theta,\varphi$)
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    <br><br>
    - Individual modes are split into amplitude and phase
    - Each amplitude & phase is modelled using reduced order modelling
    - Construct each amplitude/phase from linear combination of fixed basis and value predicted at fixed times <br>
    $\rightarrow$ $\mathcal{O}(10^3$) individual models (interpolation/regression/GP) constitute one surrogate model
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Novel modelling approach
    <br>
    - Idea: Use the Gaussian operator to learn amplitudes/phases directly
    - Define the GP on $\mathbb{P} \times \mathbb{T}$
    - Potential advantages: Requires fewer models, does not introduce error from finite basis
    """)
    return


@app.cell
def _(mo, prefix):
    mo.vstack(
        [
            mo.md("<br>"),
            mo.image(prefix + "GW-Amplitude.jpg", width=500),
            mo.image(prefix + "GW-Phase.jpg", width=500),
        ]
    )
    return


@app.cell
def _(mo, prefix):
    mo.vstack([mo.md("<br>"), mo.image(prefix + "GW-Waveform.jpg", width=900)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    ### Evaluation
    - Mismatch metric measures deviation from perfect overlap between two polarizations
    - $0$ is best, $1$ is worst, competitive models reach $10^{-5}$
    - The Gaussian Operator achieves:

    Mismatch | $h_+$ | $h_{\times}$
    ---------|-----|-----------
    Mean | 0.059 | 0.084
    Median | 0.027 | 0.050
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Summary
    The PIGO model:
    - Scales like standard GP regression in $\mathbb{P}$ and $\mathbb{X}$ *individually*
    - Amortizes over the parameter space
    - Can incorporate physical information
        - Improves accuracy
        - Improves calibration
        - Improves physical grounding
        - Improves OOD predictions
        - Conditioning on linearized PDEs also yields improvements
    - Outputs a structured uncertainty estimate
    - Is differentiable
    """)
    return


if __name__ == "__main__":
    app.run()
