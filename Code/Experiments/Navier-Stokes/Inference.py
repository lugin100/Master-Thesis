import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import copy
    import jax
    from tqdm import tqdm
    import numpy as np
    import jax.numpy as jnp
    from pathlib import Path
    import gpjax as gpx
    from utils.Model import load_model

    from utils.Training import load_dataset
    from utils.Evaluation import inference

    jax.config.update("jax_enable_x64", True)  # Double precision
    os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"  # Reduce VRAM fragmentation

    prefix = "Experiments/Navier-Stokes/Data"
    return (
        Path,
        copy,
        gpx,
        inference,
        jax,
        jnp,
        load_dataset,
        load_model,
        mo,
        np,
        prefix,
        tqdm,
    )


@app.cell
def _(jnp):
    # Space domain
    n_S_test = 50

    # Time domain
    T_max = 2.0
    n_T_test = 40
    n_T_train = 20
    T_test, dT_test = jnp.linspace(0, T_max, n_T_test, retstep=True, endpoint=False)
    T_train, dT_train = jnp.linspace(0, T_max, n_T_train, retstep=True, endpoint=False)
    return n_S_test, n_T_test


@app.cell
def _(Path, gpx, load_dataset, prefix):
    n_P_cond = 512
    cond_data_path = Path(f"{prefix}/Conditioning-Data/{n_P_cond}.npz")

    P_cond, X_cond, y_cond = load_dataset(cond_data_path)
    D = gpx.SeparableDataset(P_cond, X_cond, y_cond)
    return (D,)


@app.cell
def _(Path, load_dataset, n_S_test, n_T_test, prefix):
    n_P_test = 100
    test_data_path = Path(f"{prefix}/Test-Data/{n_P_test}.npz")

    P_test, X_test, y_test = load_dataset(test_data_path)
    y_test = y_test.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
    P_test = P_test[75:]
    y_test = y_test[75:]
    return P_test, X_test, n_P_test, y_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checkpoint loading
    """)
    return


@app.cell
def _(D, Path, gpx, load_model, prefix):
    run_name = "Matern-52_First-Run"
    checkpoint_path = Path(f"{prefix}/Checkpoints/{run_name}.eqx")

    opt_prior = load_model(checkpoint_path)
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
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
    cond_posterior = opt_posterior.condition_on_data(D, jitter=1e-9)
    return (cond_posterior,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inference without functionals
    """)
    return


@app.cell
def _(
    P_test,
    Path,
    X_test,
    cond_posterior,
    inference,
    jnp,
    n_P_test,
    n_S_test,
    n_T_test,
    prefix,
):
    def infer(name):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        if path.exists():
            print(f"Skipping inference because result {name} already exists.")
            return
        print(f"Running inference for model {name}")
        mean, std = inference(
            cond_posterior, P_test, X_test, batch_size_P=1, batch_size_X=10000
        )
        mean = mean.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        std = std.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        jnp.savez(path, mean=mean, std=std)

    infer("baseline-Matern")
    return


@app.cell
def _(copy, gpx, jax, jnp):
    def parametrized_linearized_pde(nu, lam, m):
        """
        Args:
            nu, lam: Diffusion and drag coefficients, floats.
            m: Discretized background solution, shape (n_T_pde, n_S_pde, n_S_pde)
        Returns:
            linearized_pde: Affine linearized PDE operator acting on
                            the solution u.
            y_pde: Residual such that linearized_pde(u) = y_pde.
        """
        n_T_pde = 20
        n_S_pde = 25

        X_pde = gpx.cartesian_concatenation(
            jnp.linspace(0, 2, n_T_pde, endpoint=False),
            gpx.cartesian_concatenation(
                jnp.linspace(0, 1, n_S_pde, endpoint=False),
                jnp.linspace(0, 1, n_S_pde, endpoint=False),
            ),
        )

        e_t = jnp.array([1.0, 0.0, 0.0])
        e_1 = jnp.array([0.0, 1.0, 0.0])
        e_2 = jnp.array([0.0, 0.0, 1.0])

        # ---------------------------------------------------------
        # Precompute all quantities depending only on m
        # ---------------------------------------------------------

        k = 2.0 * jnp.pi * jnp.fft.fftfreq(n_S_pde, d=1.0 / n_S_pde)

        k1, k2 = jnp.meshgrid(k, k, indexing="ij")
        k_squared = k1**2 + k2**2

        inv_k_squared = jnp.where(
            k_squared > 0, -1.0 / jnp.where(k_squared > 0, k_squared, 1.0), 0.0
        )

        m_hat = jnp.fft.fft2(m, axes=(-2, -1))

        # First derivatives of m
        dm_ds1 = jnp.fft.ifft2(1j * k1 * m_hat, axes=(-2, -1)).real

        dm_ds2 = jnp.fft.ifft2(1j * k2 * m_hat, axes=(-2, -1)).real

        # Velocity induced by m:
        # v(m) = [d_s1 Delta^-1 m, -d_s2 Delta^-1 m]
        inv_m_hat = inv_k_squared * m_hat

        velocity_m1 = jnp.fft.ifft2(1j * k1 * inv_m_hat, axes=(-2, -1)).real

        velocity_m2 = jnp.fft.ifft2(-1j * k2 * inv_m_hat, axes=(-2, -1)).real

        # right-hand side
        y = velocity_m1 * dm_ds1 + velocity_m2 * dm_ds2
        y_pde = y.reshape(-1, 1)

        # ---------------------------------------------------------
        # Operator evaluation: u-dependent quantities in batches
        # ---------------------------------------------------------

        def linearized_pde(u):
            def pde_at(x):
                # Evaluate u and its derivatives at one point
                u_x = u(x)

                du_dt = jax.jvp(u, (x,), (e_t,))[1]
                du_ds1 = jax.jvp(u, (x,), (e_1,))[1]
                du_ds2 = jax.jvp(u, (x,), (e_2,))[1]

                # Second spatial derivatives
                ddu_ds1s1 = jax.jvp(
                    lambda x: jax.jvp(u, (x,), (e_1,))[1], (x,), (e_1,)
                )[1]

                ddu_ds2s2 = jax.jvp(
                    lambda x: jax.jvp(u, (x,), (e_2,))[1], (x,), (e_2,)
                )[1]

                laplace_u = ddu_ds1s1 + ddu_ds2s2

                return (u_x, du_dt, du_ds1, du_ds2, laplace_u)

            # Compute quantities of u in batches
            u_values, du_dt, du_ds1, du_ds2, laplace_u = jax.lax.map(
                pde_at, X_pde, batch_size=500
            )

            # Reshape for FFT-based computation of velocity(u)
            u_grid = u_values.reshape(n_T_pde, n_S_pde, n_S_pde)

            # Compute velocity induced by u
            u_hat = jnp.fft.fft2(u_grid, axes=(-2, -1))

            inv_u_hat = inv_k_squared * u_hat

            velocity_u1 = jnp.fft.ifft2(1j * k1 * inv_u_hat, axes=(-2, -1)).real

            velocity_u2 = jnp.fft.ifft2(-1j * k2 * inv_u_hat, axes=(-2, -1)).real

            velocity_u1 = velocity_u1.reshape(-1)
            velocity_u2 = velocity_u2.reshape(-1)

            # Linearized convection:
            # velocity(m) * grad(u) + velocity(u) * grad(m)
            convection = (
                velocity_m1.reshape(-1) * du_ds1
                + velocity_m2.reshape(-1) * du_ds2
                + velocity_u1 * dm_ds1.reshape(-1)
                + velocity_u2 * dm_ds2.reshape(-1)
            )

            result = du_dt + convection - lam * u_values - nu * laplace_u

            return result.reshape(-1)

        return linearized_pde, y_pde

    def condition_on_pde(model, p, m):
        _model = copy.deepcopy(model)
        nu, lam = p
        L, y = parametrized_linearized_pde(nu, lam, m)
        _model.condition_on_functional(L, y, vectorize=False, uncertainty=0.1)
        return _model

    return (condition_on_pde,)


@app.cell
def _(Path, jnp, prefix, y_test):
    # Load baseline to linearize around

    def load_GO_prediction():
        path = Path(f"{prefix}/Inference-Results/baseline-Matern.npz")
        pred = jnp.load(path)["mean"]
        m = pred[:, ::2, ::2, ::2]
        return m

    def load_ground_truth():
        m = y_test[:, ::2, ::2, ::2]
        return m

    def load_zeros():
        m = load_ground_truth()
        return jnp.zeros_like(m)

    ms = load_GO_prediction()
    return (ms,)


@app.cell()
def _(
    P_test,
    Path,
    X_test,
    cond_posterior,
    condition_on_pde,
    jnp,
    ms,
    n_P_test,
    n_S_test,
    n_T_test,
    np,
    prefix,
    tqdm,
):
    def infer_with_functional(model, name, batch_size_X=None):
        path = Path(f"{prefix}/Inference-Results/{name}.npz")
        if path.exists():
            print(f"Skipping inference because result {name} already exists.")
            return
        print(f"Running inference for model {name}")
        n_X_test = len(X_test)
        b_X = batch_size_X if batch_size_X is not None else n_X_test
        range_X = range(0, n_X_test, b_X)

        means = np.empty((n_P_test, n_X_test), dtype=np.float64)
        stds = np.empty((n_P_test, n_X_test), dtype=np.float64)

        with tqdm(total=len(P_test) * len(range_X)) as pbar:
            for i, p in enumerate(P_test):
                linearization = ms[i]
                conditioned_model = condition_on_pde(model, p, linearization)
                for x_start in range_X:
                    x_end = min(x_start + b_X, n_X_test)
                    X_batch = X_test[x_start:x_end]

                    pred_dist = conditioned_model(
                        p,
                        return_covariance_type="diagonal",
                        use_cached_functionals=True,
                    )(X_batch)
                    mean_batch = np.array(pred_dist.mean).reshape((-1, len(X_batch)))
                    var_batch = np.array(pred_dist.variance).reshape((-1, len(X_batch)))

                    means[i, x_start:x_end] = mean_batch
                    stds[i, x_start:x_end] = np.sqrt(var_batch)
                    pbar.update(1)

        means = means.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        stds = stds.reshape(n_P_test, n_T_test, n_S_test, n_S_test)
        jnp.savez(path, mean=means, std=stds)

    infer_with_functional(
        cond_posterior, "PDE_around-previous-prediction_20x25x25_4", batch_size_X=10000
    )
    return


if __name__ == "__main__":
    app.run()
