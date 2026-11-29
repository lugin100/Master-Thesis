import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    from tqdm import tqdm
    from matplotlib import pyplot as plt
    from utils.Plotting import plot_from_file, write_to_file, save_metadata, save
    import time
    from contextlib import redirect_stdout
    import io
    import jax
    import jax.numpy as jnp
    import gpjax as gpx
    from gpjax.mean_functions import Zero as zero_mean
    from gpjax.kernels import Matern32
    from gpjax import separable_gps

    jax.config.update("jax_enable_x64", True)
    return (
        Matern32,
        gpx,
        io,
        jax,
        jnp,
        np,
        plot_from_file,
        plt,
        redirect_stdout,
        save,
        save_metadata,
        separable_gps,
        time,
        tqdm,
        write_to_file,
        zero_mean,
    )


@app.cell
def _(io, jax, np, redirect_stdout, time, tqdm):
    reps = 30
    compute_device = "2080Ti"

    def measure_runtime(variables, data_gen, code, asserts, seed, num_runs=2):
        key = jax.random.key(seed)
        with redirect_stdout(io.StringIO()):
            means = []  # disable print() logging
            stds = []
            keys = jax.random.split(key, len(variables))
            for n, key in tqdm(zip(variables, keys)):
                input = data_gen(n, key)
                _ = code(input)
                runtimes = []  # Compute once for jit
                for _ in range(num_runs):
                    try:
                        start = time.perf_counter()  # Average over num_runs
                        output = code(input)
                        if hasattr(output, "block_until_ready"):
                            output.block_until_ready()
                        end = time.perf_counter()
                        runtimes.append(end - start)
                        asserts(output)
                    except Exception as e:
                        if "RESOURCE_EXHAUSTED" in str(e):
                            print("OOM Error on n=", n)
                            break
                        else:
                            raise
                runtimes = np.array(runtimes)
                means.append(np.mean(runtimes).item())
                stds.append(np.std(runtimes).item())
        return (means, stds)

    return compute_device, measure_runtime, reps


@app.cell
def _(Matern32, gpx, separable_gps, zero_mean):
    # Model setup
    spatiotemporal_kernel = Matern32(active_dims=[0, 1])
    spatiotemporal_meanf = zero_mean()
    spatiotemporal_prior = gpx.gps.Prior(
        mean_function=spatiotemporal_meanf, kernel=spatiotemporal_kernel
    )
    configuration_kernel = Matern32(active_dims=[0, 1])
    configuration_meanf = zero_mean()
    configuration_prior = gpx.gps.Prior(
        mean_function=configuration_meanf, kernel=configuration_kernel
    )
    prior = separable_gps.SeparablePrior(configuration_prior, spatiotemporal_prior)
    return configuration_kernel, prior, spatiotemporal_kernel


@app.cell
def _(gpx, jax):
    # Helper functions

    def generate_train_dataset(n_A, n_B, d, key):
        key_A, key_B, key_y = jax.random.split(key, 3)
        A_train = jax.random.normal(key_A, shape=(n_A, d))
        B_train = jax.random.normal(key_B, shape=(n_B, d))
        y = jax.random.normal(key_y, shape=(n_A * n_B, 1))
        return gpx.SeparableDataset(A=A_train, B=B_train, y=y)

    def generate_test_dataset(n_A, n_B, d, key):
        A_test_key, B_test_key = jax.random.split(key, 2)
        A_test = jax.random.normal(A_test_key, shape=(n_A, d))
        B_test = jax.random.normal(B_test_key, shape=(n_B, d))
        return A_test, B_test

    return generate_test_dataset, generate_train_dataset


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data conditioning
    """)
    return


@app.cell
def _(
    compute_device,
    generate_train_dataset,
    gpx,
    jnp,
    measure_runtime,
    prior,
    reps,
    save_metadata,
    write_to_file,
):
    def train(D):
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
        posterior = prior * likelihood
        posterior = posterior.condition_on_data(D)

    def asserts(output):
        return
        # assert not jnp.any(jnp.isnan(output.operator1.as_matrix()))
        # assert not jnp.any(jnp.isnan(output.operator2.as_matrix()))

    _n_A_s = jnp.logspace(0.0, 3.5, 10, dtype=int)
    _n_B = 1000
    _run = "Condition_on_data---A_train---13"
    _seed = 12376867
    _Ts, _Vs = measure_runtime(
        _n_A_s,
        lambda n, key: generate_train_dataset(n, _n_B, 2, key),
        train,
        asserts,
        _seed,
        reps,
    )
    save_metadata(
        _run,
        "Dependence of Condition_on_data runtime on A_train with B_train=1000. Final implementation",
        _seed,
        reps,
        compute_device,
    )
    _n_Totals = _n_A_s * _n_B
    write_to_file(_run, _n_Totals, _Ts, _Vs)

    _run = "Condition_on_data---B_train---13"
    _n_A = _n_B
    _n_B_s = _n_A_s
    _seed = 81390224
    _Ts, _Vs = measure_runtime(
        _n_B_s,
        lambda n, key: generate_train_dataset(_n_A, n, 2, key),
        train,
        asserts,
        _seed,
    )
    save_metadata(
        _run,
        "Dependence of Condition_on_data runtime on B_train with A_train=1000. Final implementation",
        _seed,
        reps,
        compute_device,
    )
    _n_Totals = _n_A_s * _n_B
    write_to_file(_run, _n_Totals, _Ts, _Vs)
    return (asserts,)


@app.cell(disabled=True)
def _(
    asserts,
    compute_device,
    configuration_kernel,
    generate_train_dataset,
    jnp,
    measure_runtime,
    reps,
    save_metadata,
    spatiotemporal_kernel,
    write_to_file,
):
    # Dense Cholesky runtime for comparison
    def dense_cholesky(dataset):
        A = dataset.A
        B = dataset.B
        G = jnp.kron(
            spatiotemporal_kernel.gram(A).as_matrix(),
            configuration_kernel.gram(B).as_matrix(),
        )
        return jnp.linalg.cholesky(G)

    _n_A_s = jnp.logspace(0.0, 3.0, 10, dtype=int)
    _n_B = 1000
    _run = "Dense-Cholesky"
    _seed = 9573947
    _Ts, _Vs = measure_runtime(
        _n_A_s,
        lambda n, key: generate_train_dataset(n, _n_B, 2, key),
        dense_cholesky,
        asserts,
        _seed,
    )
    save_metadata(
        _run,
        "Dependence of dense Cholesky runtime on B_train with A_train=1000.",
        _seed,
        reps,
        compute_device,
    )
    _n_Totals = _n_A_s * _n_B
    write_to_file(_run, _n_Totals, _Ts, _Vs)
    return


@app.cell
def _(plot_from_file, save):
    _plot = plot_from_file("Dense-Cholesky", label="Dense Cholesky")
    _plot = plot_from_file(
        "Condition_on_data---A_train---13", label="Varying $n_{P_{train}}$"
    )
    _plot = plot_from_file(
        "Condition_on_data---A_train---13",
        label="Varying $n_{X_{train}}$",
        title="Conditioning runtime dependence on data size",
        ax=_plot,
    )
    _plot.set_xlabel("Total conditioning set size")
    save(_plot, "Experiments/Performance-Analysis/Plots/Training")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Optimization
    """)
    return


@app.cell(disabled=True)
def _(
    compute_device,
    generate_train_dataset,
    gpx,
    jnp,
    measure_runtime,
    prior,
    save_metadata,
    write_to_file,
):
    def optimize(D):
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
        opt_prior, history = gpx.fit_scipy(
            model=prior,
            objective=lambda p, d: -gpx.objectives.separable_conjugate_mll(
                p, likelihood, d
            ),
            train_data=D,
        )
        nll = -gpx.objectives.separable_conjugate_mll(opt_prior, likelihood, D)
        return nll

    def asserts_1(output):
        assert not jnp.isnan(output)

    _Ns = jnp.logspace(0, 1.8, 10, dtype=int)
    reps_1 = 10
    _run = "Optimization---A_train---01"
    _seed = 8917423
    _Ts, _Vs = measure_runtime(
        _Ns,
        lambda n, key: generate_train_dataset(n, 10, 2, key),
        optimize,
        asserts_1,
        _seed,
        reps_1,
        compute_device,
    )
    save_metadata(
        _run,
        "Dependence of optimization runtime on A_train with B_train=10.",
        _seed,
        reps_1,
        compute_device,
    )
    write_to_file(_run, _Ns, _Ts, _Vs)
    _run = "Optimization---B_train---01"
    _seed = 78329173
    _Ts, _Vs = measure_runtime(
        _Ns,
        lambda n, key: generate_train_dataset(10, n, 2, key),
        optimize,
        asserts_1,
        _seed,
        reps_1,
        compute_device,
    )
    save_metadata(
        _run,
        "Dependence of optimization runtime on B_train with A_train=10.",
        _seed,
        reps_1,
        compute_device,
    )
    write_to_file(_run, _Ns, _Ts, _Vs)
    return


@app.cell(disabled=True)
def _(plot_from_file, plt):
    plt.title("Optimization")
    plot_from_file("Optimization---A_train---01", label="A_train")
    plot_from_file("Optimization---B_train---01", label="B_train")
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inference train size dependence
    """)
    return


@app.cell
def _(
    compute_device,
    generate_test_dataset,
    generate_train_dataset,
    gpx,
    jax,
    jnp,
    measure_runtime,
    prior,
    reps,
    save_metadata,
    write_to_file,
):
    def infer(input):
        conditioned_posterior, A_test, B_test = input
        latent_dist = conditioned_posterior.predict(
            A_test, B_test, return_covariance_type="diagonal"
        )
        return latent_dist

    def inference_asserts(output):
        mean = output.mean
        std = jnp.sqrt(output.variance)
        assert not jnp.any(jnp.isnan(mean))
        assert not jnp.any(jnp.isnan(std))

    def generate_inference_input(n_A_train, n_B_train, n_A_test, n_B_test, key):
        train_key, test_key = jax.random.split(key)
        D = generate_train_dataset(n_A_train, n_B_train, 2, train_key)
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.001)
        posterior = prior * likelihood
        posterior = posterior.condition_on_data(D)
        A_test, B_test = generate_test_dataset(n_A_test, n_B_test, 2, test_key)
        return (posterior, A_test, B_test)

    _run = "Inference---A_train---13"
    _n_A_s = jnp.logspace(0, 3.5, 10, dtype=int)
    _n_B = 1000
    _seed = 71328122
    n_A_test = 1
    n_B_test = 1000

    def generate_for_n_A_train(n, key):
        return generate_inference_input(n, _n_B, n_A_test, n_B_test, key)

    _Ts, _Vs = measure_runtime(
        _n_A_s, generate_for_n_A_train, infer, inference_asserts, _seed, reps
    )
    save_metadata(
        _run,
        "Dependence of inference runtime on A_train with B_train=1000, A_test=1, B_test=1000. Final implementation.",
        _seed,
        reps,
        compute_device,
    )
    _n_Totals = _n_A_s * _n_B
    write_to_file(_run, _n_Totals, _Ts, _Vs)

    _run = "Inference---B_train---13"
    _seed = 81390227
    _n_A = 1000
    _n_B_s = jnp.logspace(0, 3.5, 10, dtype=int)

    def generate_for_n_B_train(n, key):
        return generate_inference_input(_n_A, n, n_A_test, n_B_test, key)

    _Ts, _Vs = measure_runtime(
        _n_B_s, generate_for_n_B_train, infer, inference_asserts, _seed, reps
    )
    save_metadata(
        _run,
        "Dependence of inference runtime on B_train with A_train=1000, A_test=1, B_test=1000. Final implementation.",
        _seed,
        reps,
        compute_device,
    )
    _n_Totals = _n_A * _n_B_s
    write_to_file(_run, _n_Totals, _Ts, _Vs)
    return generate_inference_input, infer


@app.cell
def _(plot_from_file, save):
    _plot = plot_from_file("Inference---A_train---13", label=r"Varying $P_{cond}$")
    plot_from_file(
        "Inference---B_train---13",
        label=r"Varying $X_{cond}$",
        title="Inference runtime dependence on conditioning data size",
        ax=_plot,
    )
    _plot.set_xlabel("Total conditioning set size")
    save(
        _plot,
        "Experiments/Performance-Analysis/Plots/Inference-runtime-dependence-on-conditioning-data-size",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Inference test size dependence
    """)
    return


@app.cell(disabled=True)
def _(
    asserts_2,
    compute_device,
    generate_inference_input,
    infer,
    jnp,
    measure_runtime,
    reps_2,
    save_metadata,
    write_to_file,
):
    _Ns = jnp.logspace(0, 3.8, 8, dtype=int)
    _run = "Inference---A_test---06"
    _seed = 81237937

    def generate_for_n_A_test(n, key):
        return generate_inference_input(5, 10, n, 5, key)

    _Ts, _Vs = measure_runtime(
        _Ns, generate_for_n_A_test, infer, asserts_2, _seed, reps_2
    )
    save_metadata(
        _run,
        "Dependence of inference runtime on A_test with A_train=5, B_train=10, B_test=5. Optimization: No materialization of K_train_test.",
        _seed,
        reps_2,
        compute_device,
    )
    write_to_file(_run, _Ns, _Ts, _Vs)
    _run = "Inference---B_test---06"
    _seed = 81390227

    def generate_for_n_B_test(n, key):
        return generate_inference_input(5, 10, 5, n, key)

    _Ts, _Vs = measure_runtime(
        _Ns, generate_for_n_B_test, infer, asserts_2, _seed, reps_2
    )
    save_metadata(
        _run,
        "Dependence of inference runtime on B_test with A_train=5, B_train=10, A_test=5. Optimization: No materialization of K_train_test.",
        _seed,
        reps_2,
        compute_device,
    )
    write_to_file(_run, _Ns, _Ts, _Vs)
    return


@app.cell(disabled=True)
def _(plot_from_file, plt):
    plt.title("Inference B_test size dependence")
    plot_from_file("Inference---B_test---01", label="Baseline")
    # plot_from_file("Inference---B_test---02", label="Iterative scipy.solve_triangular")
    # plot_from_file(
    #    "Inference---B_test---03", label="Custom solve_triangular without materialization"
    # )
    plot_from_file(
        "Inference---B_test---04",
        label="Lineax solver with Kronecker structure exploitation",
    )
    plot_from_file(
        "Inference---B_test---05",
        label="Return covariance_type == diagonal",
    )
    plot_from_file(
        "Inference---B_test---06",
        label="No materialization of K_train_test",
    )
    plt.show()
    return


if __name__ == "__main__":
    app.run()
