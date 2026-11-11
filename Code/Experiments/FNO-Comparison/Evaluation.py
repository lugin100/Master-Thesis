import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    from utils.Training import load_dataset
    import norax as nrx
    import jax
    import jax.numpy as jnp
    import equinox as eqx
    from utils.Plotting import plot_RMSEs, save
    from utils.Evaluation import RMSE

    return Path, RMSE, eqx, jax, jnp, json, load_dataset, nrx, plot_RMSEs, save


@app.cell
def _():
    config = {
        "run_name": "FNO-Fixed-LR-Schdule_n-modes-16",
        "checkpoint_dir": "Checkpoints",
        # Model parameters
        "model_init_seed": 0,
        "channels_in": 3,
        "channels_out": 1,
        "n_modes": (8,),
        "width": 64,
        "depth": 8,
        # Training / LR parameters
        "learning_rate": 1e-3,
        "batch_size": 256,
        "transition_steps_per_epoch": 2,
        "decay_rate": 0.5,
        "staircase": False,
        "max_epochs": 20,
        "patience": 1,
    }
    return (config,)


@app.cell
def _(Path, jnp, load_dataset):
    prefix = "Experiments/Burgers-Equation/Data"
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    P_test, _, u_test = load_dataset(test_data_path)

    T_test = jnp.linspace(0, 5, 70, endpoint=False)
    S_test = jnp.linspace(0, 5, 80, endpoint=False)
    u_test = u_test.reshape(100, 70, 80)
    ic_test = P_test.reshape(100, 80)
    return S_test, T_test, ic_test, prefix, u_test


@app.cell
def _(jnp):
    def build_input_batch(T, S, ic):
        """
        Build FNO input batches including the spatial grid, time and ic.
        Args:
            T: Time grid, jax array of shape (n_T)
            S: Spatial grid, jax array of shape (n_S)
            ic: Initial conditions discretized on S, jax array of shape (batch, n_S)
        Returns:
            Batch of FNO inputs, jax array of shape (n_T*batch, n_S, 3),
            where the last dimension stacks (time, space, ic)
        """
        n_T = len(T)
        n_S = len(S)
        batch = ic.shape[0]

        # Broadcast time, space and initial conditions
        t_channel = jnp.broadcast_to(T[:, None, None], (n_T, batch, n_S))
        s_channel = jnp.broadcast_to(S[None, None, :], (n_T, batch, n_S))
        ic_channel = jnp.broadcast_to(ic[None, :, :], (n_T, batch, n_S))

        # Stack channels
        inputs = jnp.stack([t_channel, s_channel, ic_channel], axis=-1)

        return inputs.reshape(n_T * batch, n_S, 3)

    return (build_input_batch,)


@app.cell
def _(config, eqx, jax, json, nrx):
    path = f"Experiments/FNO-Comparison/Data/Checkpoints/{config['run_name']}.eqx"

    def load_model(config: dict):
        """Load a model previously saved with `save_model`.

        Only `config["run_name"]` is used to locate the file; the returned
        config is the full config stored alongside the weights.
        """
        with open(path, "rb") as f:
            config = json.loads(f.readline().decode())
            config["n_modes"] = tuple(config["n_modes"])  # JSON turns tuples into lists
            model_kwargs = {
                k: config[k]
                for k in ("channels_in", "channels_out", "n_modes", "width", "depth")
            }
            skeleton = nrx.FNO(
                key=jax.random.key(config["model_init_seed"]),
                **model_kwargs,
            )
            model = eqx.tree_deserialise_leaves(f, skeleton)
        return model

    model = load_model(config)
    return (model,)


@app.cell
def _(
    Path,
    S_test,
    T_test,
    build_input_batch,
    ic_test,
    jax,
    jnp,
    model,
    prefix,
):
    test_input = build_input_batch(T_test, S_test, ic_test)

    # Predict on the original resolution
    u_fno = jax.vmap(model)(test_input)
    u_fno = u_fno.reshape(70, 100, 80).transpose(1, 0, 2)

    predictions = [u_fno]
    labels = ["FNO"]

    # Load own model inference
    _path = Path(
        f"{prefix}/Inference-Results/Best-Model_Conditioning-On-Train-Data_No-functionals.npz"
    )
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])
    predictions.append(_mean)
    labels.append("GO")

    _path = Path(
        f"{prefix}/Inference-Results/Best-Model_Conditioning-On-Train-Data_With-BC-and-Integral-Large.npz"
    )
    _results = jnp.load(_path)
    _mean, _std = (_results["mean"], _results["std"])
    predictions.append(_mean)
    labels.append("PIGO")
    return labels, predictions


@app.cell
def _(RMSE, S_test, T_test, labels, plot_RMSEs, predictions, save, u_test):
    plot = plot_RMSEs(u_test, predictions, RMSE, T_test, S_test, labels)
    save(plot, "Experiments/FNO-Comparison/Plots/Dense")
    return


if __name__ == "__main__":
    app.run()
