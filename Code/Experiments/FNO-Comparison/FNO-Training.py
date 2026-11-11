import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    from utils.Training import load_dataset
    from functools import partial
    import math
    import norax as nrx
    import datasets
    import jax
    import jax.numpy as jnp
    import optax
    import equinox as eqx
    import wandb
    import matplotlib.pyplot as plt

    return (
        Path,
        datasets,
        eqx,
        jax,
        jnp,
        json,
        load_dataset,
        math,
        nrx,
        optax,
        partial,
        plt,
        wandb,
    )


@app.cell
def _():
    config = {
        "run_name": "FNO-Less-Data",
        "checkpoint_dir": "Checkpoints",
        # Model parameters
        "model_init_seed": 0,
        "channels_in": 3,
        "channels_out": 1,
        "n_modes": (16,),
        "width": 64,
        "depth": 8,
        # Training / LR parameters
        "learning_rate": 1e-3,
        "batch_size": 256,
        "transition_steps_per_epoch": 1,
        "decay_rate": 0.9,
        "staircase": False,
        "max_epochs": 20,
        "patience": 2,
    }
    return (config,)


@app.cell
def _(Path, jax, jnp, load_dataset):
    jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Burgers-Equation/Data"
    train_data_path = Path(f"{prefix}/Train-Data/5000-ic-values.npz")
    val_data_path = Path(f"{prefix}/Validation-Data/128-ic-values.npz")
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    P_train, _, u_train = load_dataset(train_data_path)
    P_val, _, u_val = load_dataset(val_data_path)
    P_test, _, u_test = load_dataset(test_data_path)

    T_train = jnp.linspace(0, 5, 14, endpoint=False)
    # S_train = jnp.linspace(0, 5, 20, endpoint=False)
    ic_train = P_train.reshape(5000, 80)[:512]
    u_train = u_train.reshape(5000, 14, 20)[:512]
    ic_val = P_val.reshape(128, 80)
    u_val = u_val.reshape(128, 14, 20)

    T_test = jnp.linspace(0, 5, 70, endpoint=False)
    S_test = jnp.linspace(0, 5, 80, endpoint=False)
    u_test = u_test.reshape(100, 70, 80)
    ic_test = P_test.reshape(100, 80)

    stride = int(80 / 20)
    # print(jnp.allclose(ic_test, u_test[:,0,:]))
    return (
        S_test,
        T_test,
        T_train,
        ic_test,
        ic_train,
        ic_val,
        stride,
        u_test,
        u_train,
        u_val,
    )


@app.cell
def _(datasets, jnp):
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

    def prepare_dataset(T, S, ics, us):
        """
        Prepare a dataset for training or validation.
        Args:
            T: Time grid, jax array of shape (n_T)
            S: Spatial grid, jax array of shape (n_S)
            ics: Initial conditions, jax array of shape (N, n_S)
            us: Solutions, jax array of shape (N, n_T, n_S')
        Returns:
            A datasets.Dataset with input columns from build_input and output columns with corresponding solutions on sparser spatial grid and trailing singleton channel dimension.
        """
        N, n_T, n_S_out = us.shape

        # Construct inputs for each trajectory
        inputs = build_input_batch(T, S, ics)

        outputs = us.transpose(1, 0, 2).reshape(N * n_T, n_S_out, 1)

        return datasets.Dataset.from_dict(
            {
                "input": inputs,
                "output": outputs,
            }
        ).with_format("jax")

    return build_input_batch, prepare_dataset


@app.cell
def _(S_test, T_train, ic_train, ic_val, prepare_dataset, u_train, u_val):
    ds_train = prepare_dataset(T_train, S_test, ic_train, u_train)
    # print(ds_train["input"][0].shape)
    # print(ds_train["output"][0].shape)

    ds_val = prepare_dataset(T_train, S_test, ic_val, u_val)
    # print(ds_val["input"][0].shape)
    # print(ds_val["output"][0].shape)
    return ds_train, ds_val


@app.cell
def _(config, wandb):
    run = wandb.init(project="PIGO", config=config)
    return (run,)


@app.cell
def _(config, eqx, jax, nrx):
    model = nrx.FNO(
        key=jax.random.key(config["model_init_seed"]),
        channels_in=config["channels_in"],
        channels_out=config["channels_out"],
        n_modes=config["n_modes"],
        width=config["width"],
        depth=config["depth"],
    )

    print(model)
    n_params = sum(
        x.size
        for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    )

    print(f"Trainable parameters: {n_params:,}")
    return (model,)


@app.cell
def _(datasets, jax, jnp, nrx, partial, stride):
    def relative_l2_masked(
        prediction: jax.Array,
        target: jax.Array,
    ) -> jax.Array:
        """Compute the relative L2 error on a spatially downsampled prediction.
        Args:
            prediction: Predicted solution, shape (n_S, 1).
            target: Ground truth solution, shape (n_S // stride, 1).
        """
        prediction = prediction[::stride]
        return jnp.linalg.norm(prediction - target) / jnp.linalg.norm(target)

    @partial(jax.vmap, in_axes=(None, 0, 0))
    def loss_fn(model: nrx.FNO, x: jax.Array, y: jax.Array) -> jax.Array:
        return relative_l2_masked(model(x), y)

    @jax.jit
    def eval_step(model: nrx.FNO, x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.sum(loss_fn(model, x, y))

    def evaluate(model: nrx.FNO, dataset: datasets.Dataset, batch_size: int) -> float:
        total_loss = jnp.zeros(())
        n_samples = 0
        for batch in dataset.iter(batch_size=batch_size):
            x, y = batch["input"], batch["output"]
            n_samples += x.shape[0]
            total_loss += eval_step(model, x, y)
        return float(total_loss / n_samples)

    return evaluate, loss_fn


@app.cell
def _(
    config,
    datasets,
    ds_train,
    ds_val,
    eqx,
    evaluate,
    jax,
    jnp,
    loss_fn,
    math,
    model,
    nrx,
    optax,
    run,
):
    batch_size = config["batch_size"]
    steps_per_epoch = math.ceil(len(ds_train) / batch_size)

    schedule = optax.schedules.exponential_decay(
        config["learning_rate"],
        transition_steps=int(steps_per_epoch / config["transition_steps_per_epoch"]),
        decay_rate=config["decay_rate"],
        staircase=config["staircase"],
    )

    optimiser = optax.adam(schedule)
    opt_state = optimiser.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def train_step(
        model: nrx.FNO,
        opt_state: optax.OptState,
        optimiser: optax.GradientTransformation,
        x: jax.Array,
        y: jax.Array,
    ):
        loss, grads = eqx.filter_value_and_grad(lambda m: jnp.mean(loss_fn(m, x, y)))(
            model
        )
        updates, opt_state = optimiser.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss * x.shape[0]

    def run_epoch(
        model: nrx.FNO,
        opt_state: optax.OptState,
        optimiser: optax.GradientTransformation,
        ds: datasets.Dataset,
        batch_size: int,
        start_step: int,
    ):
        total_loss = jnp.zeros(())
        n_samples = 0
        num_batches = 0
        for batch in ds.iter(batch_size=batch_size):
            x, y = batch["input"], batch["output"]
            n_samples += x.shape[0]
            model, opt_state, batch_loss = train_step(model, opt_state, optimiser, x, y)
            total_loss += batch_loss

            current_step = start_step + num_batches
            run.log(
                {
                    "train/loss": float(batch_loss / x.shape[0]),
                    "train/lr": float(schedule(current_step)),
                },
                step=current_step,
            )
            num_batches += 1
        return model, opt_state, float(total_loss / n_samples), start_step + num_batches

    best_val_loss = float("inf")
    patience_counter = 0
    trained_model = model
    global_step = 0

    for epoch in range(1, config["max_epochs"] + 1):
        shuffled = ds_train.shuffle(seed=epoch)
        trained_model, opt_state, train_loss, global_step = run_epoch(
            trained_model, opt_state, optimiser, shuffled, batch_size, global_step
        )

        if epoch % 1 == 0 or epoch == config["max_epochs"]:
            val_loss = evaluate(trained_model, ds_val, batch_size)
            current_lr = schedule(epoch * steps_per_epoch)
            print(f"Epoch {epoch:4d}  lr={current_lr:.4e}")
            print(f"train={train_loss:.4e}  val={val_loss:.4e}")
            run.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                },
                step=global_step,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= config["patience"]:
                print(f"Early stopping triggered at epoch {epoch}")
                break
    return (trained_model,)


@app.cell
def _(config, eqx, jax, json, nrx, trained_model, wandb):
    path = f"Experiments/FNO-Comparison/Data/Checkpoints/{config['run_name']}.eqx"

    def save_model(config: dict, model: nrx.FNO) -> None:
        """Save model weights and full config to a binary file.

        The file format follows the Equinox recommended pattern:
        a JSON-encoded config line followed by the serialised leaves.
        """
        with open(path, "wb") as f:
            f.write((json.dumps(config) + "\n").encode())
            eqx.tree_serialise_leaves(f, model)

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

    save_model(config, trained_model)
    wandb.save(path)

    model_loaded = load_model(config)
    return (model_loaded,)


@app.cell
def _(
    S_test,
    T_test,
    build_input_batch,
    ic_test,
    jax,
    model_loaded,
    plt,
    u_test,
):
    num_examples = 3

    test_input = build_input_batch(T_test, S_test, ic_test[:3])
    print(test_input.shape)

    # Predict on the original resolution
    predictions = jax.vmap(model_loaded)(test_input)
    # print(predictions.shape) # (210, 80, 1)

    predictions = predictions.reshape(3, 70, 80)
    """
    for i in range(num_examples):
        x_sparse = jnp.asarray(example_inputs[i, :, 0])
        u0_sparse = jnp.asarray(example_inputs[i, :, 1])

        # Interpolate initial condition onto dense grid
        u0_full = jnp.interp(x_full, x_sparse, u0_sparse)

        # Construct dense model input: (resolution, channels)
        input_full = jnp.stack([x_full, u0_full], axis=-1)

        # Model prediction
        prediction = model(input_full)

        predictions.append(prediction.squeeze(-1))

    predictions = jnp.stack(predictions)
    """

    fig, axes = plt.subplots(
        2, num_examples, figsize=(16, 9), layout="tight", sharex=True
    )
    t_index = 69

    for i in range(num_examples):
        axes[0, i].plot(S_test, ic_test[i])
        axes[0, i].set_ylabel("$u_0(x)$", fontsize=10)
        axes[0, i].set_title(f"Sample {i}", fontsize=11)

        axes[1, i].plot(S_test, predictions[i, t_index], "-", label="Prediction")
        axes[1, i].plot(S_test, u_test[i, t_index], "--", label="Ground truth")
        axes[1, i].set_xlabel("$x$", fontsize=10)
        axes[1, i].set_ylabel("$u(x, t=1)$", fontsize=10)
        axes[1, i].legend(fontsize=10)

    plt.show()
    return


if __name__ == "__main__":
    app.run()
