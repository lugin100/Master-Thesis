import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    from functools import partial

    import norax as nrx
    import datasets
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import equinox as eqx

    import matplotlib.pyplot as plt

    return datasets, eqx, jax, jnp, math, np, nrx, optax, partial, plt


@app.cell
def _(datasets):
    ds = datasets.load_dataset("TortillaChip/burgers1d-periodic", split="train")

    return (ds,)


@app.cell
def _(ds, jnp, plt):
    print(ds)
    print("x.shape: ", jnp.array(ds["x"]).shape)
    print("x[i] = linspace(0,1, 8192) for all i")

    print("u0.shape: ", jnp.array(ds["u0"]).shape)
    plt.plot(jnp.array(ds["u0"])[0])

    print("u_end.shape: ", jnp.array(ds["u_end"]).shape)
    plt.plot(jnp.array(ds["u_end"])[0])
    return


@app.cell
def _(datasets, ds, np):
    orig_res = 8192  # original resolution
    target_res = 256  # target resolution
    stride = orig_res // target_res

    def preprocess(ds: datasets.Dataset, stride: int = 1):
        """Build ``input`` and ``output`` columns.

        The resulting input column stacks the
        spatial grid and initial condition
        along the last axis. The resulting output column
        is reshaped to have a
        size-1 dimension as its last axis.

        Optionally downsample the spatial
        grid with stride.
        """

        out_features = datasets.Features(
            {
                "input": datasets.Array2D(shape=(target_res, 2), dtype="float32"),
                "output": datasets.Array2D(shape=(target_res, 1), dtype="float32"),
            }
        )

        def _build(batch):
            x = np.array(batch["x"])[:, ::stride]
            u0 = np.array(batch["u0"])[:, ::stride]
            u_T = np.array(batch["u_end"])[:, ::stride]
            return {"input": np.stack([x, u0], axis=-1), "output": u_T[:, :, None]}

        return ds.map(
            _build,
            batched=True,
            remove_columns=ds.column_names,
            features=out_features,
        ).with_format("jax")

    preprocessed_ds = preprocess(ds, stride)
    return orig_res, preprocessed_ds


@app.cell
def _(preprocessed_ds):
    splits = preprocessed_ds.train_test_split(test_size=0.2, shuffle=False)

    train_ds = splits["train"]
    test_ds = splits["test"]
    return test_ds, train_ds


@app.cell
def _(train_ds):
    print(train_ds["output"][0].shape)
    return


@app.cell
def _(jax, nrx):
    key = jax.random.key(0)
    key, model_key = jax.random.split(key)

    model = nrx.FNO(
        key=model_key,
        channels_in=2,
        channels_out=1,
        n_modes=(16,),
        width=64,
        depth=4,
    )

    print(model)
    return key, model


@app.cell
def _(jax, model, train_ds):
    batch = next(iter(train_ds.iter(batch_size=2)))
    jax.vmap(model)(batch["input"]).shape
    return


@app.cell
def _(datasets, jax, jnp, nrx, partial):
    def relative_l2(prediction: jax.Array, target: jax.Array) -> jax.Array:
        return jnp.linalg.norm(prediction - target) / jnp.linalg.norm(target)

    @partial(jax.vmap, in_axes=(None, 0, 0))
    def loss_fn(model: nrx.FNO, x: jax.Array, y: jax.Array) -> jax.Array:
        return relative_l2(model(x), y)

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
def _(eqx, math, model, optax, train_ds):
    learning_rate = 1e-3
    batch_size = 32
    steps_per_epoch = math.ceil(len(train_ds) / batch_size)

    schedule = optax.schedules.exponential_decay(
        learning_rate,
        transition_steps=steps_per_epoch * 100,
        decay_rate=0.5,
        staircase=True,
    )

    optimiser = optax.adam(schedule)
    opt_state = optimiser.init(eqx.filter(model, eqx.is_array))
    return batch_size, opt_state, optimiser


@app.cell
def _(eqx, jax, jnp, loss_fn, nrx, optax):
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

    return (train_step,)


@app.cell
def _(datasets, jnp, nrx, optax, train_step):
    def run_epoch(
        model: nrx.FNO,
        opt_state: optax.OptState,
        optimiser: optax.GradientTransformation,
        ds: datasets.Dataset,
        batch_size: int,
    ):
        total_loss = jnp.zeros(())
        n_samples = 0
        for batch in ds.iter(batch_size=batch_size):
            x, y = batch["input"], batch["output"]
            n_samples += x.shape[0]
            model, opt_state, batch_loss = train_step(model, opt_state, optimiser, x, y)
            total_loss += batch_loss
        return model, opt_state, float(total_loss / n_samples)

    return (run_epoch,)


@app.cell(disabled=True)
def _(
    batch_size,
    evaluate,
    model,
    opt_state,
    optimiser,
    run_epoch,
    test_ds,
    train_ds,
):
    n_epochs = 20

    for epoch in range(1, n_epochs + 1):
        shuffled = train_ds.shuffle(seed=epoch)
        _model, _opt_state, train_loss = run_epoch(
            model, opt_state, optimiser, shuffled, batch_size
        )

        if epoch % 10 == 0 or epoch == n_epochs:
            test_loss = evaluate(_model, test_ds, batch_size)
            print(
                f"Epoch {epoch:4d}/{n_epochs}  "
                f"train={train_loss:.4e}  test={test_loss:.4e}"
            )
    return


@app.cell
def _(jax, jnp, key, model, orig_res, plt, test_ds):
    num_examples = 3

    new_key, sample_key = jax.random.split(key)
    random_inds = jax.random.choice(
        sample_key, len(test_ds), (num_examples,), replace=False
    ).tolist()

    examples = test_ds.select(random_inds)[:]
    example_inputs = examples["input"]
    example_outputs = examples["output"]

    # Original-resolution spatial grid
    x_full = jnp.linspace(0, 1, orig_res, endpoint=False)

    # Predict on the original resolution
    predictions = []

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

    fig, axes = plt.subplots(
        2, num_examples, figsize=(16, 9), layout="tight", sharex=True
    )

    for i in range(num_examples):
        x = example_inputs[i, :, 0]
        u0 = example_inputs[i, :, 1]
        v_true = example_outputs[i, ...]
        v_pred = predictions[i, ...]

        axes[0, i].plot(x, u0)
        axes[0, i].set_ylabel("$u_0(x)$", fontsize=10)
        axes[0, i].set_title(f"Sample {random_inds[i]}", fontsize=11)

        axes[1, i].plot(x_full, v_pred, "-", label="Prediction")
        axes[1, i].plot(x, v_true, "--", label="Ground truth")
        axes[1, i].set_xlabel("$x$", fontsize=10)
        axes[1, i].set_ylabel("$u(x, t=1)$", fontsize=10)
        axes[1, i].legend(fontsize=10)

    plt.show()
    return


if __name__ == "__main__":
    app.run()
