import jax
import json
import wandb
import equinox as eqx
import gpjax as gpx
from gpjax.mean_functions import Zero as zero_mean
from gpjax.kernels import Matern32, DeepKernelFunction, Matern12, RBF, Linear
from gpjax import separable_gps

jax.config.update("jax_enable_x64", True)  # Double precision


class Network(eqx.Module):
    layer1: eqx.nn.Linear
    output_layer: eqx.nn.Linear

    def __init__(
        self, key: jax.Array, *, input_dim: int, inner_dim: int, feature_space_dim: int
    ) -> None:
        key1, key2 = jax.random.split(key)
        self.layer1 = eqx.nn.Linear(input_dim, inner_dim, key=key1)
        self.output_layer = eqx.nn.Linear(inner_dim, feature_space_dim, key=key2)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.layer1(x)
        x = jax.nn.relu(x)
        x = self.output_layer(x)
        return x


def make_model(config):
    # Configuration Space
    mlp = Network(
        jax.random.key(config["model_init_seed"]),
        input_dim=config["configuration_dim"],
        feature_space_dim=config["base_kernel_dim"],
        inner_dim=config["hidden_dim"],
    )
    base_kernel = Matern32(active_dims=list(range(config["base_kernel_dim"])))
    kernel_P = DeepKernelFunction(base_kernel, mlp)
    meanf_P = zero_mean()
    prior_P = gpx.gps.Prior(mean_function=meanf_P, kernel=kernel_P)

    # Spatiotemporal space
    kernel_X = get_spatiotemporal_kernel(config["example"])
    meanf_X = zero_mean()
    prior_X = gpx.gps.Prior(mean_function=meanf_X, kernel=kernel_X)

    prior = separable_gps.SeparablePrior(prior_P, prior_X)
    return prior


def get_spatiotemporal_kernel(example):
    if example == "Burgers-Equation":
        return Matern32(active_dims=[0, 1])
    if example == "Navier-Stokes":
        return RBF(active_dims=[0, 1, 2]) * Linear(active_dims=[0, 1, 2]) + Matern12(
            active_dims=[1, 2]
        )
    else:
        raise ValueError(f"Example {example} unknown")


def save_model(path, hyperparams, model, run_name):
    """Save model checkpoint locally and to WandB"""
    with open(path, "wb") as f:
        hyperparam_str = json.dumps(hyperparams)
        f.write((hyperparam_str + "\n").encode())
        eqx.tree_serialise_leaves(f, model)
        artifact = wandb.Artifact(name=run_name, type="model")
        artifact.add_file(local_path=path)
        artifact.save()


def load_model(path):
    with open(path, "rb") as f:
        config = json.loads(f.readline().decode())
        model = make_model(config)
        return eqx.tree_deserialise_leaves(f, model)
