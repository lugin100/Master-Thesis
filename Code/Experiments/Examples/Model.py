import jax
import json
import wandb
import equinox as eqx
import gpjax as gpx
from gpjax.mean_functions import Zero as zero_mean
from gpjax.kernels import Matern32, DeepKernelFunction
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
    kernel = DeepKernelFunction(base_kernel, mlp)
    meanf = zero_mean()
    configuration_prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

    # Spatiotemporal space
    kernel = Matern32(active_dims=list(range(config["spatial_dim"] + 1)))
    meanf = zero_mean()
    spatiotemporal_prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

    prior = separable_gps.SeparablePrior(configuration_prior, spatiotemporal_prior)
    return prior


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
        model = make_model(**config)
        return eqx.tree_deserialise_leaves(f, model)
