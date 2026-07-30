import equinox as eqx
import jax
import jax.nn
from typing import List

jax.config.update("jax_enable_x64", True)


class Network(eqx.Module):
    def __init__(
        self, key: jax.Array, layer_widths: List[int], activation_function: str
    ):
        # Parse activation function
        try:
            self.activation = getattr(jax.nn, activation_function)
        except AttributeError:
            raise ValueError(
                f"Activation function '{activation_function}' not found in jax.nn. "
                f"Try 'relu', 'sigmoid', 'tanh', 'gelu', 'leaky_relu', etc."
            )

        # Initialize layers
        self.layers = []
        for i in range(len(layer_widths) - 1):
            key, layer_key = jax.random.split(key)
            self.layers.append(
                eqx.nn.Linear(layer_widths[i], layer_widths[i + 1], key=key)
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x
