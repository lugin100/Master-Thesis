import jax.numpy as jnp
import gpjax as gpx
from Code.GP import solve_Kronecker_Gram_system


def test_solve_Kronecker_Gram_system():
    X = jnp.linspace(6, 20, 100).reshape(-1, 1)
    A = jnp.linspace(0, 1, 30).reshape(-1, 1)

    k_XX = gpx.kernels.Matern12().gram(X).to_dense()
    k_AA = gpx.kernels.RBF().gram(A).to_dense()
    sigma = 2.1
    K_tilde = jnp.kron(k_XX, k_AA) + sigma * jnp.eye(3000)
    b_true = jnp.linspace(0, 100, 3000)
    y = K_tilde @ b_true
    b_test = solve_Kronecker_Gram_system(k_XX, k_AA, sigma, y)
    diff = jnp.abs(b_true - b_test)
    print(diff.max())
    assert jnp.allclose(diff, 0, atol=0.01)
