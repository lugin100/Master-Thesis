import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Try out functionals and the computation of LkL from them in a controlled environment
    """)
    return


@app.cell
def _():
    import marimo as mo
    import time
    import jax
    from jax import numpy as jnp

    import gpjax as gpx

    import linpde_gp as linpde

    jax.config.update("jax_enable_x64", True)  # Double precision
    return gpx, jax, jnp, linpde, mo, time


@app.cell
def _(gpx, jnp, linpde):
    # Kernel Choice

    k = gpx.kernels.Matern52(active_dims=[0, 1])

    k_linpde = linpde.randprocs.covfuncs.Matern(
        input_shape=(2,),
        nu=2.5,
        lengthscales=jnp.array([1.0, 1.0]),
    )
    return k, k_linpde


@app.cell
def _(jnp, k, make_laplacian, matrix_test):
    x = jnp.array([0.0, 1.0])
    y = jnp.array([0.5, 0.5])

    from jax.test_util import check_grads

    check_grads(k, (x, y), order=4)
    check_grads(k, (y, y), order=4)

    diffop, _ = make_laplacian(vec=True)

    def kL(x):
        return diffop(lambda y: k(x, y))

    mat = diffop(kL)
    matrix_test(mat, 400)
    return


@app.cell
def _(gpx, jax, jnp):
    # Functionals
    T_pde = jnp.linspace(0.1, 4.9, 20)
    S_pde = jnp.linspace(0.1, 4.9, 20) + 0.03
    X = gpx.cartesian_concatenation(T_pde, S_pde)
    print(X.shape)

    def make_integral(vec):
        n_T = 7
        n_S = 30
        T = jnp.linspace(0, 1, n_T)
        S = jnp.linspace(0, 1, n_S)
        eval_points = gpx.cartesian_concatenation(T, S)

        def space_integral(u):
            values = jax.vmap(u)(eval_points)
            values = values.reshape(n_T, n_S)
            return jax.scipy.integrate.trapezoid(values, S, axis=-1)

        def space_integral_vec(u):
            values = jax.vmap(u)(eval_points)
            values = values.reshape(n_T, n_S, -1)
            return jax.scipy.integrate.trapezoid(values, S, axis=1)

        L = space_integral_vec if vec else space_integral
        return L, n_T

    def make_first_derivative(vec):
        n_T = 10
        T_func = jnp.linspace(0.0, 1.0, n_T)
        X_left = gpx.cartesian_concatenation(T_func, jnp.atleast_2d(jnp.array((0.0))))
        X_right = gpx.cartesian_concatenation(T_func, jnp.atleast_2d(jnp.array((1.0))))

        def L_smooth(u):
            grad = jax.grad(u)

            def diff(x_left, x_right):
                return grad(x_left)[1] - grad(x_right)[1]

            res = jax.vmap(diff)(X_left, X_right)
            return res

        def L_smooth_vec(u):
            grad = jax.jacfwd(u)

            def diff(x_left, x_right):
                return grad(x_left)[..., 1] - grad(x_right)[..., 1]

            res = jax.vmap(diff)(X_left, X_right)
            return res

        L = L_smooth_vec if vec else L_smooth
        return L, n_T

    def make_laplacian(vec):
        def pde(u):
            jac = jax.jacfwd(u)

            def pde_at(x):
                # du_dt = jac(x)[..., 0]
                du_dss = jax.jacfwd(lambda x: jac(x)[..., 0])(x)[..., 0]
                return du_dss  # du_dt - v * du_dss

            return jax.vmap(pde_at)(X)

        return pde, len(X)

    def make_linearized_pde(vec):
        nu = 0.1

        def pde(u):
            grad = jax.grad(u)

            @jax.jit
            def pde_at(x):
                m_x = 0
                dm_ds = 0
                u_x = u(x)
                du_dt = grad(x)[0]
                du_ds = grad(x)[1]
                du_dss = jax.grad(lambda x: grad(x)[1])(x)[1]
                # result = du_dt(x) + u(x) * du_ds(x) - nu * du_dss(x) #nonlinear
                result = du_dt + m_x * du_ds + dm_ds * u_x - nu * du_dss
                return result

            return jax.vmap(pde_at)(X)

        def pde_vec(u):
            jac = jax.jacfwd(u)

            def pde_at(x):
                m_x = 0
                dm_ds = 0
                u_x = u(x)
                du_dt = jac(x)[..., 0]
                du_ds = jac(x)[..., 1]
                du_dss = jax.jacfwd(lambda x: jac(x)[..., 1])(x)[..., 1]
                # result = du_dt(x) + u(x) * du_ds(x) - nu * du_dss(x) #nonlinear
                result = du_dt + m_x * du_ds + dm_ds * u_x - nu * du_dss
                return result

            return jax.vmap(pde_at)(X)

        L = pde_vec if vec else pde
        return L, len(X)

    return X, make_laplacian


@app.cell
def _(linpde):
    # Linpde functionals
    laplacian = linpde.linfuncops.diffops.Laplacian((2,))
    return (laplacian,)


@app.cell
def _(jax, jnp):
    # Matrix computation

    def compute(L, k, ell, promise_vec=False):
        def kL(x):
            return L(lambda y: k(x, y))

        if promise_vec:
            LkL = L(kL)
        else:
            LkL = jax.vmap(lambda i: L(lambda x: kL(x)[i]))(jnp.arange(ell))
        return LkL

    def compute_linpde(L, k, X):
        Lk = L(k, argnum=0)
        LkL = L(Lk, argnum=1)
        return LkL.matrix(X)

    return compute, compute_linpde


@app.cell
def _(jnp):
    def matrix_test(LkL, ell):
        assert LkL.shape == (ell, ell), f"{LkL.shape}"
        assert not jnp.any(jnp.isnan(LkL))
        assert jnp.allclose(LkL, LkL.mT, atol=1e-12), f"{(LkL - LkL.mT).max()}"
        assert jnp.linalg.eigvalsh(LkL).min() > 0, f"{jnp.linalg.eigvalsh(LkL).min()}"
        assert not jnp.any(jnp.isnan(jnp.linalg.cholesky(LkL)))

    return (matrix_test,)


@app.cell
def _(X, compute_linpde, k_linpde, laplacian, matrix_test):
    LkL_linpde = compute_linpde(laplacian, k_linpde, X)
    print(LkL_linpde.shape)
    print(LkL_linpde)
    matrix_test(LkL_linpde, len(X))
    return (LkL_linpde,)


@app.cell
def _(compute, k, make_laplacian, matrix_test, time):
    L, ell = make_laplacian(vec=False)
    start = time.perf_counter()
    LkL = compute(L, k, ell, promise_vec=False).block_until_ready()
    print("Time: ", time.perf_counter() - start)
    print(LkL)
    matrix_test(LkL, ell)
    return (LkL,)


@app.cell
def _(LkL, LkL_linpde):
    LkL - LkL_linpde
    return


if __name__ == "__main__":
    app.run()
