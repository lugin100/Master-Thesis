import marimo

__generated_with = "0.23.16"
app = marimo.App(
    width="medium",
    layout_file="layouts/Presentation.slides.json",
)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <style>
      body { font-size: 18px; }
    </style>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # <center><span style="color:rgb(165, 30, 55)">Physics-informed Gaussian Operators</span></center>
    <br>
    <center>Master's Thesis Presentation by Luis Gindorf<br>

    Supervision by Tim Weiland</center>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Motivation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Simulation is important across science and engineering

    - Complex dynamical systems can rarely be solved analytically

    - Recently, ML methods need large simulated datasets
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Simulation is important across science and engineering

    - Complex dynamical systems can rarely be solved analytically

    - Recently, ML methods need large simulated datasets

    - Numerical methods and ML surrogate methods have different properties:

    | Numerical methods | vs | ML surrogate models |
    | ----------------- | ---|------------- |
    | Error bounds || No error quantification |
    | Physical grounding || Unphysical solutions |
    | Do not amortize $\rightarrow$ slow || Amortized $\rightarrow$ fast inference |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PIGO: Model that combines the advantages of numerical and surrogate models

    - Amortizes over training set of trajectories
    - Provides structured uncertainty estimate
    - Can incorporate physical information $\rightarrow$ physical grounding
    - Is differentiable
    """)
    return


if __name__ == "__main__":
    app.run()
