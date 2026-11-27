Repository for my Master's thesis titled 

# Physics-informed Gaussian Operators


The full text can be found under `Writing/Thesis/thesis.pdf`


## Installation

Clone the repository, including submodules: \
`git clone --recurse-submodules git@github.com:lugin100/Master-Thesis.git`

Initialize uv: \
`cd Master-Thesis/Code` \
`uv sync --group=gw --group=fno` \
Optionally: `uv add jax[<your acceleration backend>]`

## Running code

Start marimo: \
`uv run marimo edit`

In marimo, you can start any notebook. \
All marimo notebooks are .py files, so they can alternatively be run as scripts: \
`uv run python <path>.py`

Datasets, model checkpoints and inference results are not checked into git, but available on request.



