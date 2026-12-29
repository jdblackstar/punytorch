# punytorch

punytorch is a simple and feature poor deep learning library implemented in Python. It is inspired by PyTorch, and is designed to be a simple and easy-to-understand implementation of a deep learning library (once it's working)

The goal is to have something very simple that will let me implement and experiment with new concepts quickly in my deep learning journey. I'm not trying to build a production-ready library, but rather a learning tool.

# Example usage

1. Install uv if you do not already have it: `curl -LsSf https://astral.sh/uv/install.sh | sh`

2. Run `uv sync` to install the dependencies

3. Run `uv run python examples/mnist.py` to train a simple model on the MNIST dataset

# FAQs
> can it run an LLM?

nope

> can it do classification jobs?

only 1, but it's no longer barely: the MNIST example reaches about 97% test accuracy in 10 epochs, about a minute or two on a laptop CPU

> what about computer vision?

it can read handwritten digits through a plain MLP, but there are no convolutions yet, so it's still mostly blind

# Development

PunyTorch uses [uv](https://docs.astral.sh/uv/), [ruff](https://docs.astral.sh/ruff/), and
[ty](https://docs.astral.sh/ty/):

```bash
uv run ruff check --fix .   # lint
uv run ruff format .        # format
uv run ty check             # type check
uv run pytest               # test
```

Run `uvx pre-commit install` once to run ruff and ty on every commit.

# Development verification

PunyTorch includes a deterministic NumPy differential verifier for small
public-API computation graphs:

```bash
UV_CACHE_DIR=/private/tmp/uv-cache-punytorch \
  uv run python -m devtools.differential_verifier run \
  --profile smoke --seed 0 --cases 12
```

See [the differential verifier guide](docs/differential-verifier.md) for exact
failure replay, supported operations, tolerance policy, and extension steps.
