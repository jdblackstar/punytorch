# punytorch

punytorch is a simple and feature poor deep learning library implemented in Python. It is inspired by PyTorch, and is designed to be a simple and easy-to-understand implementation of a deep learning library (once it's working)

The goal is to have something very simple that will let me implement and experiment with new concepts quickly in my deep learning journey. I'm not trying to build a production-ready library, but rather a learning tool.

# Example usage

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run either example from the repo root.

## Learn to draw a circle

![A blurry patch sharpens into a white disc as training loss falls from 0.9997 to 0.0086](docs/circle.webp)

```bash
uv run --no-dev python examples/circle.py
```

The [circle example](examples/circle.py) gives a tiny network 3,000 random points labeled
inside or outside a circle. The network sees only the x and y coordinates. After 900 steps,
it gets 3,983 of 4,000 new points right (99.58%).

To make the animation, record the model's weights and loss in `circle.npz`, then
run the [visualization](visualizations/animate_circle.py) to create `circle.gif`:

```bash
uv run --no-dev python examples/circle.py --record
uv run --no-dev --with matplotlib python visualizations/animate_circle.py
```

You can rerun the visualization without retraining. At each checkpoint it asks the network
about each pixel. Brighter pixels mean it's more confident they're inside. You can also
[scrub through the same training run on blackstar.dev](https://blackstar.dev/projects#punytorch).

## Read handwritten digits

Run `uv run python examples/mnist.py` to train a simple model on the MNIST dataset.

# FAQs
> can it run an LLM?

nope

> can it do classification jobs?

yes! the circle example classifies points as inside or outside, and the MNIST example reaches about 97% test accuracy in 10 epochs, about a minute or two on a laptop CPU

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
