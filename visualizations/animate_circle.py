"""Replay the checkpoints from examples/circle.py --record without retraining."""

from pathlib import Path

import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from examples.circle import Network
from punytorch.tensor import Tensor


@Tensor.no_grad()
def save_animation():
    if not Path("circle.npz").is_file():
        raise SystemExit("Missing circle.npz. Run `uv run python examples/circle.py --record` first.")

    model = Network().eval()
    with np.load("circle.npz") as run:
        steps, losses = run["steps"], run["losses"]
        checkpoints = {name: run[name] for name in model.state_dict()}

    # Draw by asking the model about each pixel. The grid has no labels.
    y, x = np.mgrid[-1:1:120j, -2:2:240j]
    grid = Tensor(np.column_stack((x.ravel(), y.ravel())))
    fig = Figure(figsize=(6, 4), facecolor="#121415")
    field = fig.add_axes((0, 0.25, 1, 0.75))
    field.set_axis_off()
    colors = LinearSegmentedColormap.from_list("ink", ["#1d2021", "#7cc0c2", "#e3e5e1"])
    image = field.imshow(np.zeros_like(x), origin="lower", vmin=0, vmax=1, cmap=colors, interpolation="bilinear")

    chart = fig.add_axes((0.04, 0.13, 0.92, 0.10))
    chart.set_axis_off()
    chart.margins(x=0, y=0.1)
    chart.semilogy(losses, color="#414849")
    (curve,) = chart.plot([], [], color="#7cc0c2")
    label = fig.text(0.04, 0.05, "", color="#e3e5e1", family="monospace", size=12)
    writer = PillowWriter(fps=10)
    with writer.saving(fig, "circle.gif", dpi=100):
        for i, (step, loss) in enumerate(zip(steps, losses)):
            model.load_state_dict({name: values[i] for name, values in checkpoints.items()})
            inside = model(grid).softmax().data[:, 1]
            image.set_data(inside.reshape(x.shape))
            curve.set_data(range(i + 1), losses[: i + 1])
            label.set_text(f"step {step:3d}    loss {loss:.4f}")
            writer.grab_frame()
    print("Saved circle.gif")


if __name__ == "__main__":
    save_animation()
