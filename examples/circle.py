"""Learn the circle from https://blackstar.dev/projects#punytorch."""

import argparse
from collections import defaultdict

import numpy as np

from punytorch.nn.modules import Linear, Module
from punytorch.nn.optimizers import Adam
from punytorch.tensor import Tensor

SEED = 3
STEPS = 900
RADIUS = 0.62


class Network(Module):
    def __init__(self):
        self.l1 = Linear(2, 8)
        self.l2 = Linear(8, 8)
        self.l3 = Linear(8, 2)

    def forward(self, points: Tensor) -> Tensor:
        x = self.l1(points).tanh()
        x = self.l2(x).tanh()
        return self.l3(x)  # Two logits per point: outside, inside.


def sample(rng, count):
    points = rng.uniform([-2, -1], [2, 1], size=(count, 2))
    inside = np.hypot(points[:, 0], points[:, 1]) < RADIUS
    return Tensor(points), Tensor(np.eye(2)[inside.astype(int)])


def train(record=False):
    np.random.seed(SEED)  # Linear uses NumPy's global RNG for its initial weights.
    rng = np.random.default_rng(SEED)
    model = Network()
    optimizer = Adam(model.parameters(), lr=0.01)
    points, labels = sample(rng, 3000)

    steps = [0, STEPS]
    if record:
        # Match the portfolio replay: sample more often while the shape changes fastest.
        steps = np.unique(np.round(np.linspace(0, 1, 96) ** 2.2 * STEPS).astype(int)).tolist()
    losses = []
    checkpoints = defaultdict(list)
    for step in range(STEPS + 1):
        optimizer.zero_grad()
        loss = model(points).cross_entropy(labels)
        if step in steps:
            losses.append(loss.item())
            if record:
                for name, parameter in model.state_dict().items():
                    checkpoints[name].append(parameter.data)
        if step == STEPS:
            break
        loss.backward()
        optimizer.step()

    test_points, test_labels = sample(rng, 4000)
    with Tensor.no_grad():
        predictions = model(test_points).data.argmax(axis=1)
    correct = (predictions == test_labels.data.argmax(axis=1)).sum()
    print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Test accuracy: {correct}/{len(test_points)} ({correct / len(test_points):.2%})")
    if record:
        np.savez("circle.npz", steps=steps, losses=losses, **checkpoints)
        print(f"Saved {len(steps)} checkpoints to circle.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Save checkpoints to circle.npz for animation.")
    train(record=parser.parse_args().record)
