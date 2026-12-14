import numpy as np
import pytest

from punytorch.ops import Function, Operation
from punytorch.tensor import Tensor


@pytest.mark.gpt
@pytest.mark.mnist
def test_Tensor():
    x = Tensor([1, 2, 3])
    assert isinstance(x.data, np.ndarray)
    assert x.data.tolist() == [1, 2, 3]


@pytest.mark.gpt
@pytest.mark.mnist
def test_backpropagation():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = Tensor([4.0, 5.0, 6.0], requires_grad=True)
    z = x * y + y
    assert np.allclose(z.data, [8.0, 15.0, 24.0])

    z.backward()  # Start the backward pass with an initial gradient of 1 for z
    """
    The gradient of z with respect to y is 1 (from the + y part of the operation),
    plus the value of x (from the x * y part of the operation),
    so y.grad = [2.0, 3.0, 4.0]
    
    The gradient of z with respect to x is the value of y (from the x * y part of the operation),
    so x.grad = [4.0, 5.0, 6.0]
    """
    assert np.allclose(y.grad, [2.0, 3.0, 4.0])
    assert np.allclose(x.grad, [4.0, 5.0, 6.0])


def test_backward_stores_gradients_only_on_leaf_tensors():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    h = x * 2.0
    assert h.grad is None

    (h * h).sum().backward()

    assert h.grad is None
    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [8.0, 16.0, 24.0])


def test_second_backward_through_a_freed_graph_raises():
    x = Tensor([1.0, 2.0], requires_grad=True)
    h = x * 3.0
    y = h.sum()
    y.backward()

    with pytest.raises(RuntimeError, match="second time"):
        y.backward()
    # A new loss that reuses part of the freed graph also raises.
    with pytest.raises(RuntimeError, match="second time"):
        (h * 2.0).sum().backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [3.0, 3.0])

    # Rebuilding the graph from the leaf works and accumulates as usual.
    (x * 3.0).sum().backward()
    np.testing.assert_allclose(x.grad, [6.0, 6.0])


@pytest.mark.parametrize("data", [[1, 2, 3], np.array([1, 2], dtype=np.int64), [True, False]])
def test_non_float_tensors_cannot_require_grad(data):
    with pytest.raises(TypeError, match="floating point"):
        Tensor(data, requires_grad=True)

    # Without requires_grad they are still allowed, such as index tensors.
    assert not Tensor(data).requires_grad


def test_backward_raises_when_an_input_changed_after_forward():
    x = Tensor([2.0], requires_grad=True)
    w = Tensor([5.0], requires_grad=True)
    y = x * w
    # d(x * w)/dx is w as it was in the forward pass, 5. Backward must not silently use 4.
    w.data -= 1.0
    with pytest.raises(RuntimeError, match="modified"):
        y.backward()

    y = x * w
    w.data = np.array([7.0])
    with pytest.raises(RuntimeError, match="modified"):
        y.backward()

    # Changing data after backward, as an optimizer step does, is fine.
    y = x * w
    y.backward()
    w.data -= 1.0
    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [7.0])


def test_backward_runs_each_operation_once_when_outputs_are_reused():
    calls = []

    class CountedIdentity(Operation):
        @staticmethod
        def forward(x):
            return x

        @staticmethod
        def backward(context, grad):
            calls.append(context)
            return (grad,)

    # Each layer reuses its output twice, like a residual connection, so the
    # graph has 2**depth paths from y back to x.
    depth = 12
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(depth):
        h = Tensor(CountedIdentity.forward(y.data), requires_grad=True)
        h.context = Function(CountedIdentity, y)
        y = h + h
    y.backward()

    assert len(calls) == depth
    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [2.0**depth])


def test_getitem_slice_backward_scatter():
    x = Tensor(np.arange(6.0), requires_grad=True)

    y = (x[2:5] * Tensor([1.0, 2.0, 3.0])).sum()
    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [0.0, 0.0, 1.0, 2.0, 3.0, 0.0])


def test_getitem_repeated_index_backward_accumulates():
    x = Tensor(np.arange(4.0), requires_grad=True)

    y = x[[1, 1, 3]].sum()
    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [0.0, 2.0, 0.0, 1.0])


def test_gather_matches_indexing_and_backpropagates():
    weights = Tensor(
        np.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ]
        ),
        requires_grad=True,
    )
    indices = Tensor(np.array([[0, 2], [1, 0]], dtype=np.int64))

    gathered = weights.gather(indices)

    np.testing.assert_allclose(
        gathered.data,
        [
            [[1.0, 2.0], [5.0, 6.0]],
            [[3.0, 4.0], [1.0, 2.0]],
        ],
    )

    gathered.sum().backward()

    assert weights.grad is not None
    np.testing.assert_allclose(
        weights.grad,
        [
            [2.0, 2.0],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
    )


def test_abs_backward_uses_sign_subgradient():
    x = Tensor(np.array([-2.0, 0.0, 3.0]), requires_grad=True)

    y = abs(x).sum()
    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [-1.0, 0.0, 1.0])


def test_stack_backward_propagates_to_sources():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Tensor([3.0, 4.0], requires_grad=True)

    z = Tensor.stack([x, y]).sum()
    z.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [1.0, 1.0])
    assert y.grad is not None
    np.testing.assert_allclose(y.grad, [1.0, 1.0])


def test_stack_backward_respects_axis():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Tensor([3.0, 4.0], requires_grad=True)

    z = (Tensor.stack([x, y], axis=-1) * Tensor([[1.0, 3.0], [2.0, 4.0]])).sum()
    z.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [1.0, 2.0])
    assert y.grad is not None
    np.testing.assert_allclose(y.grad, [3.0, 4.0])


def test_cat_backward_propagates_to_sources():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Tensor([3.0, 4.0], requires_grad=True)

    z = Tensor.cat([x, y]).sum()
    z.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [1.0, 1.0])
    assert y.grad is not None
    np.testing.assert_allclose(y.grad, [1.0, 1.0])


def test_cat_backward_respects_dim():
    x = Tensor([[1.0], [2.0]], requires_grad=True)
    y = Tensor([[3.0, 4.0], [5.0, 6.0]], requires_grad=True)

    z = (Tensor.cat([x, y], dim=-1) * Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])).sum()
    z.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [[1.0], [4.0]])
    assert y.grad is not None
    np.testing.assert_allclose(y.grad, [[2.0, 3.0], [5.0, 6.0]])


def test_float_returns_new_tensor_without_mutating_source():
    x = Tensor(np.array([1.0, 2.0], dtype=np.float64), requires_grad=True)

    y = x.float()

    assert y is not x
    assert x.data.dtype == np.float64
    assert y.data.dtype == np.float32
    assert y.requires_grad


def test_float_cast_backpropagates_when_grad_enabled():
    x = Tensor(np.array([1.0, 2.0], dtype=np.float64), requires_grad=True)

    y = (x.float() * Tensor([2.0, 3.0])).sum()
    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [2.0, 3.0])


def test_float_respects_no_grad_when_casting():
    x = Tensor(np.array([1.0, 2.0], dtype=np.float64), requires_grad=True)

    with Tensor.no_grad():
        y = x.float()

    assert not y.requires_grad
    assert y.context is None


def test_long_returns_detached_int64_tensor():
    x = Tensor(np.array([1.2, 2.8], dtype=np.float64), requires_grad=True)

    y = x.long()

    assert y is not x
    assert x.data.dtype == np.float64
    assert y.data.dtype == np.int64
    assert not y.requires_grad
    assert y.grad is None


def test_long_returns_new_tensor_for_int64_input():
    x = Tensor(np.array([1, 2], dtype=np.int64))

    y = x.long()

    assert y is not x
    assert y.data.dtype == np.int64
    assert not y.requires_grad
