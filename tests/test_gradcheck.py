import numpy as np
import pytest

from punytorch.tensor import Tensor

EPS = 1e-6
ATOL = 2e-5
RTOL = 2e-5


def _as_array(data):
    return np.array(data, dtype=np.float64, copy=True)


def _scalar_value(output, upstream):
    data = np.asarray(output.data, dtype=np.float64)
    if upstream is None:
        assert data.size == 1
        return float(data.reshape(-1)[0])
    return float(np.sum(data * upstream))


def _make_tensors(arrays, wrt):
    return [Tensor(array.copy(), requires_grad=index in wrt) for index, array in enumerate(arrays)]


def _finite_difference(fn, arrays, arg_index, upstream):
    expected = np.zeros_like(arrays[arg_index], dtype=np.float64)

    for index in np.ndindex(expected.shape):
        plus = [array.copy() for array in arrays]
        minus = [array.copy() for array in arrays]
        plus[arg_index][index] += EPS
        minus[arg_index][index] -= EPS

        plus_output = fn(*_make_tensors(plus, wrt=()))
        minus_output = fn(*_make_tensors(minus, wrt=()))
        expected[index] = (_scalar_value(plus_output, upstream) - _scalar_value(minus_output, upstream)) / (2 * EPS)

    return expected


def assert_gradcheck(fn, inputs, *, upstream=None, wrt=None):
    arrays = [_as_array(data) for data in inputs]
    if wrt is None:
        wrt = tuple(range(len(arrays)))
    if upstream is not None:
        upstream = _as_array(upstream)

    tensors = _make_tensors(arrays, wrt)
    output = fn(*tensors)
    output.backward(None if upstream is None else Tensor(upstream))

    for arg_index in wrt:
        expected = _finite_difference(fn, arrays, arg_index, upstream)
        actual = tensors[arg_index].grad
        assert actual is not None
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    ("fn", "inputs", "upstream"),
    [
        (
            lambda x, y: x + y,
            ([1.0, -2.0, 0.5], [-0.5, 3.0, 2.0]),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x - y,
            ([1.0, -2.0, 0.5], [-0.5, 3.0, 2.0]),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x * y,
            ([1.0, -2.0, 0.5], [-0.5, 3.0, 2.0]),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x / y,
            ([1.0, -2.0, 0.5], [2.0, -4.0, 0.75]),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x**y,
            ([0.8, 1.2, 1.7], [1.5, 2.0, 0.5]),
            [0.25, -1.0, 2.0],
        ),
    ],
)
def test_elementwise_vector_gradcheck(fn, inputs, upstream):
    assert_gradcheck(fn, inputs, upstream=upstream)


@pytest.mark.parametrize(
    ("fn", "inputs", "upstream"),
    [
        (
            lambda x, y: x + y,
            ([1.0, -2.0, 0.5], 0.75),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x - y,
            ([1.0, -2.0, 0.5], 0.75),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x * y,
            ([1.0, -2.0, 0.5], 0.75),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x / y,
            ([1.0, -2.0, 0.5], 1.5),
            [0.25, -1.0, 2.0],
        ),
        (
            lambda x, y: x**y,
            ([0.8, 1.2, 1.7], 1.5),
            [0.25, -1.0, 2.0],
        ),
    ],
)
def test_elementwise_scalar_operand_gradcheck(fn, inputs, upstream):
    assert_gradcheck(fn, inputs, upstream=upstream)


def test_pow_with_constant_exponent_skips_exponent_gradient():
    # d(x**y)/dy needs log(x), which is undefined for x <= 0. A constant exponent
    # needs no gradient, so negative and zero bases must not hit that log.
    with np.errstate(all="raise"):
        assert_gradcheck(lambda x: x**2, ([-2.0, 0.0, 3.0],), upstream=[0.25, -1.0, 2.0])


def test_matmul_gradcheck():
    assert_gradcheck(
        lambda x, y: x @ y,
        (
            [[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]],
            [[0.5, -1.0], [2.0, 0.75], [-1.5, 1.25]],
        ),
        upstream=[[0.5, -1.0], [1.5, 0.25]],
    )


@pytest.mark.parametrize(
    ("inputs", "upstream"),
    [
        # matrix @ vector
        (([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]], [0.5, -1.0, 2.0]), [0.5, -1.5]),
        # vector @ matrix
        (([1.0, -2.0, 0.5], [[0.5, -1.0], [2.0, 0.75], [-1.5, 1.25]]), [0.5, -1.5]),
        # vector @ vector
        (([1.0, -2.0, 0.5], [0.5, -1.0, 2.0]), None),
        # batched matrix @ vector
        (
            ([[[1.0, -2.0], [0.5, 0.25]], [[1.5, -1.0], [2.0, 0.75]]], [0.5, -1.5]),
            [[0.5, -1.0], [1.5, 0.25]],
        ),
        # vector @ batched matrix
        (
            ([0.5, -1.5], [[[1.0, -2.0], [0.5, 0.25]], [[1.5, -1.0], [2.0, 0.75]]]),
            [[0.5, -1.0], [1.5, 0.25]],
        ),
    ],
)
def test_matmul_with_vector_operand_gradcheck(inputs, upstream):
    assert_gradcheck(lambda x, y: x @ y, inputs, upstream=upstream)


@pytest.mark.parametrize(
    ("fn", "inputs"),
    [
        (lambda x: x.sum(), ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],)),
        (lambda x: x.mean(), ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],)),
    ],
)
def test_reduction_scalar_gradcheck(fn, inputs):
    assert_gradcheck(fn, inputs)


@pytest.mark.parametrize(
    ("fn", "inputs", "upstream"),
    [
        (
            lambda x: x.sum(axis=1),
            ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],),
            [0.5, -1.5],
        ),
        (
            lambda x: x.mean(axis=0),
            ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],),
            [0.5, -1.5, 2.0],
        ),
    ],
)
def test_reduction_vector_gradcheck(fn, inputs, upstream):
    assert_gradcheck(fn, inputs, upstream=upstream)


def test_reshape_gradcheck():
    assert_gradcheck(
        lambda x: x.reshape(3, 2),
        ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],),
        upstream=[[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]],
    )


@pytest.mark.parametrize(
    ("fn", "inputs", "upstream"),
    [
        (lambda x: x.exp(), ([-1.5, -0.2, 0.4, 2.0],), [0.5, -1.0, 1.5, 0.25]),
        (lambda x: x.log(), ([0.5, 1.2, 2.0, 3.5],), [0.5, -1.0, 1.5, 0.25]),
        (lambda x: x.relu(), ([-1.5, -0.2, 0.4, 2.0],), [0.5, -1.0, 1.5, 0.25]),
        (lambda x: x.sigmoid(), ([-1.5, -0.2, 0.4, 2.0],), [0.5, -1.0, 1.5, 0.25]),
    ],
)
def test_activation_gradcheck(fn, inputs, upstream):
    assert_gradcheck(fn, inputs, upstream=upstream)


def test_logsumexp_scalar_gradcheck():
    assert_gradcheck(
        lambda x: x.logsumexp(),
        ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],),
    )


def test_logsumexp_axis_gradcheck():
    assert_gradcheck(
        lambda x: x.logsumexp(axis=1),
        ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],),
        upstream=[0.5, -1.5],
    )


def test_logsumexp_keepdims_gradcheck():
    assert_gradcheck(
        lambda x: x.logsumexp(axis=1, keepdims=True),
        ([[1.0, -2.0, 0.5], [3.0, -1.5, 2.0]],),
        upstream=[[0.5], [-1.5]],
    )


@pytest.mark.parametrize(
    ("fn", "inputs"),
    [
        (
            lambda pred, target: pred.mse_loss(target),
            ([[1.2, -0.7, 0.3], [-0.4, 0.9, 1.5]], [[1.0, 0.5, 0.0], [0.0, 1.0, 2.0]]),
        ),
        (
            lambda pred, target: pred.binary_cross_entropy(target),
            ([[0.9, 0.2, 0.6], [0.3, 0.75, 0.1]], [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        ),
        (
            lambda pred, target: pred.categorical_cross_entropy(target),
            ([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        ),
    ],
)
def test_loss_method_gradcheck(fn, inputs):
    assert_gradcheck(fn, inputs, wrt=(0,))


def test_loss_methods_match_known_values():
    pred = Tensor([[0.7, 0.2, 0.1]], requires_grad=True)
    target = Tensor([[1.0, 0.0, 0.0]])

    # Expected values computed by hand from each formula, not from punytorch.
    assert np.isclose(pred.mse_loss(target).item(), (0.09 + 0.04 + 0.01) / 3)
    assert np.isclose(
        pred.binary_cross_entropy(target).item(),
        -(np.log(0.7) + np.log(0.8) + np.log(0.9)) / 3,
    )
    assert np.isclose(pred.categorical_cross_entropy(target).item(), -np.log(0.7))

    # The targets never get a gradient.
    grad_target = Tensor([[1.0, 0.0, 0.0]], requires_grad=True)
    pred.mse_loss(grad_target).backward()
    assert grad_target.grad is None
    assert pred.grad is not None
    np.testing.assert_allclose(pred.grad, [[-0.2, 0.4 / 3, 0.2 / 3]])


def test_loss_leaves_a_target_graph_untouched():
    source = Tensor([1.0, 0.0], requires_grad=True)
    target = source * 2.0
    pred = Tensor([0.5, 0.5], requires_grad=True)

    pred.mse_loss(target).backward()
    # The loss must not have walked into, or freed, the graph that produced the target.
    assert source.grad is None
    target.sum().backward()
    assert source.grad is not None
    np.testing.assert_allclose(source.grad, [2.0, 2.0])


def test_loss_gradient_uses_targets_from_the_forward_pass():
    pred = Tensor([0.7, 0.2, 0.1], requires_grad=True)
    target = Tensor([1.0, 0.0, 0.0])
    loss = pred.mse_loss(target)
    # Changing the target after the forward pass must not change this loss's gradient.
    target.data -= 1.0
    loss.backward()
    assert pred.grad is not None
    np.testing.assert_allclose(pred.grad, [-0.2, 0.4 / 3, 0.2 / 3])


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_probability_losses_stay_finite_for_exact_zero_and_one(dtype):
    # A float32 sigmoid saturates to exactly 1.0, and 1 - 1e-15 rounds to 1.0 in float32.
    pred = Tensor(np.array([1.0, 0.0], dtype=dtype), requires_grad=True)
    target = Tensor([1.0, 0.0])
    for loss in (pred.binary_cross_entropy(target), pred.categorical_cross_entropy(target)):
        loss.backward()
        assert np.isfinite(loss.data)
        assert pred.grad is not None and np.all(np.isfinite(pred.grad))
        pred.grad = None


def test_probability_loss_gradients_are_zero_where_clipping_flattens_the_loss():
    # Below the 1e-15 clip floor, nudging the prediction cannot change the loss.
    pred = Tensor([1e-16, 0.5], requires_grad=True)
    target = Tensor([1.0, 1.0])
    pred.categorical_cross_entropy(target).backward()
    assert pred.grad is not None
    np.testing.assert_allclose(pred.grad, [0.0, -2.0])

    pred.grad = None
    pred.binary_cross_entropy(target).backward()
    assert pred.grad is not None
    np.testing.assert_allclose(pred.grad, [0.0, -1.0])


def test_cross_entropy_2d_logits_gradcheck():
    assert_gradcheck(
        lambda logits, targets: logits.cross_entropy(targets),
        (
            [[1.2, -0.7, 0.3], [-0.4, 0.9, 1.5]],
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        wrt=(0,),
    )
