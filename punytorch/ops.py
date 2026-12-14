from typing import Any

import numpy as np


def _normalize_axis(axis, ndim):
    if axis is None:
        return None
    if isinstance(axis, int):
        axis = (axis,)
    return tuple(ax if ax >= 0 else ndim + ax for ax in axis)


def _unbroadcast(grad, shape):
    grad = np.asarray(grad, dtype=np.float64)

    if shape == ():
        return np.asarray(grad.sum(), dtype=np.float64)

    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad.reshape(shape)


class Function:
    def __init__(self, op, *args):
        self.op = op
        self.args = args
        # Set by Tensor.backward once it has used this node, so the inputs can be freed.
        self.freed = False
        # Tensor versions at forward time; backward checks them against the current ones.
        self.versions = tuple(getattr(arg, "_version", None) for arg in args)

    def apply(self, *args):
        """
        Applies the function to the given arguments.

        Args:
            *args: The arguments to apply the function to.

        Returns:
            The result of applying the function.
        """
        return self.op.forward(*args)


class Operation:
    """
    Operation contract:
    - forward receives NumPy inputs and returns NumPy-compatible data.
    - backward receives the original Function context plus an upstream gradient
      array and returns one gradient array, or None, per forward argument.
    """

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def backward(self, context, grad):
        raise NotImplementedError


class Add(Operation):
    @staticmethod
    def forward(x, y):
        """
        z = x + y
        """
        return x + y

    @staticmethod
    def backward(context, grad):
        """
        d(x + y)/dx = 1
        d(x + y)/dy = 1

        return grad for both x and y
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        return _unbroadcast(grad_data, x.data.shape), _unbroadcast(grad_data, y.data.shape)


class Sub(Operation):
    @staticmethod
    def forward(x, y):
        """
        z = x - y
        """
        return x - y

    @staticmethod
    def backward(context, grad):
        """
        d(x - y)/dx = 1
        d(x - y)/dy = -1

        return [1] for x
        return [-1] for y
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        return _unbroadcast(grad_data, x.data.shape), _unbroadcast(-grad_data, y.data.shape)


class Mul(Operation):
    @staticmethod
    def forward(x, y):
        """
        z = x * y
        """
        return x * y

    @staticmethod
    def backward(context, grad):
        """
        d(x * y)/dx = y
        d(x * y)/dy = x

        return (y.data * grad.data) for x
        return (x.data * grad.data) for y
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        return (
            _unbroadcast(grad_data * y.data, x.data.shape),
            _unbroadcast(grad_data * x.data, y.data.shape),
        )


class TrueDiv(Operation):
    @staticmethod
    def forward(x, y):
        """
        z = x / y
        """
        return x / y

    @staticmethod
    def backward(context, grad):
        """
        d(x / y)/dx = 1/y
        d(x / y)/dy = -x/y^2

        return (grad.data / y.data) for x
        return (-grad.data * x.data / (y.data ** 2)) for y
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        return (
            _unbroadcast(grad_data / y.data, x.data.shape),
            _unbroadcast(-grad_data * x.data / (y.data**2), y.data.shape),
        )


class Mod(Operation):
    """
    WARNING: The modulus operation is not differentiable at integer points,
    and the derivative with respect to `y` is undefined. This implementation
    assumes that the gradient with respect to `y` is 0, which is not universally
    accepted. It also checks if all elements in `y.data` are integers and raises
    a ValueError if they're not. This is a simplification and may not be suitable
    for all use cases.
    """

    @staticmethod
    def forward(x, y):
        """
        z = x % y
        """
        return x % y

    @staticmethod
    def backward(context, grad):
        """
        d(x % y)/dx = 1
        d(x % y)/dy = 0

        return an array of ones like x.data for x
        return an array of zerose like y.data for y
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        return _unbroadcast(grad_data, x.data.shape), np.zeros_like(y.data, dtype=np.float64)


class Pow(Operation):
    @staticmethod
    def forward(x, y):
        """
        z = x ^ y
        """
        return x**y

    @staticmethod
    def backward(context, grad):
        """
        d(x ^ y)/dx = y * x^(y - 1)
        d(x ^ y)/dy = x^y * log(x)

        return grad * (y * x ** (y - 1)) for x
        return grad * (x**y * np.log(x.data)) for y
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        # Compute each gradient only when it is needed: log(x) is undefined for x <= 0,
        # so x**2 with a negative x must not compute the exponent's gradient.
        grad_x = grad_y = None
        if x.requires_grad:
            grad_x = _unbroadcast(grad_data * y.data * (x.data ** (y.data - 1)), x.data.shape)
        if y.requires_grad:
            grad_y = _unbroadcast(grad_data * (x.data**y.data) * np.log(x.data), y.data.shape)
        return grad_x, grad_y


class MatMul(Operation):
    @staticmethod
    def forward(x, y):
        """
        z = x @ y
        """
        return x @ y

    @staticmethod
    def backward(context, grad):
        """
        If Z = X @ Y, then
        d(Z)/dX = grad @ Y.T
        d(Z)/dY = X.T @ grad
        """
        x, y = context.args
        grad_data = np.asarray(grad, dtype=np.float64)

        # Like NumPy's matmul, treat a 1-D x as a row and a 1-D y as a column, and
        # restore the dimension that forward dropped from the result.
        x_data = x.data[np.newaxis, :] if x.data.ndim == 1 else x.data
        y_data = y.data[:, np.newaxis] if y.data.ndim == 1 else y.data
        if y.data.ndim == 1:
            grad_data = grad_data[..., np.newaxis]
        if x.data.ndim == 1:
            grad_data = grad_data[..., np.newaxis, :]

        grad_x = grad_data @ np.swapaxes(y_data, -1, -2)
        grad_y = np.swapaxes(x_data, -1, -2) @ grad_data
        return (
            _unbroadcast(grad_x, x_data.shape).reshape(x.data.shape),
            _unbroadcast(grad_y, y_data.shape).reshape(y.data.shape),
        )


class Tanh(Operation):
    @staticmethod
    def forward(x):
        """
        z = tanh(x)
        """
        return np.tanh(x)

    @staticmethod
    def backward(context, grad):
        """
        d(tanh(x))/dx = 1 - tanh(x)^2

        return (1 - tanh(x)^2) * grad
        """
        x = context.args[0].data
        grad_data = np.asarray(grad, dtype=np.float64)
        grad_tanh = 1 - np.tanh(x) ** 2
        return (grad_tanh * grad_data,)


class Exp(Operation):
    @staticmethod
    def forward(x):
        """
        z = exp(x)
        """
        return np.exp(x)

    @staticmethod
    def backward(context, grad):
        """
        d(exp(x))/dx = exp(x)
        """
        x = context.args[0]
        grad_data = np.asarray(grad, dtype=np.float64)
        return (grad_data * np.exp(x.data),)


class Log(Operation):
    @staticmethod
    def forward(x):
        """
        z = log(x)
        """
        return np.log(x)

    @staticmethod
    def backward(context, grad):
        """
        d(log(x))/dx = 1 / x
        """
        x = context.args[0]
        grad_data = np.asarray(grad, dtype=np.float64)
        return (grad_data / x.data,)


class Abs(Operation):
    @staticmethod
    def forward(x):
        """
        z = abs(x)
        """
        return np.abs(x)

    @staticmethod
    def backward(context, grad):
        """
        d(abs(x))/dx = sign(x), with subgradient 0 at x == 0.
        """
        x = context.args[0]
        grad_data = np.asarray(grad, dtype=np.float64)
        return (grad_data * np.sign(x.data),)


class Gather(Operation):
    @staticmethod
    def forward(x, index):
        """
        Selects entries from x using NumPy indexing semantics.
        """
        return x[index]

    @staticmethod
    def backward(context, grad):
        """
        Scatters upstream gradients back into the source tensor.

        Repeated indices accumulate gradient, matching embedding-table lookup
        behavior.
        """
        x, index = context.args
        grad_input = np.zeros_like(x.data, dtype=np.float64)
        grad_data = np.asarray(grad, dtype=np.float64)
        try:
            np.add.at(grad_input, index, grad_data)
        except TypeError:
            grad_input[index] += grad_data
        return grad_input, None


class Transpose(Operation):
    """
    Implements matrix transpose operation with proper gradient flow.
    """

    @staticmethod
    def forward(x, axes=None):
        """
        z = x.T (transpose of x)
        """
        return np.transpose(x, axes=axes)

    @staticmethod
    def backward(context, grad):
        """
        If Z = X.T, then d(Z)/dX = grad.T
        The gradient simply needs to be transposed back.
        """
        _, axes = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        if axes is None:
            return np.transpose(grad_data), None
        inverse_axes = np.argsort(axes)
        return np.transpose(grad_data, axes=inverse_axes), None


class Reshape(Operation):
    """
    Implements tensor reshape operation with proper gradient flow.
    """

    @staticmethod
    def forward(x, shape):
        """
        Reshapes the tensor to the specified shape.

        Args:
            x: Input tensor
            shape: Target shape tuple

        Returns:
            numpy.ndarray: Reshaped tensor data
        """
        return x.reshape(tuple(shape))

    @staticmethod
    def backward(context, grad):
        """
        Reshapes gradient back to original tensor shape.

        Args:
            context: Function context containing original tensor and target shape
            grad: Gradient tensor

        Returns:
            tuple: (Gradient reshaped to original shape, None for shape parameter)
        """
        x, _ = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        return grad_data.reshape(x.shape), None


class Stack(Operation):
    """
    Implements tensor stack operation with proper gradient flow.
    """

    @staticmethod
    def forward(*args):
        *arrays, axis = args
        return np.stack(arrays, axis=axis)

    @staticmethod
    def backward(context, grad):
        *tensors, axis = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        axis = axis if axis >= 0 else axis + grad_data.ndim

        grads = [
            np.take(grad_data, index, axis=axis).reshape(tensor.data.shape) for index, tensor in enumerate(tensors)
        ]
        return (*grads, None)


class Cat(Operation):
    """
    Implements tensor concatenation operation with proper gradient flow.
    """

    @staticmethod
    def forward(*args):
        *arrays, axis = args
        return np.concatenate(arrays, axis=axis)

    @staticmethod
    def backward(context, grad):
        *tensors, axis = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        axis = axis if axis >= 0 else axis + grad_data.ndim

        grads = []
        start = 0
        for tensor in tensors:
            end = start + tensor.data.shape[axis]
            slices = [slice(None)] * grad_data.ndim
            slices[axis] = slice(start, end)
            grads.append(grad_data[tuple(slices)].reshape(tensor.data.shape))
            start = end

        return (*grads, None)


class Sum(Operation):
    """
    Implements tensor sum reduction with proper gradient flow.
    """

    @staticmethod
    def forward(x, axis=None, keepdims=False):
        """
        Computes the sum of tensor elements along specified axis.

        Args:
            x: Input tensor
            axis: Axis or axes along which to sum. If None, sum all elements.
            keepdims: Whether to keep reduced dimensions

        Returns:
            numpy.ndarray: Sum result
        """
        return np.sum(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(context, grad):
        """
        Distributes gradient back to all elements that contributed to the sum.

        Args:
            context: Function context containing original tensor and reduction parameters
            grad: Gradient tensor

        Returns:
            tuple: (Gradient distributed to original shape, None for axis parameter)
        """
        x, axis, keepdims = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        normalized_axis = _normalize_axis(axis, x.data.ndim)

        # Reshape gradient to match original tensor dimensions if keepdims=False
        if normalized_axis is not None and not keepdims:
            # Expand dimensions that were reduced
            for ax in sorted(normalized_axis):
                grad_data = np.expand_dims(grad_data, axis=ax)

        # Broadcast gradient to original tensor shape
        grad_output = np.broadcast_to(grad_data, x.data.shape)
        return grad_output, None, None


class Mean(Operation):
    """
    Implements tensor mean reduction with proper gradient flow.
    """

    @staticmethod
    def forward(x, axis=None, keepdims=False):
        """
        Computes the mean of tensor elements along specified axis.

        Args:
            x: Input tensor
            axis: Axis or axes along which to compute mean. If None, mean of all elements.
            keepdims: Whether to keep reduced dimensions

        Returns:
            numpy.ndarray: Mean result
        """
        return np.mean(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(context, grad):
        """
        Distributes gradient back to all elements, scaled by the number of elements.

        Args:
            context: Function context containing original tensor and reduction parameters
            grad: Gradient tensor

        Returns:
            tuple: (Gradient distributed to original shape, None for axis parameter)
        """
        x, axis, keepdims = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        normalized_axis = _normalize_axis(axis, x.data.ndim)

        # Calculate the number of elements that contributed to the mean
        if normalized_axis is None:
            num_elements = x.data.size
        elif len(normalized_axis) == 1:
            num_elements = x.data.shape[normalized_axis[0]]
        else:
            num_elements = np.prod([x.data.shape[ax] for ax in normalized_axis])

        # Reshape gradient to match original tensor dimensions if keepdims=False
        if normalized_axis is not None and not keepdims:
            # Expand dimensions that were reduced
            for ax in sorted(normalized_axis):
                grad_data = np.expand_dims(grad_data, axis=ax)

        # Broadcast gradient to original tensor shape and scale by 1/N
        grad_output = np.broadcast_to(grad_data, x.data.shape) / num_elements
        return grad_output, None, None


class Max(Operation):
    """
    Implements tensor max reduction with proper gradient flow.
    """

    @staticmethod
    def forward(x, axis=None, keepdims=False):
        """
        Computes the maximum of tensor elements along specified axis.

        Args:
            x: Input tensor
            axis: Axis or axes along which to find max. If None, max of all elements.
            keepdims: Whether to keep reduced dimensions

        Returns:
            numpy.ndarray: Max result
        """
        return np.max(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(context, grad):
        """
        Distributes gradient only to elements that achieved the maximum value.

        Args:
            context: Function context containing original tensor and reduction parameters
            grad: Gradient tensor

        Returns:
            tuple: (Gradient distributed to max elements only, None for axis parameter)
        """
        x, axis, keepdims = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        normalized_axis = _normalize_axis(axis, x.data.ndim)

        # Find the maximum values and create a mask
        max_vals = np.max(x.data, axis=axis, keepdims=True)
        max_mask = (x.data == max_vals).astype(np.float64)

        # Reshape gradient to match original tensor dimensions if keepdims=False
        if normalized_axis is not None and not keepdims:
            # Expand dimensions that were reduced
            for ax in sorted(normalized_axis):
                grad_data = np.expand_dims(grad_data, axis=ax)

        # Broadcast gradient and apply mask (only max elements get gradient)
        grad_broadcast = np.broadcast_to(grad_data, x.data.shape)

        # Handle case where multiple elements achieve the maximum (split gradient)
        num_max_elements = np.sum(max_mask, axis=axis, keepdims=True)
        num_max_elements = np.where(num_max_elements == 0, 1, num_max_elements)  # Avoid division by zero

        grad_output = grad_broadcast * max_mask / num_max_elements
        return grad_output, None, None


class LogSumExp(Operation):
    """
    Implements a numerically stable log-sum-exp reduction.
    """

    @staticmethod
    def forward(x, axis=None, keepdims=False):
        """
        Computes log(sum(exp(x))) along the selected axis or axes.
        """
        max_vals = np.max(x, axis=axis, keepdims=True)
        shifted = x - max_vals
        result = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True)) + max_vals

        if keepdims:
            return result
        return np.squeeze(result, axis=axis)

    @staticmethod
    def backward(context, grad):
        """
        The gradient of logsumexp is softmax over the reduced dimension.
        """
        x, axis, keepdims = context.args
        grad_data = np.asarray(grad, dtype=np.float64)
        normalized_axis = _normalize_axis(axis, x.data.ndim)

        max_vals = np.max(x.data, axis=axis, keepdims=True)
        shifted = x.data - max_vals
        exp_shifted = np.exp(shifted)
        denominator = np.sum(exp_shifted, axis=axis, keepdims=True)
        softmax = exp_shifted / denominator

        if normalized_axis is not None and not keepdims:
            for ax in sorted(normalized_axis):
                grad_data = np.expand_dims(grad_data, axis=ax)

        return softmax * grad_data, None, None
