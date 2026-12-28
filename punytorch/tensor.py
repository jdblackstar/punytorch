from __future__ import annotations

import numpy as np

from punytorch.activations import ReLU, Sigmoid, Softmax
from punytorch.ops import (
    Abs,
    Add,
    Cat,
    Exp,
    Function,
    Gather,
    Log,
    LogSumExp,
    MatMul,
    Max,
    Mean,
    Mod,
    Mul,
    Pow,
    Reshape,
    Stack,
    Sub,
    Sum,
    Tanh,
    TrueDiv,
)


class Tensor:
    _compute_grad = True

    def __init__(self, data, requires_grad=False):
        self._version = 0
        if isinstance(data, Tensor):
            self.data = data.data.copy()
        elif isinstance(data, np.ndarray):
            self.data = data
        else:
            self.data = np.array(data)
        if requires_grad and not np.issubdtype(self.data.dtype, np.floating):
            # Gradients are fractional, so they cannot live in an integer or boolean tensor.
            raise TypeError(
                f"Only floating point tensors can require gradients, got dtype {self.data.dtype}. "
                "Pass float data, such as [1.0, 2.0], or call .float() first."
            )
        self.requires_grad = requires_grad
        # backward() creates the gradient, as float64, the first time it reaches this tensor.
        self.grad = None
        self.dtype = self.data.dtype
        self.context = None

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        # Every assignment, including `t.data -= x`, counts as a change, so backward can tell
        # when an operation's input changed after the forward pass. Item assignment such as
        # `t.data[0] = x` changes the array without going through here and is not detected.
        self._data = value
        self._version += 1

    @staticmethod
    def _should_track(*values):
        return Tensor._compute_grad and any(isinstance(value, Tensor) and value.requires_grad for value in values)

    @staticmethod
    def _match_grad_shape(grad, shape):
        if isinstance(grad, Tensor):
            grad = grad.data
        grad = np.asarray(grad, dtype=np.float64)
        if grad.shape == shape:
            return grad
        if shape == ():
            return np.asarray(grad.sum(), dtype=np.float64)
        if grad.shape == ():
            return np.broadcast_to(grad, shape).astype(np.float64)
        return grad.reshape(shape)

    @property
    def shape(self):
        return self.data.shape

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        index_data = index.data if isinstance(index, Tensor) else index
        track = Tensor._should_track(self)
        result = Tensor(Gather.forward(self.data, index_data), requires_grad=track)
        if track:
            result.context = Function(Gather, self, index_data)

        return result

    @property
    def T(self):
        from punytorch.ops import Function, Transpose

        track = Tensor._should_track(self)
        result = Tensor(Transpose.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(Transpose, self, None)
        return result

    def transpose(self, dim0, dim1):
        """
        Returns a tensor with dimensions dim0 and dim1 swapped.

        Args:
            dim0 (int): The first dimension to be swapped.
            dim1 (int): The second dimension to be swapped.

        Returns:
            Tensor: A tensor with dimensions dim0 and dim1 swapped.
        """
        axes = list(range(self.data.ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        axes = tuple(axes)
        from punytorch.ops import Transpose

        track = Tensor._should_track(self)
        result = Tensor(Transpose.forward(self.data, axes), requires_grad=track)
        if track:
            result.context = Function(Transpose, self, axes)
        return result

    def tolist(self):
        return self.data.tolist()

    def item(self):
        assert np.prod(self.data.shape) == 1, "Only one element tensors can be converted to Python scalars"
        return self.data.item()

    @staticmethod
    def data_to_numpy(data):
        if isinstance(data, (int, float)):
            return np.array([data])
        if isinstance(data, (list, tuple)):
            return np.array(data)
        if isinstance(data, np.ndarray):
            return data
        if isinstance(data, Tensor):
            return data.data.copy()
        raise ValueError(f"Invalid value passed to tensor. Type: {type(data)}")

    def clone(self):
        """
        Creates a copy of the tensor that doesn't share memory with the original tensor.

        Returns:
            Tensor: A copy of the tensor.
        """
        return Tensor(self.data.copy(), requires_grad=self.requires_grad)

    @staticmethod
    def stack(tensors, axis=0):
        tensors = [Tensor.ensure_tensor(t) for t in tensors]
        track = Tensor._should_track(*tensors)
        result = Tensor(Stack.forward(*[t.data for t in tensors], axis), requires_grad=track)
        if track:
            result.context = Function(Stack, *tensors, axis)
        return result

    def detach(self):
        """
        Creates a new Tensor that shares the same data but requires no gradient computation.

        Returns:
            Tensor: A new Tensor with the same data but requires_grad=False.
        """
        return Tensor(self.data, requires_grad=False)

    def backward(self, grad=None):
        if grad is None:
            grad = np.ones_like(self.data, dtype=np.float64)

        # Sort the graph so that each tensor comes after every tensor computed from it.
        # Walking that order backward runs each operation's backward exactly once, with
        # the gradients from all of its uses already summed.
        order = []
        visited = set()
        stack = [(self, False)]
        while stack:
            tensor, inputs_ordered = stack.pop()
            if inputs_ordered:
                order.append(tensor)
                continue
            if id(tensor) in visited:
                continue
            visited.add(id(tensor))
            stack.append((tensor, True))
            if tensor.context is not None:
                if tensor.context.freed:
                    raise RuntimeError(
                        "Trying to backward through the graph a second time. backward() frees the graph "
                        "it used; run the forward pass again to build a new one."
                    )
                for arg in tensor.context.args:
                    if isinstance(arg, Tensor) and arg.requires_grad:
                        stack.append((arg, False))

        grads = {id(self): Tensor._match_grad_shape(grad, self.data.shape)}
        for tensor in reversed(order):
            grad_data = grads.pop(id(tensor), None)
            if grad_data is None:
                continue
            # Only leaves (tensors no operation produced, such as parameters and inputs) keep
            # their gradient; an intermediate tensor's gradient is only passed through.
            if tensor.requires_grad and tensor.context is None:
                if tensor.grad is None:
                    tensor.grad = np.zeros_like(tensor.data, dtype=np.float64)
                tensor.grad += grad_data
            if tensor.context is not None:
                for arg, version in zip(tensor.context.args, tensor.context.versions):
                    if isinstance(arg, Tensor) and arg._version != version:
                        raise RuntimeError(
                            f"An input of {tensor.context.op.__name__} was modified after the forward pass, "
                            "so its gradient would use the new values. Run the forward pass again after "
                            "changing tensor data."
                        )
                arg_grads = tensor.context.op.backward(tensor.context, grad_data)
                for arg, grad_arg in zip(tensor.context.args, arg_grads):
                    if isinstance(arg, Tensor) and arg.requires_grad and grad_arg is not None:
                        grad_arg = Tensor._match_grad_shape(grad_arg, arg.data.shape)
                        # Never add in place: grad_arg may be a view of another tensor's gradient.
                        grads[id(arg)] = grads[id(arg)] + grad_arg if id(arg) in grads else grad_arg

        # Free the graph, as PyTorch does: drop each node's references to its inputs, so the
        # intermediate arrays can be released, and make a second backward through it an error
        # instead of silently adding the same gradients again.
        for tensor in order:
            if tensor.context is not None:
                tensor.context.args = ()
                tensor.context.freed = True

    @staticmethod
    def ensure_tensor(data):
        if isinstance(data, Tensor):
            return data
        return Tensor(data)

    """
    ML OPS
    """

    def no_grad():
        """
        This context manager can temporarily disable gradient computation.
        """

        class NoGradContext:
            def __call__(self, func):
                def wrapper(*args, **kwargs):
                    with NoGradContext():
                        return func(*args, **kwargs)

                return wrapper

            def __enter__(self):
                self.prev = Tensor._compute_grad
                Tensor._compute_grad = False

            def __exit__(self, exc_type, exc_value, traceback):
                Tensor._compute_grad = self.prev

        return NoGradContext()

    def prod(self, iterable):
        result = 1
        for x in iterable:
            result *= x
        return result

    def reshape(self, *shape):
        """
        Returns a tensor with the specified shape.

        Args:
            *shape: Target shape dimensions

        Returns:
            Tensor: Reshaped tensor with proper gradient tracking
        """
        if isinstance(shape[0], tuple):
            shape = shape[0]
        curr = self.prod(self.shape)
        target = self.prod(s for s in shape if s != -1)
        shape = tuple(curr // target if s == -1 else s for s in shape)

        track = Tensor._should_track(self)
        result = Tensor(Reshape.forward(self.data, shape), requires_grad=track)
        if track:
            result.context = Function(Reshape, self, shape)
        return result

    """
    REDUCTION OPS
    """

    def sum(self, axis=None, keepdims=False):
        """
        Returns the sum of tensor elements along specified axis.

        Args:
            axis: Axis or axes along which to sum. If None, sum all elements.
            keepdims: Whether to keep reduced dimensions.

        Returns:
            Tensor: Sum result with proper gradient tracking.
        """
        track = Tensor._should_track(self)
        result = Tensor(Sum.forward(self.data, axis, keepdims), requires_grad=track)
        if track:
            result.context = Function(Sum, self, axis, keepdims)
        return result

    def mean(self, axis=None, keepdims=False):
        """
        Returns the mean of tensor elements along specified axis.

        Args:
            axis: Axis or axes along which to compute mean. If None, mean of all elements.
            keepdims: Whether to keep reduced dimensions.

        Returns:
            Tensor: Mean result with proper gradient tracking.
        """
        track = Tensor._should_track(self)
        result = Tensor(Mean.forward(self.data, axis, keepdims), requires_grad=track)
        if track:
            result.context = Function(Mean, self, axis, keepdims)
        return result

    def max(self, axis=None, keepdims=False):
        """
        Returns the maximum of tensor elements along specified axis.

        Args:
            axis: Axis or axes along which to find max. If None, max of all elements.
            keepdims: Whether to keep reduced dimensions.

        Returns:
            Tensor: Max result with proper gradient tracking.
        """
        track = Tensor._should_track(self)
        result = Tensor(Max.forward(self.data, axis, keepdims), requires_grad=track)
        if track:
            result.context = Function(Max, self, axis, keepdims)
        return result

    def logsumexp(self, axis=None, keepdims=False):
        """
        Returns log(sum(exp(x))) along the specified axis using a stable reduction.
        """
        track = Tensor._should_track(self)
        result = Tensor(LogSumExp.forward(self.data, axis, keepdims), requires_grad=track)
        if track:
            result.context = Function(LogSumExp, self, axis, keepdims)
        return result

    """
    BINARY OPS
    """

    def __add__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(Add.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(Add, self, other)
        return result

    def __sub__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(Sub.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(Sub, self, other)
        return result

    def __mul__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(Mul.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(Mul, self, other)
        return result

    def __truediv__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(TrueDiv.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(TrueDiv, self, other)
        return result

    def __mod__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(Mod.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(Mod, self, other)
        return result

    def __pow__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(Pow.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(Pow, self, other)
        return result

    def __matmul__(self, other):
        other = Tensor.ensure_tensor(other)
        track = Tensor._should_track(self, other)
        result = Tensor(MatMul.forward(self.data, other.data), requires_grad=track)
        if track:
            result.context = Function(MatMul, self, other)
        return result

    # Right-hand operators for scalar operations
    def __radd__(self, other) -> Tensor:
        return self.__add__(other)

    def __rmul__(self, other) -> Tensor:
        return self.__mul__(other)

    def __rsub__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        return other.__sub__(self)

    def __rtruediv__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        return other.__truediv__(self)

    def __rpow__(self, other) -> Tensor:
        other = Tensor.ensure_tensor(other)
        return other.__pow__(self)

    """
    UNARY OPS
    """

    def __abs__(self) -> Tensor:
        track = Tensor._should_track(self)
        result = Tensor(Abs.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(Abs, self)
        return result

    def __neg__(self) -> Tensor:
        return self * -1

    def __invert__(self) -> Tensor:
        return Tensor(~self.data)

    def __repr__(self) -> str:
        return f"tensor({self.data})"

    def tanh(self):
        track = Tensor._should_track(self)
        result = Tensor(Tanh.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(Tanh, self)
        return result

    def exp(self):
        track = Tensor._should_track(self)
        result = Tensor(Exp.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(Exp, self)
        return result

    def log(self):
        track = Tensor._should_track(self)
        result = Tensor(Log.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(Log, self)
        return result

    def gather(self, index):
        return self[index]

    # TODO: implement new argmax function

    """
    ACTIVATIONS
    """

    def zero_grad(self):
        self.grad = np.zeros_like(self.data, dtype=float)

    def relu(self):
        track = Tensor._should_track(self)
        result = Tensor(ReLU.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(ReLU, self)
        return result

    def sigmoid(self):
        track = Tensor._should_track(self)
        result = Tensor(Sigmoid.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(Sigmoid, self)
        return result

    def softmax(self, dim=None):
        track = Tensor._should_track(self)
        result = Tensor(Softmax.forward(self.data, dim=dim), requires_grad=track)
        if track:
            result.context = Function(Softmax, self, dim)
        return result

    def cross_entropy(self, targets):
        """
        Computes cross entropy loss between logits and targets.

        Args:
            targets (Tensor): One-hot encoded target labels

        Returns:
            Tensor: Scalar loss value with gradient computation enabled
        """
        from punytorch.losses import CrossEntropyLoss

        return self._loss(CrossEntropyLoss, targets)

    def mse_loss(self, targets):
        """
        Computes the mean squared error between this tensor's predictions and targets.

        Args:
            targets (Tensor): Target values, the same shape as the predictions

        Returns:
            Tensor: Scalar mean of the squared differences
        """
        from punytorch.losses import MSELoss

        return self._loss(MSELoss, targets)

    def binary_cross_entropy(self, targets):
        """
        Computes binary cross entropy between predicted probabilities and targets.

        Args:
            targets (Tensor): Target labels in [0, 1], the same shape as the predictions

        Returns:
            Tensor: Scalar mean loss over all elements. Predictions are clipped away from
            0 and 1, so they should be probabilities, such as the output of sigmoid().
        """
        from punytorch.losses import BinaryCrossEntropyLoss

        return self._loss(BinaryCrossEntropyLoss, targets)

    def categorical_cross_entropy(self, targets):
        """
        Computes categorical cross entropy between predicted probabilities and targets.

        Unlike cross_entropy(), this takes probabilities, such as the output of softmax(),
        not raw logits.

        Args:
            targets (Tensor): One-hot encoded target labels

        Returns:
            Tensor: Scalar loss, summed over all elements rather than averaged
        """
        from punytorch.losses import CategoricalCrossEntropyLoss

        return self._loss(CategoricalCrossEntropyLoss, targets)

    def _loss(self, loss_op, targets):
        """Applies a loss operation to this tensor's predictions and the targets, which get no gradient."""
        # Save a copy of the targets' values: backward then never walks into, or frees, a graph
        # that produced them, and later changes to the targets cannot change this loss's gradient.
        targets = Tensor(Tensor.ensure_tensor(targets).data.copy())
        track = Tensor._should_track(self)
        result = Tensor(loss_op.forward(self.data, targets.data), requires_grad=track)
        if track:
            result.context = Function(loss_op, self, targets)
        return result

    """
    TYPING STUFF
    """

    def float(self):
        from punytorch.ops import Function

        class FloatCast:
            @staticmethod
            def forward(x):
                return x.astype(np.float32)

            @staticmethod
            def backward(context, grad):
                return (np.asarray(grad, dtype=np.float64),)

        track = Tensor._should_track(self)
        result = Tensor(FloatCast.forward(self.data), requires_grad=track)
        if track:
            result.context = Function(FloatCast, self)
        return result

    """
    CUSTOM METHODS FOR GENERATE FUNCTION
    """

    @staticmethod
    def zeros(shape):
        return Tensor(np.zeros(shape))

    @staticmethod
    def multinomial(input, num_samples):
        return Tensor(np.random.choice(range(input.shape[1]), size=num_samples, p=input.data[0]))

    @staticmethod
    def cat(tensors, dim=0):
        tensors = [Tensor.ensure_tensor(t) for t in tensors]
        track = Tensor._should_track(*tensors)
        result = Tensor(Cat.forward(*[t.data for t in tensors], dim), requires_grad=track)
        if track:
            result.context = Function(Cat, *tensors, dim)
        return result

    def long(self):
        """
        Converts the tensor to a 64-bit integer tensor.
        """
        return Tensor(self.data.astype(np.int64), requires_grad=False)

    def to(self, device):
        """
        Moves the tensor to the specified device. Currently, only 'cpu' is supported.

        Args:
            device (str): The device to move the tensor to ('cpu' supported).

        Returns:
            Tensor: A new tensor moved to the specified device.
        """
        if device == "cpu":
            return self  # Since NumPy arrays are already on the CPU, just return self.
        else:
            raise NotImplementedError("Only 'cpu' device is supported for the Tensor class.")
