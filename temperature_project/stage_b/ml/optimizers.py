"""Small deterministic differentiable eight-output linear/MLP regressor in NumPy.

MSE is averaged over samples and outputs. L1/L2 penalties apply to weights only.
Batch GD uses all training rows, SGD uses one row, Adam uses configured minibatches.
"""
import numpy as np
from sklearn.base import BaseEstimator,RegressorMixin


class DenseRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, hidden_layers=(), optimizer='adam', learning_rate=.003, epochs=300, batch_size=32,
                 tolerance=1e-7, patience=20, l1=0., l2=0., random_state=42, gradient_clip=10.):
        self.hidden_layers = hidden_layers
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.tolerance = tolerance
        self.patience = patience
        self.l1 = l1
        self.l2 = l2
        self.random_state = random_state
        self.gradient_clip = gradient_clip

    def fit(self, X, y):
        # Train model
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 2 or y.shape[1] != 8 or len(X) != len(y) or not len(X):
            raise ValueError('Expected n×features and n×8 targets')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite training inputs')
        if self.optimizer not in ('batch_gd', 'sgd', 'adam'):
            raise ValueError('Unknown optimizer')
        if (self.epochs < 1 or self.batch_size < 1 or self.patience < 1 or self.learning_rate <= 0
                or self.tolerance < 0 or min(self.l1, self.l2) < 0 or self.gradient_clip <= 0):
            raise ValueError('Invalid optimizer configuration')
        if not np.isfinite([self.learning_rate, self.tolerance, self.l1, self.l2, self.gradient_clip]).all():
            raise ValueError('Nonfinite hyperparameter')
        if any(type(v) is not int or v < 1 for v in self.hidden_layers):
            raise ValueError('Invalid hidden layer width')

        rng = np.random.default_rng(self.random_state)
        sizes = [X.shape[1], *self.hidden_layers, 8]
        self.weights_ = [rng.normal(0, np.sqrt(2 / (n_in + n_out)), (n_in, n_out)) for n_in, n_out in zip(sizes, sizes[1:])]
        self.biases_ = [np.zeros(n_out) for n_out in sizes[1:]]
        self.n_features_in_ = X.shape[1]

        params = self.weights_ + self.biases_
        m = [np.zeros_like(param) for param in params]
        v = [np.zeros_like(param) for param in params]
        batch_len = len(X) if self.optimizer == 'batch_gd' else 1 if self.optimizer == 'sgd' else self.batch_size
        self.loss_curve_ = []
        best_loss = float('inf')
        stale = 0
        step = 0
        best_params = None

        # Batch gradient descent / SGD / Adam optimization loop
        for epoch in range(self.epochs):
            order = np.arange(len(X)) if self.optimizer == 'batch_gd' else rng.permutation(len(X))
            for start in range(0, len(X), batch_len):
                idx = order[start:start + batch_len]
                X_batch = X[idx]
                y_batch = y[idx]
                acts = [X_batch]
                for i, (w, b) in enumerate(zip(self.weights_, self.biases_)):
                    z = acts[-1] @ w + b
                    acts.append(np.tanh(z) if i < len(self.weights_) - 1 else z)

                delta = 2 * (acts[-1] - y_batch) / (len(idx) * 8)
                grad_w = [None] * len(self.weights_)
                grad_b = [None] * len(self.weights_)
                for i in reversed(range(len(self.weights_))):
                    grad_w[i] = acts[i].T @ delta + self.l1 * np.sign(self.weights_[i]) + 2 * self.l2 * self.weights_[i]
                    grad_b[i] = delta.sum(axis=0)
                    if i:
                        delta = (delta @ self.weights_[i].T) * (1 - acts[i] ** 2)

                # Update weights
                grads = grad_w + grad_b
                norm = np.sqrt(sum(np.sum(grad * grad) for grad in grads))
                step += 1
                if not np.isfinite(norm):
                    raise FloatingPointError('Optimizer diverged; reduce learning rate')
                if norm > self.gradient_clip:
                    grads = [grad * self.gradient_clip / norm for grad in grads]

                lr = self.learning_rate
                for i, (param, grad) in enumerate(zip(params, grads)):
                    if self.optimizer == 'adam':
                        m[i] = .9 * m[i] + .1 * grad
                        v[i] = .999 * v[i] + .001 * grad * grad
                        param -= lr * (m[i] / (1 - .9 ** step)) / (np.sqrt(v[i] / (1 - .999 ** step)) + 1e-8)
                    else:
                        param -= lr * grad

            loss = float(
                np.mean((self.predict(X) - y) ** 2)
                + self.l1 * sum(np.abs(w).sum() for w in self.weights_)
                + self.l2 * sum((w * w).sum() for w in self.weights_)
            )
            if not np.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            self.loss_curve_.append(loss)
            if loss < best_loss - self.tolerance:
                best_loss = loss
                stale = 0
                best_params = [param.copy() for param in params]
            else:
                stale += 1
            if stale >= self.patience:
                break

        for param, best_p in zip(params, best_params):
            param[:] = best_p
        self.n_iter_ = epoch + 1
        return self

    def predict(self, X):
        # Predict temperatures
        out = np.asarray(X, dtype=float)
        if out.ndim != 2 or out.shape[1] != self.n_features_in_ or not np.isfinite(out).all():
            raise ValueError('Invalid prediction inputs')
        for i, (w, b) in enumerate(zip(self.weights_, self.biases_)):
            out = out @ w + b
            if i < len(self.weights_) - 1:
                out = np.tanh(out)
        return out
