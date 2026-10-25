"""Small CUDA classifier over sparse TF-IDF; densify only one batch at a time."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class CudaClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, epochs=30, batch_size=64, learning_rate=0.003, seed=42, regularization=0.5):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.regularization = regularization

    def fit(self, X, y):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Install CUDA PyTorch or use --backend cpu.')
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError('epochs, batch_size, and learning_rate must be positive.')
        self.device_name_ = torch.cuda.get_device_name(0)
        print(f'CUDA training on {self.device_name_}', flush=True)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.classes_, labels = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        net = torch.nn.Linear(X.shape[1], len(self.classes_)).cuda()
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        weights = len(labels) / (len(self.classes_) * np.bincount(labels))
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device='cuda'))
        rng = np.random.default_rng(self.seed)
        self.loss_history_ = []
        for epoch in range(self.epochs):
            indices = rng.permutation(X.shape[0])
            running_loss = 0.0
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                features = torch.as_tensor(X[batch].toarray(), device='cuda', dtype=torch.float32)
                target = torch.as_tensor(labels[batch], device='cuda', dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                # Explicit L2 matches the scale of sklearn LogisticRegression(C=2).
                loss = loss_fn(net(features), target) + self.regularization * net.weight.square().sum() / (2 * X.shape[0])
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(batch)
            self.loss_history_.append(running_loss / X.shape[0])
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f'Epoch {epoch + 1}/{self.epochs}: training loss={self.loss_history_[-1]:.4f}', flush=True)
        # Persist CPU arrays, so inference also works on a machine without CUDA.
        self.weight_ = net.weight.detach().cpu().numpy()
        self.bias_ = net.bias.detach().cpu().numpy()
        del optimizer, net
        torch.cuda.empty_cache()
        return self

    def predict_proba(self, X):
        logits = np.asarray(X @ self.weight_.T) + self.bias_
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
