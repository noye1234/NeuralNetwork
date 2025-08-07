import numpy as np

class NeuralNetwork:
    def __init__(self, sizes, activation="tanh"):
        """
        sizes       : list of layer sizes, e.g. [784, 128, 64, 10]
        activation  : "tanh" or "relu" (default: "tanh")
        """
        self.num_layers = len(sizes)
        self.sizes = sizes
        # Initialize biases randomly for each layer (except input)
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        # Initialize weights with Xavier-like initialization
        self.weights = [np.random.randn(y, x) / np.sqrt(x)
                        for x, y in zip(sizes[:-1], sizes[1:])]

        # Choose activation function and its derivative
        if activation.lower() == "relu":
            self.act = lambda z: np.maximum(0, z)
            self.act_prime = lambda z: (z > 0).astype(float)
        elif activation.lower() == "tanh":
            self.act = np.tanh
            self.act_prime = lambda z: 1 - np.tanh(z) ** 2
        else:
            raise ValueError("activation must be 'tanh' or 'relu'")

    # ---------- utilities ----------
    def softmax(self, z):
        # Softmax with numerical stability
        exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
        return exp_z / np.sum(exp_z, axis=0, keepdims=True)

    # ---------- forward / backward ----------
    def feedforward(self, x):
        # Forward pass through the network
        activation = x
        for b, w in zip(self.biases[:-1], self.weights[:-1]):
            activation = self.act(np.dot(w, activation) + b)
        z = np.dot(self.weights[-1], activation) + self.biases[-1]
        return self.softmax(z)  # Output layer uses softmax

    def backprop(self, X, Y):
        # Backward pass: compute gradients via backpropagation
        m = X.shape[1]  # batch size
        activations = [X]
        zs = []

        # Forward pass - save all activations and z-values
        a = X
        for b, w in zip(self.biases[:-1], self.weights[:-1]):
            z = np.dot(w, a) + b
            zs.append(z)
            a = self.act(z)
            activations.append(a)

        z = np.dot(self.weights[-1], a) + self.biases[-1]
        zs.append(z)
        a = self.softmax(z)
        activations.append(a)

        # Initialize gradients
        nabla_b = [np.zeros_like(b) for b in self.biases]
        nabla_w = [np.zeros_like(w) for w in self.weights]

        # Output layer error
        delta = activations[-1] - Y
        nabla_b[-1] = np.sum(delta, axis=1, keepdims=True)
        nabla_w[-1] = np.dot(delta, activations[-2].T)

        # Backpropagate the error
        for l in range(2, self.num_layers):
            z = zs[-l]
            delta = np.dot(self.weights[-l + 1].T, delta) * self.act_prime(z)
            nabla_b[-l] = np.sum(delta, axis=1, keepdims=True)
            nabla_w[-l] = np.dot(delta, activations[-l - 1].T)

        return nabla_b, nabla_w

    # ---------- training ----------
    def fit(self, X, y):
        # Train the model using mini-batch gradient descent
        epochs = 15
        batch_size = 128
        eta = 0.1  # base learning rate
        n = X.shape[0]  # number of samples

        for epoch in range(epochs):
            # Shuffle the data each epoch
            idx = np.random.permutation(n)
            X_shuff, y_shuff = X[idx], y[idx]

            for k in range(0, n, batch_size):
                # Create mini-batch
                Xb = X_shuff[k:k + batch_size].T  # (features, batch)
                yb = y_shuff[k:k + batch_size].T  # (classes, batch)

                # Compute gradients
                nabla_b, nabla_w = self.backprop(Xb, yb)

                # Adjust learning rate based on batch size
                lr = eta / Xb.shape[1]

                # Update weights and biases
                self.weights = [w - lr * dw for w, dw in zip(self.weights, nabla_w)]
                self.biases  = [b - lr * db for b, db in zip(self.biases, nabla_b)]

    # ---------- evaluation ----------
    def predict(self, X):
        # Predict class probabilities for inputs
        return self.feedforward(X.T).T

    def score(self, X, y):
        # Cross-entropy loss
        y_pred = self.predict(X)
        eps = 1e-12
        loss = -np.mean(np.sum(y * np.log(np.clip(y_pred, eps, 1 - eps)), axis=1))
        return loss

    def accuracy(self, X, y):
        # Compute classification accuracy
        return np.mean(np.argmax(self.predict(X), axis=1) == np.argmax(y, axis=1))
