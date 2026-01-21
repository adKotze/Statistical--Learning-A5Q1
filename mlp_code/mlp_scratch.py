import numpy as np

class Layer:
    
    def __init__(self):
        self.trainable = True
        self.activation = None

    def __str__(self):
        raise NotImplementedError

    def forward(self, inputs):
        raise NotImplementedError
    
    def backward_pass(self, grad):
        raise NotImplementedError
    
class Model:
    
    def __init__(self):
        self.layers = []
        self.loss = []
    
    def add(self, layer):
        self.layers.append(layer)

    def predict(self, X):
        layer_input = X
        for i, _ in enumerate(self.layers):
            layer_input = self.layers[i].forward(layer_input)
        return layer_input

    def fit(self, X_train, y_train, loss_fn, learning_rate, epochs, verbose=False):
        for epoch in range(epochs):
            loss = self._fit_on_epoch(X_train, y_train, learning_rate, loss_fn)
            if verbose:
                if epoch % 500 == 0:
                    print(f'Epoch: {epoch}. Loss: {loss}')
    
    def _fit_on_epoch(self, X, y, learning_rate, loss_fn):
        forward = X
        for i, _ in enumerate(self.layers):
            forward = self.layers[i].forward(forward)

        error = loss_fn.forward(forward, y)
        gradient = loss_fn.backward()
        self.loss.append(error)
        for i in reversed(range(len(self.layers))):
            gradient, grad_weights, grad_bias = self.layers[i].backward(gradient)
            self.layers[i].apply_gradients(grad_weights, grad_bias, learning_rate)
        return error

class Dense(Layer):

    def __init__(self, in_features, out_features, activation='Linear'):
        '''
        Activation function of the output layer must be 'Linear' since loss functions,
        takes required activation into account.

        Activation must be in {'Linear', 'Relu'}.
        '''
        super().__init__()
        self.weights = np.random.randn(in_features, out_features)
        self.bias = np.zeros((1, out_features))
        self.activation = activation
        self.type = f'Linear Layer with {activation} activation function.'
    
    def __str__(self):
        return self.type
    
    def forward(self, inputs):
        self.inputs = inputs
        self.linear = inputs @ self.weights + self.bias
        if self.activation.lower() == 'relu':
            return self.linear * (self.linear > 0)
        else:
            return self.linear
        
    def backward(self, grad):
        '''
        grad: Upstream gradient.
        Returns: Down stream gradient.
        '''
        activation_gradient = grad * (self.linear > 0) if self.activation.lower() == 'relu' else grad
        grad_inputs = activation_gradient @ self.weights.T
        grad_weights = self.inputs.T @ activation_gradient
        grad_bias = np.sum(activation_gradient, axis=0, keepdims=True)
        return grad_inputs, grad_weights, grad_bias

    def apply_gradients(self, grad_weights, grad_bias, lr):
        if self.trainable:
            self.weights -= lr * grad_weights
            self.bias -= lr * grad_bias
    
class MeanSqauredError(Layer):
    
    def __init__(self):
        pass
    
    def forward(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets
        return 0.5 * np.mean((inputs - targets) ** 2)
    
    def backward(self):
        return (self.inputs - self.targets) / self.inputs.shape[0]

class BinaryCrossEntropy(Layer):

    def __init__(self):
        pass

    def forward(self, logits, targets):
        logits = np.clip(logits, -500, 500)
        self.logits = logits
        self.inputs = np.where(logits > 0, 1. / (1. + np.exp(-logits)), np.exp(logits) / (1. + np.exp(logits)))
        self.targets = targets
        jitter = 1e-8
        loss_out = -np.mean(targets*np.log(self.inputs+jitter) + 
            (1-targets) * np.log(1 - self.inputs + jitter))
        return loss_out

    def backward(self):
        '''
        Assumes from logits to be true. So it directly calculates the downstream
         gradient of the loss with respect to the logits.
        '''
        grad_out = (self.inputs - self.targets) / self.inputs.shape[0]
        return grad_out
    
class CategoricalCrossEntropy(Layer):

    def __init__(self):
        pass

    def forward(self, logits, targets):
        self.logits = logits
        self.targets = targets
        exps = np.exp(logits- np.max(logits, axis=1, keepdims=True))
        self.inputs = exps / np.sum(exps, axis=1, keepdims=True)
        jitter = 1e-8
        return -np.mean(np.sum(targets * np.log(self.inputs+jitter), axis=1))
    
    def backward(self):
        return (self.inputs - self.targets) / self.inputs.shape[0]