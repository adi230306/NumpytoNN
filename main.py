import numpy as np

# Define network structure -> 1 hidden layer only
input_size = 2     # No. of input neurons
hidden_size = 3    # No. of hidden layer neurons
output_size = 1    # No. of output neurons

# Initialise weights and biases
def initialise_parameters(input_size, hidden_size, output_size):
    np.random.seed(1)
    weights = {
        'W1': np.random.randn(hidden_size, input_size) * 0.01,
        'b1': np.zeros((hidden_size, 1)),
        'W2': np.random.randn(output_size, hidden_size) * 0.01,
        'b2': np.zeros((output_size, 1))
    }
    return weights

weights = initialise_parameters(input_size, hidden_size, output_size)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

def forward_propagation(X, weights):
    W1, b1 = weights['W1'], weights['b1']
    W2, b2 = weights['W2'], weights['b2']

    #Forward pass
    Z1 = np.dot(W1, X) + b1
    A1 = relu(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    #store values for backpropagation
    cache = (Z1, A1, W1, b1, Z2, A2, W2, b2)

    return A2, cache

def compute_loss(Y, A2):
    m = Y.shape[1]
    return (-1/m * np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2)))

def backward_propagation(X, Y, cache):
    (Z1, A1, W1, b1, Z2, A2, W2, b2) = cache
    m = X.shape[1]

    # Backward pass
    dZ2 = A2 - Y
    dW2 = 1/m * np.dot(dZ2, A1.T)
    db2 = 1/m * np.sum(dZ2, axis=1, keepdims=True)

    dA1 = np.dot(W2.T, dZ2)
    dZ1 = dA1 * (A1 > 0)
    dW1 = 1/m * np.dot(dZ1, X.T)
    db1 = 1/m * np.sum(dZ1, axis=1, keepdims=True)

    gradients = {
        'dW1': dW1,
        'db1': db1,
        'dW2': dW2,
        'db2': db2
    }

    return gradients

def update_parameters(weights, gradients, learning_rate):
    weights['W1'] -= learning_rate * gradients['dW1']
    weights['b1'] -= learning_rate * gradients['db1']
    weights['W2'] -= learning_rate * gradients['dW2']
    weights['b2'] -= learning_rate * gradients['db2']
    
    return weights

def train(X, Y, input_size, hidden_size, output_size, epochs, learning_rate):
    weights = initialise_parameters(input_size, hidden_size, output_size)

    for i in range(epochs + 1):
        A2, cache = forward_propagation(X, weights)

        loss = compute_loss(Y, A2)

        gradients = backward_propagation(X, Y, cache)

        weights = update_parameters(weights, gradients, learning_rate)

        if i % 1000 == 0:
            print(f'Epoch {i}: Loss = {loss}')
        
    return weights

X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
Y = np.array([[0, 1, 1, 0]])

trained_weights = train(X, Y, input_size, hidden_size, output_size, epochs=100000, learning_rate=0.01)

def predict(X, weights):
    A2, _ = forward_propagation(X, weights)
    predictions = A2 > 0.5
    return predictions

predictions = predict(X, trained_weights)
print(f'Predictions: {predictions}')