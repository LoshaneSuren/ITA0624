# Simple ANN for XOR

import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def train_ann():
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([[0],[1],[1],[0]])

    W = np.random.rand(2,1)
    lr = 0.5

    for _ in range(5000):
        output = sigmoid(np.dot(X, W))
        error = y - output
        W += lr * np.dot(X.T, error)

    return X, y, output

X, y, out = train_ann()

for i in range(len(X)):
    print("Input:", X[i], "Target:", y[i], "Output:", out[i])
