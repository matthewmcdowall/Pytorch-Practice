'''
Gradient Descent is an optimization algorithm 
used to minimize the error of a machine learning model by updating parameters 
in the direction of decreasing loss.  

it can: 

Minimizes the loss or error of a model
Updates parameters step by step using gradients
Helps models like neural networks and regression learn optimal weights


# Gradient Descent Update Rule (pseudocode)

initialize w, b          # weights and bias
set alpha                # learning rate

repeat until convergence (or for N epochs):
    # 1. Forward pass: compute predictions
    y_pred = model(x, w, b)

    # 2. Compute loss
    L = loss_function(y_pred, y_true)

    # 3. Compute gradients of loss w.r.t. parameters
    dL_dw = gradient of L with respect to w
    dL_db = gradient of L with respect to b

    # 4. Update parameters (move opposite to gradient)
    w = w - alpha * dL_dw
    b = b - alpha * dL_db

return w, b

'''


import numpy as np
import matplotlib.pyplot as plt
np.random.seed(0)

n = 200
X = np.linspace(-3, 3, n).reshape(-1, 1)
y = 2 * X.ravel() - 0.3 + 0.7 * np.random.randn(n)

w, b = 0.0, 0.0
lr = 0.05
epochs = 200
losses = []


#Algorithm... 
for _ in range(epochs):
    preds = w * X.ravel() + b
    err = preds - y
    loss = (err**2).mean() / 2
    losses.append(loss)
    dw = (X.ravel() * err).mean()
    db = err.mean()
    w -= lr * dw
    b -= lr * db

plt.figure()
plt.plot(losses, color="green")
plt.title("Linear Regression — Loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

plt.figure()
plt.scatter(X, y, color="lightgreen")
idx = np.argsort(X.ravel())
plt.plot(X[idx], (w * X + b)[idx], color="green", linewidth=2)
plt.title("Linear Regression — Fitted Line")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()
