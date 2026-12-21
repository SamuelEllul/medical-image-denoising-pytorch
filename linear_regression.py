import torch
import matplotlib.pyplot as plt

# Training data
x = torch.tensor([0., 1., 2., 3., 4.])
y = torch.tensor([1., 3., 5., 7., 9.])

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.01

for iteration in range(1000):
    # Forward pass
    y_pred = w * x + b

    # Calculate loss
    loss = torch.mean((y_pred - y)**2)

    # Clear previous gradients
    w.grad = None
    b.grad = None

    # Backward pass
    loss.backward()

    # Update parameters
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    if (iteration + 1) % 100 == 0:
        print(f"Iteration {iteration + 1}: Loss = {loss.item():.6f}")

print("Final weight:", w.item())
print("Final bias:", b.item())

with torch.no_grad():
    predictions = w * x + b

plt.scatter(x.numpy(), y.numpy(), label="Actual Data")
plt.plot(x.numpy(), y.numpy(), label="Model Prediction")

plt.xlabel("Input (x)")
plt.ylabel("Input (y)")
plt.title("Linear Regression using PyTorch")
plt.legend()
plt.grid(True)
plt.show()

x_new = torch.tensor(10.0)

with torch.no_grad():
    prediction = w * x_new + b

print("Prediction:", prediction.item())