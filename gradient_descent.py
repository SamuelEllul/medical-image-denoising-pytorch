import torch
import matplotlib.pyplot as plt
w = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.1
loss_history = []


for epoch in range(10):
    loss = (w - 5)**2
    loss_history.append(loss.item())
    w.grad = None
    loss.backward()
    print(f"Gradient: {w.grad.item():.4f}")
    with torch.no_grad():
     w -= learning_rate*w.grad
    print(f"Epoch {epoch + 1}: Weight = {w.item():.4f}, Loss = {loss.item():.4f}")

plt.plot(range(1,11), loss_history, marker="o")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Gradient Descent Convergence")
plt.grid(True)
plt.show()