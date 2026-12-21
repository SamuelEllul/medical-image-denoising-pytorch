import torch

x = torch.tensor(2.0, requires_grad=True)

y = 3*x**2 + 2*x

y.backward()

print("Function Value:", y.item())
print("Gradient:", x.grad.item())

y2 = 4*x**2
y2.backward()

print("Accumulated Gradient:", x.grad.item())

x.grad.zero_()

print("Gradient after Reset:", x.grad.item())
y3 = x**3
y3.backward()
print("New Gradient:", x.grad.item())