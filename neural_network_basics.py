import torch
import torch.nn as nn 
import torch.optim as optim
import matplotlib.pyplot as plt

torch.manual_seed(42)

model = nn.Sequential(
    nn.Linear(1,16),
    nn.ReLU(),
    nn.Linear(16,1)
)

optimiser = optim.SGD(model.parameters(), lr=0.01)

print(optimiser)

print(model)

for name, parameter in model.named_parameters():
    print(name, parameter.shape)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Total Trainable Parameters:", total_parameters)

x = torch.tensor([[2.0]])

with torch.no_grad():
    prediction = model(x)

print("Predction", prediction.item())

x_train = torch.linspace(-2, 2, 21).unsqueeze(1)
y_train = x_train ** 2

print("Input Shape:", x_train.shape)
print("Targe Shape:", y_train.shape)

criterion = nn.MSELoss()
predictions = model(x_train)
loss = criterion(predictions, y_train)
print("Initial Training Loss:", loss.item())

for epoch in range(1000):
    # Foward Pass
    predictions = model(x_train)
    loss = criterion(predictions, y_train)

    # Back Propogation
    optimiser.zero_grad()
    loss.backward()

    # Update Parameters
    optimiser.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}: Loss = {loss.item():.6f}")

with torch.no_grad():
    predictions = model(x_train)

plt.scatter(x_train.numpy(), y_train.numpy(), label="Actual Data")
plt.plot(x_train.numpy(), predictions.numpy(), label="Neural network", color="red")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Neural Network Learning y = x²")
plt.legend()
plt.grid(True)
plt.show()

