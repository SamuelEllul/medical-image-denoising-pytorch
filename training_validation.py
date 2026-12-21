import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# Make the split reproducible
torch.manual_seed(42)

model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

criterion = nn.MSELoss()
optimiser = optim.Adam(model.parameters(), lr=0.01)

# Generate our dataset
x = torch.linspace(-2, 2, 100).unsqueeze(1)
y = x ** 2

# Randomly shuffle the indices
indices = torch.randperm(100)

# Divide the dataset
train_idx = indices[:70]
val_idx = indices[70:85]
test_idx = indices[85:]

x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]
x_test, y_test = x[test_idx], y[test_idx]

print("Training samples:", len(x_train))
print("Validation samples:", len(x_val))
print("Test samples:", len(x_test))

train_losses = []
val_losses = []

for epoch in range(100):
    model.train()

    # Foward Pass
    predictions = model(x_train)
    loss = criterion(predictions, y_train)

    # Backpropogation
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()

    # Evaluating after updating the parameters
    model.eval()
    with torch.no_grad():
        train_loss = criterion(model(x_train), y_train)
        val_loss = criterion(model(x_val), y_val)

    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}: Training loss = {loss.item():.6f}")

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

model.eval()

with torch.no_grad():
    test_predictions = model(x_test)
    test_loss = criterion(test_predictions, y_test)

print("Final test MSE:", test_loss.item())
                                    