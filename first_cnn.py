import torch
import torch.nn as nn
import matplotlib.pyplot as plt


torch.manual_seed(42)

# Simulate one greyscale 64 × 64 image
image = torch.rand(1, 1, 64, 64)

# First convolutional layer
conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=8,
    kernel_size=3,
    padding=1
)

conv2 = nn.Conv2d(
    in_channels=8,
    out_channels=1,
    kernel_size=3,
    padding=1
)

output1 = conv1(image)
output2 = conv2(torch.relu(output1))
print("Final output shape:", output2.shape)

print("Negative values before ReLU", (output1<0).sum().item())
activated = torch.relu(output1)
print("Negative values after ReLU", (activated<0).sum().item())

output1 = conv1(image)

model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Conv2d(8, 1, kernel_size=3, padding=1)
)

output = model(image)
print("Model output shape:", output.shape)

total_paramas = sum(p.numel() for p in model.parameters())
print("Total parameters:", total_paramas)

criterion = nn.MSELoss()
loss = criterion(output, image)
print("MSE before training:", loss.item())

optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1, 101):
    # Foward pass
    prediction = model(image)

    # Calculate loss
    loss = criterion(prediction, image)

    # Backpropagation
    optimiser.zero_grad()
    loss.backward()

    # Update weights
    optimiser.step()

    if epoch % 20 == 0:
        print(f"Epoch {epoch}: MSE = {loss.item():.6f}")

        import matplotlib.pyplot as plt

model.eval()

with torch.no_grad():
    reconstructed = model(image)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(image[0, 0].numpy(), cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(reconstructed[0, 0].numpy(), cmap="gray", vmin=0, vmax=1)
axes[1].set_title("CNN Reconstruction")
axes[1].axis("off")

plt.tight_layout()
plt.show()

torch.manual_seed(123)
new_image = torch.rand(1, 1, 64, 64)

model.eval()

with torch.no_grad():
    new_prediction = model(new_image)
    new_loss = criterion(new_prediction, new_image)

print("MSE on unseen image:", new_loss.item())