import torch
import torch.nn as nn
import matplotlib.pyplot as plt

image = torch.zeros((1, 1, 5, 5))

image[0, 0, 2, 2] = 9.0

conv = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,
    padding=1,
    stride=1,
    bias=False
)

edge_kernel = torch.tensor([
    [-1., -1., -1.],
    [-1.,  8., -1.],
    [-1., -1., -1.]
])

with torch.no_grad():
    conv.weight.copy_(edge_kernel.reshape(1, 1, 3, 3))

output = conv(image)

print("Input shape:", image.shape)
print("Kernel shape:", conv.weight.shape)
print("Output shape:", output.shape)
print("Filtered image:")
print(output[0,0].detach())

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(image[0, 0].numpy(), cmap="gray")
axes[0].set_title("Original Image")

axes[1].imshow(
    output[0, 0].detach().numpy(),
    cmap="gray"
)
axes[1].set_title("Edge Detection")

plt.tight_layout()
plt.show()

torch.manual_seed(42)

learnable_conv = nn.Conv2d(
    in_channels=1,
    out_channels=2,
    kernel_size=3,
    padding=1
)

print("Weight shape:", learnable_conv.weight.shape)
print("Requires gradient:", learnable_conv.weight.requires_grad)

feature_maps = learnable_conv(image)

print("Feature map shape:", feature_maps.shape)

print("First feature map:")
print(feature_maps[0, 0].detach())

print("Second feature map:")
print(feature_maps[0, 1].detach())

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(
    feature_maps[0, 0].detach().numpy(),
    cmap="gray"
)
axes[0].set_title("Feature Map 1")

axes[1].imshow(
    feature_maps[0, 1].detach().numpy(),
    cmap="gray"
)
axes[1].set_title("Feature Map 2")

plt.tight_layout()
plt.show()

total_parameters = sum(p.numel() for p in learnable_conv.parameters())
print("Trainable Parameters:", total_parameters)

# Create a target image
target = torch.zeros_like(feature_maps)

# Calculate loss
criterion = nn.MSELoss()
loss = criterion(feature_maps, target)

# Calculate gradients
loss.backward()

print("Loss:", loss.item())
print("Kernel gradients:")
print(learnable_conv.weight.grad)

optimiser = torch.optim.SGD(
    learnable_conv.parameters(),
    lr=0.01
)

optimiser.step()

with torch.no_grad():
    new_feature_maps = learnable_conv(image)
    new_loss = criterion(new_feature_maps, target)

print("Loss Before:", loss.item())
print("Loss After:", new_loss.item())