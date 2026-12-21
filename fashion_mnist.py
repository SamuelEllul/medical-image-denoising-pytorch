import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

print("Test images:", len(test_data))

print("Training images:", len(train_data))

image, label = train_data[0]

print("Image shape:", image.shape)
print("Image label:", label)
print("Minimum intensity:", image.min().item())
print("Maximum intensity:", image.max().item())

plt.imshow(image.squeeze(0), cmap="gray")
plt.title(f"FashionMNIST — Label: {label}")
plt.axis("off")
plt.show()

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("Number of batches:", len(train_loader))

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

print(model)

with torch.no_grad():
    outputs = model(images)

print("Output shape:", outputs.shape)
print("First image class scores:", outputs[0])

predicted_classes = outputs.argmax(dim=1)

print("First predicted class:", predicted_classes[0].item())
print("First actual class:", labels[0].item())

criterion = nn.CrossEntropyLoss()

logits = model(images)
loss = criterion(logits, labels)

print("Initial classification loss:", loss.item())

optimiser = torch.optim.Adam(model.parameters(), lr=0.001)

model.train()

total_loss = 0

for images, labels in train_loader:

    # Forward pass
    logits = model(images)
    loss = criterion(logits, labels)

    # Backpropagation
    optimiser.zero_grad()
    loss.backward()

    # Update parameters
    optimiser.step()

    total_loss += loss.item() * images.size(0)

average_loss = total_loss / len(train_data)

print("Average training loss:", average_loss)

model.eval()

correct = 0

with torch.no_grad():
    for images, labels in train_loader:
        logits = model(images)
        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()

accuracy = 100 * correct / len(train_data)

print(f"Training accuracy: {accuracy:.2f}%")

model.eval()

test_correct = 0

with torch.no_grad():
    for images, labels in test_loader:
        logits = model(images)
        predictions = logits.argmax(dim=1)

        test_correct += (predictions == labels).sum().item()

test_accuracy = 100 * test_correct / len(test_data)

print(f"Test accuracy: {test_accuracy:.2f}%")