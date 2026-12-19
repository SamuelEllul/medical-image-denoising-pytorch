import torch

image = torch.tensor([
    [10.0, 20.0, 30.0],
    [40.0, 50.0, 60.0],
    [70.0, 80.0, 90.0]
])

print(image)
print("Shape:", image.shape)
print("Dimensions:", image.ndim)
print("Elements: ", image.numel())
print("Pixel value:", image[1,2].item())
print("Mean pixel intensity:", image.mean().item())
normalised_image = image / 255
print("Normalised image:", normalised_image)
max_normalised = image / image.max()
print("Maximum-normalised image:", max_normalised)
print("Minimum pixel intensity:", image.min().item())

brighter_image = image + 20
print(brighter_image)
print("Original:", image[0,0].item())
print("Brighter:", brighter_image[0,0].item())
doubled_image = image * 2
print(doubled_image)

difference = brighter_image - image
torch.manual_seed(42)
noise = torch.randn(3, 3)
print(noise)

noisy_image = image + noise
print("Noisy image:", noisy_image)
recovered_noise = noisy_image - image
print(recovered_noise)

torch.manual_seed(42)
noise1 = torch.randn(3, 3)

torch.manual_seed(42)
noise2 = torch.randn(3, 3)

print(torch.equal(noise1, noise2))