import torch
import math
import matplotlib.pyplot as plt

image = torch.tensor([
    [10.0, 20.0, 30.0],
    [40.0, 50.0, 60.0],
    [70.0, 80.0, 90.0]
])

plt.imshow(image, cmap="gray", vmin=0, vmax=90)
plt.colorbar(label="Pixel Intensity")
plt.title("PyTorch Image")
print("Maximum pixel intensity:", image.max().item())
plt.show()

gradient_image = torch.linspace(0, 1, 64).repeat(64,1)
print("Image Shape", gradient_image.shape)
plt.figure
plt.imshow(gradient_image, cmap="gray", vmin=0, vmax=1)
plt.title("64 x 64 Gradient Image")
plt.colorbar()
plt.show()

torch.manual_seed(42)
noise = torch.randn(64, 64) * 0.2
noisy_gradient = gradient_image + noise

plt.figure()
plt.imshow(noisy_gradient, cmap="gray", vmin=0, vmax=1)
plt.title("Gradient with Gaussian Noise")
plt.colorbar()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10,4))

axes[0].imshow(gradient_image, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Clean Image")

axes[1].imshow(noisy_gradient, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Noisy Image")

plt.tight_layout()
plt.show()

mse = torch.mean((gradient_image  - noisy_gradient) ** 2)
print("Mean Squared Error:", mse.item())

noisy_mse = 0.04
denoised_mse = 0.01

mse_reduction = ((noisy_mse - denoised_mse)/noisy_mse) * 100
print("MSE Reduction:", mse_reduction)

psnr = 10 * math.log10(1.0 / mse.item())
print("PSNR:", psnr, "dB")