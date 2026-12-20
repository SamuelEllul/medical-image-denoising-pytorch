import torch
import matplotlib.pyplot as plt

image = torch.tensor([
    [10.0, 20.0, 30.0],
    [40.0, 50.0, 60.0],
    [70.0, 80.0, 90.0]
])

plt.imshow(image, cmap="")
