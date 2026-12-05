
import time
import torch
from pathlib import Path
from PIL import Image, ImageOps

from torchvision.models import densenet121
from torchvision.transforms.functional import to_tensor, normalize

torch.set_num_threads(2)

DATA_DIR = Path(r"E:\Glaucoma_Local\datasets\ACRIMA\Database\Images")
files = sorted(DATA_DIR.glob("*.jpg"))[:6]

if len(files) < 6:
    raise RuntimeError("Not enough images found.")

model = densenet121(weights=None)
model.classifier = torch.nn.Linear(1024, 2)
model.train()

optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = torch.nn.CrossEntropyLoss()

times = []

print("Starting real-image DenseNet121 training test...")

for i in range(3):
    batch = files[i * 2:i * 2 + 2]

    images = []
    labels = []

    for file in batch:
        image = ImageOps.pad(
            Image.open(file).convert("RGB"),
            (224, 224)
        )

        tensor = to_tensor(image)
        tensor = normalize(
            tensor,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )

        images.append(tensor)
        labels.append(1 if "_g_" in file.name else 0)

    x = torch.stack(images)
    y = torch.tensor(labels, dtype=torch.long)

    start = time.time()

    optimizer.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()

    elapsed = time.time() - start
    times.append(elapsed)

    print(
        f"Step {i+1}: {elapsed:.2f} seconds | "
        f"Loss: {loss.item():.4f}"
    )

average = sum(times) / len(times)

print("\nAverage step time:", round(average, 2), "seconds")
print(
    "Estimated epoch time:",
    round(average * 563 / 60, 1),
    "minutes"
)
print("Test completed. No model was saved.")
