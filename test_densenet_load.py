
import torch
from torchvision.models import densenet121, DenseNet121_Weights
import time

torch.set_num_threads(2)

print("Loading pretrained DenseNet121...")

model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)

# تغییر لایه خروجی برای طبقه‌بندی دودویی
model.classifier = torch.nn.Linear(1024, 2)

model.eval()

print("Model loaded successfully.")
print("Architecture: DenseNet121")
print("Output classes: 2")
print("Device: CPU")
print("Parameters:", sum(p.numel() for p in model.parameters()))

# تست اجرای مدل با ورودی آزمایشی
x = torch.randn(1, 3, 224, 224)

start = time.time()

with torch.no_grad():
    output = model(x)

print("Output shape:", tuple(output.shape))
print("Inference time:", round(time.time() - start, 2), "seconds")
print("\nDENSENET121 TEST PASSED")
