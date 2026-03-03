import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
import os

# Определяем ту же архитектуру модели (должна совпадать с training.py)
class CatsDogsCNN(nn.Module):
    def __init__(self):
        super(CatsDogsCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (150 // 8) * (150 // 8), 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

def load_model(model_path, device):
    model = CatsDogsCNN()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_image(model, image_path, device):
    transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        probability = torch.sigmoid(output).item()
    return probability

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Использование: python predict.py <путь_к_изображению>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Файл {image_path} не найден.")
        sys.exit(1)

    model_path = "cats_dogs_model.pth"
    if not os.path.exists(model_path):
        print(f"Модель {model_path} не найдена. Сначала выполните обучение.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    prob = predict_image(model, image_path, device)

    if prob > 0.5:
        print(f"Это собака (уверенность: {prob:.2f})")
    else:
        print(f"Это кот (уверенность: {1-prob:.2f})")