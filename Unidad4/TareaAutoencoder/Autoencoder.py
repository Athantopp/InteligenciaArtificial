# -*- coding: utf-8 -*-
"""
Autoencoder Convolucional para MNIST
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# 1. Configuración del dispositivo y hiperparámetros
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 5
learning_rate = 1e-3


# 2. Carga y preprocesamiento de datos (MNIST)
transform = transforms.Compose([
    transforms.ToTensor()  # Convierte las imágenes a rango [0, 1]
])

train_dataset = datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=10, shuffle=False)


# 3. Arquitectura del Autoencoder Convolucional
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # --- ENCODER ---
        # Entrada: [B, 1, 28, 28]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),   # [B, 16, 14, 14]
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # [B, 32, 7, 7]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=7)                        # [B, 64, 1, 1] (Espacio Latente)
        )

        # --- DECODER ---
        # Entrada: [B, 64, 1, 1]
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=7),              # [B, 32, 7, 7]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 16, 14, 14]
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # [B, 1, 28, 28]
            nn.Sigmoid()  # Salida entre 0 y 1
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


model = ConvAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)


if __name__ == "__main__":
    print(f"Usando dispositivo: {device}")

    # 4. Bucle de entrenamiento
    print("Iniciando entrenamiento del Autoencoder Convolucional...")
    for epoch in range(epochs):
        running_loss = 0.0
        for data in train_loader:
            img, _ = data  # No necesitamos las etiquetas
            img = img.to(device)

            # Forward pass
            output = model(img)
            loss = criterion(output, img)

            # Backward pass y optimización
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * img.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Época [{epoch+1}/{epochs}], Pérdida (MSE): {epoch_loss:.4f}")

    print("¡Entrenamiento finalizado con éxito!")

    # 5. Guardar el modelo
    torch.save(model.state_dict(), "autoencoder_mnist.pth")
    print("Modelo guardado en autoencoder_mnist.pth")

    # 6. Visualizar originales vs reconstruidas
    model.eval()
    img, _ = next(iter(test_loader))
    with torch.no_grad():
        recon = model(img.to(device)).cpu()

    fig, axes = plt.subplots(2, 10, figsize=(15, 3.5))
    for i in range(10):
        axes[0, i].imshow(img[i].squeeze(), cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(recon[i].squeeze(), cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_title("Originales", loc="left")
    axes[1, 0].set_title("Reconstruidas", loc="left")
    plt.tight_layout()
    plt.savefig("reconstrucciones_mnist.png", dpi=150)
    print("Imagen guardada en reconstrucciones_mnist.png")
    plt.show()