import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Set device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Autoencoder model definition
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: compresses 28x28 image into a 32-dimensional code
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),  # Bottleneck layer (code)
            nn.ReLU()
        )
        # Decoder: reconstructs the image from the code
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),
            nn.Sigmoid(),        # Output in range [0, 1]
            nn.Unflatten(1, (1, 28, 28))
        )
    def forward(self, x):
        code = self.encoder(x)
        reconstructed = self.decoder(code)
        return reconstructed

# Classifier that uses only the encoder part + classification layers
class EncoderOnly(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 10)  # Output logits for 10 MNIST classes
        )
    def forward(self, x):
        code = self.encoder(x)
        logits = self.classifier(code)
        return logits

# Function to add random Gaussian noise to images
def add_noise(images, noise_factor=0.3):
    noisy_imgs = images + noise_factor * torch.randn_like(images)
    return torch.clamp(noisy_imgs, 0., 1.)

# Load MNIST dataset
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

# Prepare data loaders
batch_size = 128
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Train denoising autoencoder (section A)
autoencoder = Autoencoder().to(device)
criterion_ae = nn.MSELoss()
optimizer_ae = optim.Adam(autoencoder.parameters(), lr=1e-3)
epochs_ae = 15

print("Training denoising autoencoder...")
for epoch in range(epochs_ae):
    autoencoder.train()
    total_loss = 0
    for imgs, _ in train_loader:
        imgs = imgs.to(device)
        noisy_imgs = add_noise(imgs)
        optimizer_ae.zero_grad()
        outputs = autoencoder(noisy_imgs)
        loss = criterion_ae(outputs, imgs)
        loss.backward()
        optimizer_ae.step()
        total_loss += loss.item() * imgs.size(0)
    print(f"Epoch {epoch+1}/{epochs_ae}, Loss: {total_loss/len(train_loader.dataset):.6f}")

# Initialize classifier model using the encoder from autoencoder
encoder_only = EncoderOnly(autoencoder.encoder).to(device)
criterion_cls = nn.CrossEntropyLoss()
optimizer_cls = optim.Adam(encoder_only.parameters(), lr=1e-3)
epochs_cls = 10

print("\nTraining encoder + classifier for digit recognition...")
for epoch in range(epochs_cls):
    encoder_only.train()
    total_loss = 0
    correct = 0
    total = 0
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        imgs_flat = imgs.view(imgs.size(0), -1)  # Flatten images for encoder input
        optimizer_cls.zero_grad()
        logits = encoder_only(imgs_flat)
        loss = criterion_cls(logits, labels)
        loss.backward()
        optimizer_cls.step()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    acc = correct / total
    print(f"Epoch {epoch+1}/{epochs_cls}, Loss: {total_loss/total:.6f}, Accuracy: {acc:.4f}")

# Generate images from random latent codes
autoencoder.eval()
with torch.no_grad():
    random_codes = torch.randn(16, 32).to(device)
    generated_imgs = autoencoder.decoder(random_codes).cpu()

# Function to display a list of images
def show_images(images, title):
    fig, axes = plt.subplots(1, len(images), figsize=(15, 3))
    for img, ax in zip(images, axes):
        ax.imshow(img.squeeze(), cmap='gray')
        ax.axis('off')
    plt.suptitle(title)
    plt.show()

show_images(generated_imgs, "Generated Images from Random Codes (Middle Layer)")

#  Display original, noisy, and reconstructed images (section A)
autoencoder.eval()
with torch.no_grad():
    sample_imgs, _ = next(iter(test_loader))
    sample_imgs = sample_imgs[:8].to(device)
    noisy_sample = add_noise(sample_imgs)
    recon_sample = autoencoder(noisy_sample)

show_images(sample_imgs.cpu(), "Original Images")
show_images(noisy_sample.cpu(), "Noisy Images")
show_images(recon_sample.cpu(), "Reconstructed Images")
