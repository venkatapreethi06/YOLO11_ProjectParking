import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path


class ResidualBlock(nn.Module):
    """Residual block for better feature learning"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class LightweightWeatherGAN(nn.Module):
    """
    Lightweight GAN for weather enhancement
    Specifically designed for parking lot images
    """

    def __init__(self, in_channels=3, out_channels=3, features=32):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(),
            ResidualBlock(features),
            nn.Conv2d(features, features * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            ResidualBlock(features * 2),
            nn.Conv2d(features * 2, features * 4, 3, stride=2, padding=1),
            nn.ReLU(),
            ResidualBlock(features * 4)
        )

        # Decoder with skip connections
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(features * 4, features * 2, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            ResidualBlock(features * 2),
            nn.ConvTranspose2d(features * 2, features, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            ResidualBlock(features),
            nn.Conv2d(features, out_channels, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        features = self.encoder(x)
        enhanced = self.decoder(features)
        return enhanced + x  # Residual connection


class WeatherEnhancer:
    """
    Weather enhancement using traditional methods + optional GAN
    """

    def __init__(self, use_gan=False, gan_path=None):
        self.use_gan = use_gan

        if use_gan and gan_path and Path(gan_path).exists():
            self.gan = LightweightWeatherGAN()
            self.gan.load_state_dict(torch.load(gan_path, map_location='cpu'))
            self.gan.eval()
            print(f"✅ Loaded GAN from {gan_path}")
        elif use_gan:
            print("⚠️ No GAN weights found. Using traditional enhancement only.")
            self.use_gan = False

    def enhance_traditional(self, image):
        """
        Traditional image enhancement for poor weather
        Uses CLAHE and denoising
        """
        # Convert to LAB color space for better enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)

        # Merge back
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        # Denoise
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)

        # Increase contrast and brightness for poor weather
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.2, beta=15)

        return enhanced

    def enhance_gan(self, image):
        """
        GAN-based enhancement
        """
        # Convert to tensor
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(image_rgb).float() / 127.5 - 1.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

        # Enhance
        with torch.no_grad():
            enhanced_tensor = self.gan(img_tensor)

        # Convert back
        enhanced = enhanced_tensor.squeeze().permute(1, 2, 0).numpy()
        enhanced = ((enhanced + 1) * 127.5).astype(np.uint8)
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)

        return enhanced

    def enhance(self, image, weather):
        """
        Main enhancement function
        """
        if weather == 'clear':
            return image

        # Always apply traditional enhancement first
        enhanced = self.enhance_traditional(image)

        # Apply GAN if available and weather is challenging
        if self.use_gan and weather in ['rainy', 'foggy', 'night', 'cloudy']:
            try:
                enhanced = self.enhance_gan(enhanced)
            except Exception as e:
                print(f"GAN enhancement failed: {e}")

        return enhanced


# Create a simple pre-trained GAN for demo
def create_demo_gan():
    """Create a GAN with random weights for demonstration"""
    print("📦 Creating lightweight GAN for demo...")
    gan = LightweightWeatherGAN()

    # Save random weights (for structure)
    torch.save(gan.state_dict(), "weather_gan_demo.pth")
    print("✅ Demo GAN saved to: weather_gan_demo.pth")

    return gan


if __name__ == "__main__":
    create_demo_gan()