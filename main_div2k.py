import os
import glob
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ==========================================
# 1. Dataset for DIV2K (No torchvision dependency!)
# ==========================================
class DIV2KDataset(Dataset):
    def __init__(self, root_dir, patch_size=128, is_train=True):
        self.image_paths = []
        for ext in ['*.png', '*.jpg', '*.bmp']:
            self.image_paths.extend(glob.glob(os.path.join(root_dir, ext)))
        
        if len(self.image_paths) == 0:
            raise ValueError(f"未在 {root_dir} 找到图片，请检查路径！")

        self.patch_size = patch_size
        self.is_train = is_train

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 读取图片并转为灰度图 ('L' mode in PIL)
        img = Image.open(self.image_paths[idx]).convert('L')
        w, h = img.size

        if self.is_train:
            # Random Crop
            if w > self.patch_size and h > self.patch_size:
                left = random.randint(0, w - self.patch_size)
                top = random.randint(0, h - self.patch_size)
                img = img.crop((left, top, left + self.patch_size, top + self.patch_size))
            else:
                img = img.resize((self.patch_size, self.patch_size))

            # Random Flips
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
        else:
            # Center Crop for Validation (512x512)
            crop_size = 512
            if w > crop_size and h > crop_size:
                left = (w - crop_size) // 2
                top = (h - crop_size) // 2
                img = img.crop((left, top, left + crop_size, top + crop_size))
            else:
                img = img.resize((crop_size, crop_size))

        # Convert to numpy and then to Tensor: [1, H, W] in range 0-1
        img_np = np.array(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(img_np).unsqueeze(0)
        return tensor

# ==========================================
# 2. N2N Components (Downsampler, UNet, Loss)
# ==========================================
class NeighborDownsampler:
    def generate_subimages(self, img):
        sub1 = img[:, :, 0::2, 0::2]
        sub2 = img[:, :, 0::2, 1::2]
        return sub1, sub2

class SimpleUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=32):
        super(SimpleUNet, self).__init__()
        self.enc1 = self._block(in_channels, features)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._block(features, features * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = self._block(features * 2, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.dec1 = self._block(features * 2, features)
        self.out = nn.Conv2d(features, out_channels, kernel_size=1)

    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.upconv2(b)
        d2 = torch.cat((e2, d2), dim=1)
        d2 = self.dec2(d2)
        d1 = self.upconv1(d2)
        d1 = torch.cat((e1, d1), dim=1)
        d1 = self.dec1(d1)
        return self.out(d1)

class N2NLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super(N2NLoss, self).__init__()
        self.gamma = gamma
        self.mse = nn.MSELoss()

    def forward(self, denoised_sub1, sub2, denoised_sub2, sub1):
        loss_rec = self.mse(denoised_sub1, sub2) + self.mse(denoised_sub2, sub1)
        noise_sub1 = sub1 - denoised_sub1
        noise_sub2 = sub2 - denoised_sub2
        loss_reg = self.mse(noise_sub1, noise_sub2)
        return loss_rec + self.gamma * loss_reg

# ==========================================
# 3. Main Pipeline
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 路径配置
    train_dir = r"D:\PPT\Neighbor2Neighbor\DIV2K_train_HR"
    valid_dir = r"D:\PPT\Neighbor2Neighbor\DIV2K_valid_HR"
    output_dir = r"./n2n_results"
    os.makedirs(output_dir, exist_ok=True)
    
    batch_size = 16
    epochs = 30
    
    train_dataset = DIV2KDataset(train_dir, patch_size=128, is_train=True)
    val_dataset = DIV2KDataset(valid_dir, is_train=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False) 
    
    model = SimpleUNet(in_channels=1, out_channels=1).to(device)
    criterion = N2NLoss(gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    sampler = NeighborDownsampler()
    
    # --- 训练阶段 ---
    print(f"开始训练，数据集大小: {len(train_dataset)} 张...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for clean_images in train_loader:
            clean_images = clean_images.to(device)
            
            # 盲去噪训练
            rand_sigma = (torch.rand(1).item() * 65.0 + 10.0) / 255.0
            noisy_images = clean_images + torch.randn_like(clean_images) * rand_sigma
            
            optimizer.zero_grad()
            sub1, sub2 = sampler.generate_subimages(noisy_images)
            denoised_sub1 = model(sub1)
            denoised_sub2 = model(sub2)
            loss = criterion(denoised_sub1, sub2, denoised_sub2, sub1)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}], Average Loss: {epoch_loss/len(train_loader):.6f}")

    # --- 测试阶段 ---
    print("\n训练完成！开始生成对比数据和图片...")
    test_sigmas = [15, 25, 50, 75]
    model.eval()
    
    with torch.no_grad():
        for sigma_val in test_sigmas:
            sigma = sigma_val / 255.0
            total_psnr, total_ssim = 0.0, 0.0
            
            for idx, clean_images in enumerate(val_loader):
                clean_images = clean_images.to(device)
                noisy_images = clean_images + torch.randn_like(clean_images) * sigma
                denoised_output = model(noisy_images)
                
                img_clean_np = np.clip(clean_images[0, 0].cpu().numpy(), 0, 1)
                img_noisy_np = np.clip(noisy_images[0, 0].cpu().numpy(), 0, 1)
                img_denoised_np = np.clip(denoised_output[0, 0].cpu().numpy(), 0, 1)
                
                total_psnr += psnr(img_clean_np, img_denoised_np, data_range=1.0)
                total_ssim += ssim(img_clean_np, img_denoised_np, data_range=1.0)
                
                # 手写图片拼接与保存 (替代 torchvision)
                if idx < 2: 
                    # 将 原图、带噪图、去噪图 在宽度方向拼接
                    grid_np = np.concatenate([img_clean_np, img_noisy_np, img_denoised_np], axis=1)
                    grid_np = (grid_np * 255.0).astype(np.uint8)
                    save_path = os.path.join(output_dir, f"Sigma{sigma_val}_Img{idx+1}.png")
                    Image.fromarray(grid_np).save(save_path)

            avg_psnr = total_psnr / len(val_loader)
            avg_ssim = total_ssim / len(val_loader)
            print(f"--- 噪声水平 Sigma = {sigma_val} ---")
            print(f"Average PSNR: {avg_psnr:.2f} dB")
            print(f"Average SSIM: {avg_ssim:.4f}")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()