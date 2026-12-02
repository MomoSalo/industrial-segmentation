# Dataset loader
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import os

class IndustrialSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(img_dir))
        self.masks = sorted(os.listdir(mask_dir))
        self.transform = T.Compose([
            T.Resize((128, 128)),
            T.ToTensor(),
        ])
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.images[idx])).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, self.masks[idx])).convert("L")
        img = self.transform(img)
        mask = self.transform(mask)
        return img, mask

