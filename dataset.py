import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import numpy as np

class ShapeDataset(Dataset):
    def __init__(self, coco_dir, split_name, image_size=(256, 256)):
        self.split_dir = os.path.join(coco_dir, split_name)
        self.mask_dir = os.path.join(self.split_dir, "masks")
        self.image_size = image_size
        
        # All valid mask files
        if not os.path.exists(self.mask_dir):
            self.images = []
            return
            
        self.masks = [f for f in os.listdir(self.mask_dir) if f.endswith("_mask.png")]
        
    def __len__(self):
        return len(self.masks)
        
    def __getitem__(self, idx):
        mask_filename = self.masks[idx]
        # original image filename without _mask.png
        img_filename = mask_filename.replace("_mask.png", ".jpg")
        
        img_path = os.path.join(self.split_dir, img_filename)
        mask_path = os.path.join(self.mask_dir, mask_filename)
        
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        
        # Resize
        image = image.resize(self.image_size)
        mask = mask.resize(self.image_size, resample=Image.NEAREST)
        
        # Convert to tensor
        image = TF.to_tensor(image)
        mask = torch.from_numpy(np.array(mask, dtype=np.float32)) / 255.0
        mask = mask.unsqueeze(0) # (1, H, W)
        
        return image, mask
