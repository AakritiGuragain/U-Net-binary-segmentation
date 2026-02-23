import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from dataset import ShapeDataset
from unet import UNet

def compute_iou(preds, labels):
    # preds: (B, 1, H, W) probabilities or logits
    # labels: (B, 1, H, W) binary masks
    preds = (torch.sigmoid(preds) > 0.5).float()
    intersection = (preds * labels).sum()
    union = preds.sum() + labels.sum() - intersection
    if union == 0:
        return 1.0 # If both are empty
    return intersection / union

def compute_dice(preds, labels):
    preds = (torch.sigmoid(preds) > 0.5).float()
    intersection = (preds * labels).sum()
    return (2. * intersection) / (preds.sum() + labels.sum() + 1e-8)

def evaluate_unet(batch_size=4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    coco_dir = "/Users/aakritiguragain/Desktop/U-net/shape detection.v1i.coco"
    
    test_dataset = ShapeDataset(coco_dir, "test")
    if len(test_dataset) == 0:
        print("Test dataset is empty or masks not generated.")
        return
        
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load("unet_model.pth", map_location=device, weights_only=True))
    model.eval()
    
    total_iou = 0.0
    total_dice = 0.0
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            
            iou = compute_iou(outputs, masks)
            dice = compute_dice(outputs, masks)
            
            total_iou += iou.item() * images.size(0)
            total_dice += dice.item() * images.size(0)
            
            # Visualize the first batch
            if i == 0:
                plot_predictions(images, masks, outputs)
                
    avg_iou = total_iou / len(test_loader.dataset)
    avg_dice = total_dice / len(test_loader.dataset)
    
    print(f"Test IoU: {avg_iou:.4f}")
    print(f"Test Dice Score: {avg_dice:.4f}")

def plot_predictions(images, masks, outputs, num_samples=4):
    num_samples = min(num_samples, images.size(0))
    fig, axes = plt.subplots(num_samples, 3, figsize=(10, num_samples * 3))
    
    preds = (torch.sigmoid(outputs) > 0.5).float()
    
    for i in range(num_samples):
        # Image
        img = images[i].cpu().permute(1, 2, 0).numpy()
        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis('off')
        
        # Ground Truth Mask
        mask = masks[i].cpu().squeeze().numpy()
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title("Ground Truth Mask")
        axes[i, 1].axis('off')
        
        # Prediction
        pred = preds[i].cpu().squeeze().numpy()
        axes[i, 2].imshow(pred, cmap='gray')
        axes[i, 2].set_title("Predicted Mask")
        axes[i, 2].axis('off')
        
    plt.tight_layout()
    plt.savefig("predictions.png")
    print("Saved prediction visualization to predictions.png")

if __name__ == "__main__":
    evaluate_unet()
