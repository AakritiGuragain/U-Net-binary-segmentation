import os
import json
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

def generate_masks(coco_dir, split_name):
    split_dir = os.path.join(coco_dir, split_name)
    annotation_file = os.path.join(split_dir, "_annotations.coco.json")
    mask_dir = os.path.join(split_dir, "masks")
    
    if not os.path.exists(annotation_file):
        print(f"Annotation file not found: {annotation_file}")
        return
        
    os.makedirs(mask_dir, exist_ok=True)
    
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()
    
    print(f"Processing {len(img_ids)} images in {split_name} split...")
    for img_id in tqdm(img_ids):
        img_info = coco.loadImgs(img_id)[0]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        # Create an empty mask
        mask = np.zeros((img_info['height'], img_info['width']), dtype=np.uint8)
        
        # Merge all annotations into a single binary mask
        for ann in anns:
            if not ann.get('segmentation', []):
                # Fallback to bbox
                x, y, w, h = map(int, ann['bbox'])
                mask[y:y+h, x:x+w] = 1
            else:
                class_mask = coco.annToMask(ann)
                mask = np.maximum(mask, class_mask)
            
        # Foreground is 255, background is 0
        mask = mask * 255
        
        mask_filename = os.path.splitext(img_info['file_name'])[0] + "_mask.png"
        mask_path = os.path.join(mask_dir, mask_filename)
        Image.fromarray(mask).save(mask_path)

def main():
    coco_dir = "/Users/aakritiguragain/Desktop/U-net/shape detection.v1i.coco"
    splits = ["train", "valid", "test"]
    
    for split in splits:
        generate_masks(coco_dir, split)

if __name__ == "__main__":
    main()
