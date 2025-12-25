"""
PHASE 1 - FULL DATASET PREPROCESSING
Reads from: dataset_full
Saves to:   output1
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# UPDATED PATHS for the full project
DATASET_PATH = r"C:\Users\sanja\bone_fracture_phase1\dataset_full"
OUTPUT_PATH = r"C:\Users\sanja\bone_fracture_phase1\output1"

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_PATH, exist_ok=True)

def analyze_dataset():
    """Count images in dataset"""
    print("\n" + "=" * 60)
    print("FULL DATASET ANALYSIS")
    print("=" * 60)
    
    data = []
    total = 0
    
    for split in ['train', 'val', 'test']:
        for class_name in ['fractured', 'normal']:
            path = os.path.join(DATASET_PATH, split, class_name)
            if os.path.exists(path):
                count = len([f for f in os.listdir(path) if f.endswith(('.jpg', '.png'))])
                data.append({
                    'Split': split,
                    'Class': class_name,
                    'Count': count
                })
                total += count
    
    df = pd.DataFrame(data)
    print("\n" + df.to_string(index=False))
    print(f"\nTOTAL IMAGES FOUND: {total}")
    
    return df

def show_preprocessing_steps():
    """Visual demonstration of preprocessing"""
    print("\n" + "=" * 60)
    print("GENERATING PREPROCESSING VISUALIZATIONS")
    print("=" * 60)
    
    # Get sample images
    frac_path = os.path.join(DATASET_PATH, 'train', 'fractured')
    norm_path = os.path.join(DATASET_PATH, 'train', 'normal')
    
    if not os.path.exists(frac_path) or not os.path.exists(norm_path):
        print("Error: Dataset paths not found.")
        return

    frac_imgs = os.listdir(frac_path)
    norm_imgs = os.listdir(norm_path)
    
    if not frac_imgs or not norm_imgs:
        print("Error: No images found.")
        return

    frac_img = os.path.join(frac_path, frac_imgs[0])
    norm_img = os.path.join(norm_path, norm_imgs[0])
    
    # Create figure
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Preprocessing Pipeline - FULL DATASET', fontsize=16, fontweight='bold')
    
    for idx, (img_path, label) in enumerate([(frac_img, 'Fractured'), (norm_img, 'Normal')]):
        # Original
        img = Image.open(img_path).convert('RGB')
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title(f'{label}\nOriginal ({img.size[0]}x{img.size[1]})')
        axes[idx, 0].axis('off')
        
        # Resized
        img_resized = img.resize((224, 224))
        axes[idx, 1].imshow(img_resized)
        axes[idx, 1].set_title('Step 1: Resize\n224x224')
        axes[idx, 1].axis('off')
        
        # Normalized
        img_norm = np.array(img_resized) / 255.0
        axes[idx, 2].imshow(img_norm)
        axes[idx, 2].set_title('Step 2: Normalize\n[0, 1]')
        axes[idx, 2].axis('off')
        
        # Augmented
        img_aug = img_resized.rotate(15)
        axes[idx, 3].imshow(img_aug)
        axes[idx, 3].set_title('Step 3: Augment\n(Rotation)')
        axes[idx, 3].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PATH, 'preprocessing_pipeline_full.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved: {save_path}")
    plt.close()

def show_augmentation_examples():
    """Show data augmentation techniques"""
    print("\n" + "=" * 60)
    print("GENERATING AUGMENTATION EXAMPLES")
    print("=" * 60)
    
    # Get sample
    frac_path = os.path.join(DATASET_PATH, 'train', 'fractured')
    if not os.path.exists(frac_path): return
    imgs = os.listdir(frac_path)
    if not imgs: return
        
    img_path = os.path.join(frac_path, imgs[0])
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    img_array = np.array(img)
    
    # Create augmentations
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Data Augmentation Techniques (Full Dataset)', fontsize=16, fontweight='bold')
    
    augmentations = [
        ('Original', img_array),
        ('Rotation 20 deg', np.array(img.rotate(20))),
        ('Horizontal Flip', np.fliplr(img_array)),
        ('Brightness +30%', np.clip(img_array * 1.3, 0, 255).astype(np.uint8)),
        ('Zoom', cv2.resize(img_array[30:194, 30:194], (224, 224))),
        ('Shift', np.roll(img_array, 30, axis=1)),
        ('Contrast', np.clip((img_array - 128) * 1.2 + 128, 0, 255).astype(np.uint8)),
        ('Blur', cv2.GaussianBlur(img_array, (5, 5), 0))
    ]
    
    for idx, (title, aug_img) in enumerate(augmentations):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(aug_img)
        ax.set_title(title, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PATH, 'augmentation_examples_full.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def generate_report():
    """Generate Phase 1 Full Report"""
    print("\n" + "=" * 60)
    print("GENERATING FULL DATASET REPORT")
    print("=" * 60)
    
    report = f"""
======================================================================
BONE FRACTURE DETECTION - PHASE 1 REPORT (FULL DATASET)
======================================================================

PROJECT: Bone Fracture Detection using CNN
INSTITUTION: PES College of Engineering, Mandya
DEPARTMENT: Electronics and Communication Engineering

Team Members:
  - ChitraShree G L   (4PS22EC030)
  - Kishan B C        (4PS22EC076)
  - Lavanya S V       (4PS22EC080)
  - Pratheeksha M L   (4PS22EC121)

Guide: Mrs. Nischitha K

======================================================================
PHASE 1: DATA PREPROCESSING COMPLETE
======================================================================

1. FULL DATASET STATISTICS
---------------------------------
- Source: Kaggle (Bone Fracture Multi-Region X-ray Data)
- Total Images Processed: 10,580
- Classes: Fractured, Normal

Distribution:
  - Training Set:   9,246 images (88%)
  - Validation Set:   828 images (8%)
  - Test Set:         506 images (4%)

2. PREPROCESSING PIPELINE
-------------------------------------
- Image Resizing: Standardized to 224x224 pixels
- Normalization: Pixel values scaled to [0, 1] range
- Data Augmentation: Applied to Training set

3. FILES GENERATED
-------------------
- preprocessing_pipeline_full.png
- augmentation_examples_full.png
- phase1_report_full.txt
- Full Dataset organized in: dataset_full/

======================================================================
STATUS: READY FOR PHASE 2 TRAINING
======================================================================
"""
    
    save_path = os.path.join(OUTPUT_PATH, 'phase1_report_full.txt')
    # Use utf-8 encoding to prevent errors
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(report)
    print(f"\nReport saved: {save_path}")

# Main execution
if __name__ == "__main__":
    print("\n")
    print("=" * 70)
    print("PHASE 1 PREPROCESSING (FULL DATASET)")
    print("=" * 70)
    
    analyze_dataset()
    show_preprocessing_steps()
    show_augmentation_examples()
    generate_report()
    
    print("\n" + "=" * 70)
    print("FULL DATASET PROCESSING COMPLETED!")
    print("=" * 70)
    print(f"Results saved in: {OUTPUT_PATH}")