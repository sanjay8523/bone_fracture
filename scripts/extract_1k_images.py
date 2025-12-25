"""
Extract 1000 images from the full 10k dataset
CORRECTED VERSION - handles "not fractured" folder name
"""
import os
import shutil
import random

# Source: Your downloaded dataset
SOURCE = r"C:\Users\sanja\Downloads\archive (1)\Bone_Fracture_Binary_Classification\Bone_Fracture_Binary_Classification"

# Destination: Your project folder
DEST = r"C:\Users\sanja\bone_fracture_phase1\dataset_1k"

def extract_1k_images():
    """Extract 1000 images for Phase 1"""
    
    print("=" * 60)
    print("EXTRACTING 1000 IMAGES FOR PHASE 1")
    print("=" * 60)
    
    # Map source folders to destination folders
    class_mapping = {
        'fractured': 'fractured',
        'not fractured': 'normal'  # Source has "not fractured", we rename to "normal"
    }
    
    # How many images to take from each split
    counts = {
        'train': 700,   # 350 + 350
        'val': 150,     # 75 + 75
        'test': 150     # 75 + 75
    }
    
    total_copied = 0
    
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()}:")
        print("-" * 40)
        
        per_class = counts[split] // 2  # Split equally between classes
        
        for src_class, dest_class in class_mapping.items():
            # Source folder
            src_folder = os.path.join(SOURCE, split, src_class)
            
            # Destination folder
            dst_folder = os.path.join(DEST, split, dest_class)
            os.makedirs(dst_folder, exist_ok=True)
            
            # Check if source exists
            if not os.path.exists(src_folder):
                print(f"  ⚠️  {src_class}: folder not found, skipping...")
                continue
            
            # Get all images
            all_images = [f for f in os.listdir(src_folder) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            # Randomly select
            num_to_copy = min(per_class, len(all_images))
            selected = random.sample(all_images, num_to_copy)
            
            # Copy files with progress
            print(f"  {src_class} → {dest_class}: ", end="")
            for i, img_name in enumerate(selected):
                src_path = os.path.join(src_folder, img_name)
                dst_path = os.path.join(dst_folder, img_name)
                shutil.copy2(src_path, dst_path)
                
                # Show progress every 50 images
                if (i + 1) % 50 == 0:
                    print(f"{i+1}...", end="", flush=True)
            
            copied_count = len(selected)
            total_copied += copied_count
            print(f" {copied_count} images ✓")
    
    print("\n" + "=" * 60)
    print(f"TOTAL EXTRACTED: {total_copied} images")
    print(f"SAVED TO: {DEST}")
    print("=" * 60)
    
    # Verify extraction
    print("\nVerifying extraction:")
    for split in ['train', 'val', 'test']:
        for class_name in ['fractured', 'normal']:
            path = os.path.join(DEST, split, class_name)
            count = len([f for f in os.listdir(path) if f.endswith(('.jpg', '.png'))])
            print(f"  {split}/{class_name}: {count} images")
    
    print("\n✓ Phase 1 dataset ready!")

if __name__ == "__main__":
    extract_1k_images()