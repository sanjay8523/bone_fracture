"""
EXTRACT FULL DATASET (10,580 Images)
"""
import os
import shutil

# Source: Your specific downloaded path
SOURCE = r"C:\Users\sanja\Downloads\archive (1)\Bone_Fracture_Binary_Classification\Bone_Fracture_Binary_Classification"

# Destination: NEW folder for the full dataset
DEST = r"C:\Users\sanja\bone_fracture_phase1\dataset_full"

def extract_full_dataset():
    print("=" * 60)
    print("EXTRACTING FULL DATASET (ALL IMAGES)")
    print("=" * 60)

    # Map source folders to destination folders
    class_mapping = {
        'fractured': 'fractured',
        'not fractured': 'normal'  # Rename "not fractured" to "normal"
    }

    total_copied = 0

    for split in ['train', 'val', 'test']:
        print(f"\nProcessing {split.upper()} set...")
        
        for src_class, dest_class in class_mapping.items():
            # Define paths
            src_folder = os.path.join(SOURCE, split, src_class)
            dst_folder = os.path.join(DEST, split, dest_class)
            
            # Create destination folder
            os.makedirs(dst_folder, exist_ok=True)
            
            # Check if source exists
            if not os.path.exists(src_folder):
                print(f"  Warning: {src_folder} not found!")
                continue

            # Get ALL image files
            files = [f for f in os.listdir(src_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            # Copy EVERY file
            # We print a dot every 500 images so you know it's working
            count = 0
            print(f"  {dest_class}: Copying {len(files)} images", end="")
            
            for f in files:
                shutil.copy2(os.path.join(src_folder, f), os.path.join(dst_folder, f))
                count += 1
                if count % 500 == 0:
                    print(".", end="", flush=True)
            
            print(" Done ✓")
            total_copied += len(files)

    print("\n" + "=" * 60)
    print(f"SUCCESS! Extracted {total_copied} images.")
    print(f"Saved to: {DEST}")
    print("=" * 60)

if __name__ == "__main__":
    extract_full_dataset()