import os
import numpy as np
from PIL import Image

def main():
    # Pick one of the mask files
    mask_path = 'data/DACIA5/Dataset_DACIA5/32x32_patches/32x32_RGB_patches/patches_2020/mask_2020_101_1.png'
    
    if not os.path.exists(mask_path):
        print(f"Error: Could not find {mask_path}")
        print("Please run this script from the 'crop_ml_experiments' directory.")
        return

    print("="*60)
    print("STEP 1: ANALYZING THE RAW MASK IMAGE")
    print("="*60)
    
    # Load the raw image
    raw_img = Image.open(mask_path)
    print(f"File: {mask_path}")
    print(f"Image Mode: {raw_img.mode} (This means it is an RGB image, not a single band)")
    print(f"Image Size: {raw_img.size}")
    
    # Convert to numpy array to see the actual values
    rgb_arr = np.array(raw_img.convert('RGB'))
    print(f"Array Shape: {rgb_arr.shape} (Height x Width x Channels)")
    
    # Get unique colors in the image
    unique_colors = np.unique(rgb_arr.reshape(-1, 3), axis=0)
    print(f"\nUnique RGB Colors in the image:")
    for color in unique_colors:
        if tuple(color) == (0, 0, 0):
            print(f"  - {tuple(color)} (Black / Background)")
        else:
            print(f"  - {tuple(color)} (Crop / Target)")

    print("\n" + "="*60)
    print("STEP 2: CONVERTING TO 0/1 BINARY MATRIX (MAM'S LOGIC)")
    print("="*60)
    
    # Apply our binarization logic
    # Sum across the 3 RGB channels. If the sum > 0, it means the pixel is not black (0,0,0).
    binary_mask = (rgb_arr.sum(axis=2) > 0).astype(np.float32)
    
    print("Logic applied: binary_mask = (rgb_arr.sum(axis=2) > 0).astype(np.float32)")
    print(f"New Array Shape: {binary_mask.shape} (Single band 32x32 matrix!)")
    
    # Show the unique values in the new matrix
    new_unique_values = np.unique(binary_mask)
    print(f"Unique values in new matrix: {new_unique_values}")
    
    print("\nSample of the 0/1 matrix (first 10x10 pixels):")
    # Print a small 10x10 section to visually show the 0s and 1s
    print(binary_mask[10:20, 10:20])
    
    print("\nConclusion: We have successfully converted the RGB image into a 0/1 binary matrix as required!")

if __name__ == "__main__":
    main()
