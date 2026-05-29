import cv2
import numpy as np
import os

def get_pixel(img, center, x, y):
    new_value = 0
    try:
        if img[x][y] >= center:
            new_value = 1
    except:
        pass
    return new_value

def lbp_calculated_pixel(img, x, y):
    center = img[x][y]
    val_ar = []
    val_ar.append(get_pixel(img, center, x-1, y+1))     # top_right
    val_ar.append(get_pixel(img, center, x, y+1))       # right
    val_ar.append(get_pixel(img, center, x+1, y+1))     # bottom_right
    val_ar.append(get_pixel(img, center, x+1, y))       # bottom
    val_ar.append(get_pixel(img, center, x+1, y-1))     # bottom_left
    val_ar.append(get_pixel(img, center, x, y-1))       # left
    val_ar.append(get_pixel(img, center, x-1, y-1))     # top_left
    val_ar.append(get_pixel(img, center, x-1, y))       # top
    
    power_val = [1, 2, 4, 8, 16, 32, 64, 128]
    val = 0
    for i in range(len(val_ar)):
        val += val_ar[i] * power_val[i]
    return val    

def create_folders():
    """Create necessary folders if they don't exist"""
    folders = ['LBP/train/Fake', 'LBP/train/Real', 'LBP/validation/Fake', 'LBP/validation/Real']
    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"Created folder: {folder}")

def process_images(source_folder, dest_train_folder, dest_val_folder):
    """Process images and save LBP versions"""
    if not os.path.exists(source_folder):
        print(f"Warning: {source_folder} does not exist")
        return 0
    
    count = 0
    for root, dirs, files in os.walk(source_folder):
        for fdata in files:
            if fdata.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_file = root + "/" + fdata
                img_bgr = cv2.imread(image_file)
                
                if img_bgr is None:
                    print(f"Could not read: {image_file}")
                    continue
                
                height, width = img_bgr.shape[:2]
                img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                img_lbp = np.zeros((height, width, 3), np.uint8)
                
                for i in range(0, height):
                    for j in range(0, width):
                        img_lbp[i, j] = lbp_calculated_pixel(img_gray, i, j)
                
                # Save to both train and validation folders
                cv2.imwrite(dest_train_folder + "/" + fdata, img_lbp)
                cv2.imwrite(dest_val_folder + "/" + fdata, img_lbp)
                count += 1
                print(f"Processed: {fdata}")
    
    return count

def main():
    print("=" * 50)
    print("LBP IMAGE PREPROCESSING")
    print("=" * 50)
    
    # Create folders
    create_folders()
    
    # Process Fake images
    print("\n[1/2] Processing FAKE images...")
    fake_count = process_images('data/Fake', 'LBP/train/Fake', 'LBP/validation/Fake')
    print(f"Processed {fake_count} fake images")
    
    # Process Real images
    print("\n[2/2] Processing REAL images...")
    real_count = process_images('data/Real', 'LBP/train/Real', 'LBP/validation/Real')
    print(f"Processed {real_count} real images")
    
    print("\n" + "=" * 50)
    print(f"LBP Processing Complete!")
    print(f"Total images processed: {fake_count + real_count}")
    print("=" * 50)

if __name__ == '__main__':
    main()