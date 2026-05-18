import os
import cv2
import numpy as np

in_dir="/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/Convoled_Crops"
out_dir="/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/stacked_convolved"
os.makedirs(out_dir, exist_ok=True)

files = sorted([f for f in os.listdir(in_dir) if f.lower().endswith((".png",".jpg",".jpeg",".tif",".tiff"))])

def open_img(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # (H,W)
    return img

for i in range(0, len(files), 3):
    chunk = files[i:i+3]
    if len(chunk) < 3:
        break

    base0 = chunk[0].split("_A")[0]
    if any(c.split("_A")[0] != base0 for c in chunk):
        continue
        print(f"{base0} failed")

    img1 = open_img(os.path.join(in_dir, chunk[0]))
    img2 = open_img(os.path.join(in_dir, chunk[1]))
    img3 = open_img(os.path.join(in_dir, chunk[2]))

    stack = np.stack([img1, img2, img3], axis=2)

    out_path = os.path.join(out_dir, f"{base0}_stack.png")
    cv2.imwrite(out_path, stack)