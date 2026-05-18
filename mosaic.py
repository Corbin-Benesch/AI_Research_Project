import random
import numpy as np
import tifffile as tiff
from PIL import Image
import imagecodecs

def random_crop_tiff(path, crop_size):
    with tiff.TiffFile(path) as tif:
        page = tif.pages[0]
        shape = page.shape
        arr=page.asarray(out="memmap")

        H = shape[0]
        W = shape[1]

        y0 = random.randint(0, H - crop_size)
        x0 = random.randint(0, W - crop_size)

        crop = arr[y0:y0+crop_size,x0:x0+crop_size]
        return crop, (x0, y0)

tif_path = "/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/heic2501a.tif"
crop_size = 1024
num_crops = 2000
for i in range(num_crops):
    crop, (x0, y0) = random_crop_tiff(tif_path, crop_size)
    if crop.sum() == 0:
        continue
    if crop[:, :, 3].sum() < (1024**2)*255:
        continue
    print(crop[:, :, 3].sum())
    img = Image.fromarray(crop)
    img.save(f"/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/crops/crop_{i}_x{x0}_y{y0}.png")