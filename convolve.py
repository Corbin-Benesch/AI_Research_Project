path = "/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/Convoled_Crops"

import os
import numpy as np
import random
import galsim
from astropy.io import fits
from PIL import Image

A = 0.035
wavelength = 550
seeing = 0.5
pixel_scale = 2.75
N = 256
in_dir = "/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/crops"
out_dir = "/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/Convoled_Crops"

#angular_resolution = (wavelength * 1e-9) / A
angular_resolution=1.2
print(angular_resolution)


apertures = [0.015, 0.025, 0.035]

defocus = random.random()/3
astig1 = random.random()/5
astig2 = random.random()/5
obscuration = random.random()/3

def make_psf(aperture):
    scaled_angular_resolution = angular_resolution * (A / aperture)

    optics = galsim.OpticalPSF(
        lam_over_diam=scaled_angular_resolution,
        defocus=defocus,
        astig1=astig1,
        astig2=astig2,
        obscuration=obscuration,
    )

    atmos = galsim.Kolmogorov(fwhm=seeing)
    return galsim.Convolve([optics, atmos])


psf = make_psf(apertures[0])
psf_img = psf.drawImage(nx=256, ny=256, scale=1.0)
psf_img.write(f"/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/psf_full_{apertures[0]}.fits")
psf = make_psf(apertures[1])
psf_img = psf.drawImage(nx=256, ny=256, scale=1.0)
psf_img.write(f"/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/psf_full_{apertures[1]}.fits")
psf = make_psf(apertures[2])
psf_img = psf.drawImage(nx=256, ny=256, scale=1.0)
psf_img.write(f"/Users/Corbin/Desktop/AIClass/AI_Research_Project/Mosaic_Images/psf_full_{apertures[2]}.fits")

def convolve_channel(channel_array, psf):
    gimg = galsim.ImageF(channel_array.astype(np.float32))
    obj = galsim.InterpolatedImage(gimg, scale=1.0)
    conv = galsim.Convolve([obj, psf])

    H, W = channel_array.shape
    out_scale = W / N
    lr = conv.drawImage(nx=N, ny=N, scale=out_scale)
    noise = galsim.GaussianNoise(galsim.BaseDeviate(12345), sigma=0.01)
    lr.addNoise(noise)

    return lr.array

def make_low_res_image(img_path):

    pil_img = Image.open(img_path)

    arr = np.array(pil_img, dtype=np.float32)
    if arr.sum() == 0:
        return None

    print("arr")
    print(arr)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    outputs=[]

    for aperture in apertures:
        psf = make_psf(aperture)

        r_lr = convolve_channel(r, psf)
        g_lr = convolve_channel(g, psf)
        b_lr = convolve_channel(b, psf)

        color_lr = np.stack([r_lr, g_lr, b_lr], axis=2)

        out = (color_lr - np.min(color_lr)) / (np.max(color_lr) - np.min(color_lr) + 1e-12)
        out = (out * 255).astype(np.uint8)

        outputs.append((aperture, Image.fromarray(out)))

    return outputs

files = [f for f in os.listdir(in_dir) if f.lower().endswith((".png",".jpg",".jpeg",".tif",".tiff"))]

for file in files:
    print(file)
    img_path = os.path.join(in_dir, file)
    lr_imgs = make_low_res_image(img_path)
    if lr_imgs is None:
        continue

    base, ext = os.path.splitext(file)

    for aperture, lr_img in lr_imgs:
        out_name = f"{base}_A{int(aperture*1000)}mm{ext}"
        out_path = os.path.join(out_dir, out_name)
        lr_img.save(out_path)