import numpy as np
import random
import inspect, galsim
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ImageNormalize, PercentileInterval, AsinhStretch
from fontTools.misc.textTools import tostr

A = 0.035 # Aperture Diameter (m)
wavelength = 550 # Wavelength (nm)
seeing = 0.8 # Atmospheric seeing (fwhm in pixels)
pixel_scale = 2.75
N = 128 # image size

#Aperture  = 35mm
#Focal Length = 150mm
#Sensor model: Sony IMX678
#Focal Ratio = ~4.28
#Plate Scale = ~2.75

angular_resolution = (wavelength * 1e-9) / A

# Optics PSF accounts for diffraction
optics = galsim.OpticalPSF(
    lam_over_diam = angular_resolution,
    defocus = random.random()/3,
    astig1 = random.random()/5,
    astig2 = random.random()/5,
    obscuration = random.random()/3,
)

# Atmosphere PSF (seeing)
atmos = galsim.Kolmogorov(fwhm=seeing)

# Total PSF
psf = galsim.Convolve([optics, atmos])

# object convolved with PSF
star = galsim.DeltaFunction(flux=1e5)
star_blurred = galsim.Convolve([star, psf])

#image = galsim.Convolve(gal,psf).drawImage(nx=N, ny=N, scale=pixel_scale)
image = star_blurred.drawImage(nx=N, ny=N, scale=pixel_scale)
#image.write("test.fits")

PSF_img = optics.drawImage(nx=N, ny=N, scale=pixel_scale, method = 'phot', n_photons=2e6)
image.write("PSF_test.fits")

print(inspect.signature(galsim.OpticalPSF))

from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u

coord = SkyCoord(10.68*u.deg, 41.27*u.deg)

obs = Observations.query_criteria(
    coordinates=coord,
    radius=3*u.arcsec,
    obs_collection="HST",
    dataproduct_type="image",
    instrument_name=["ACS/WFC", "WFC3/UVIS", "WFC3/IR"],
    wavelength_region=["OPTICAL"],
    pagesize = 5,
    page = 1
)

prod = Observations.get_product_list(obs)
print(len(prod), "products")

manifest = Observations.download_products(
    prod,
    mrp_only=True,
    extension="fits",
    download_dir = ""
)

img_path = f"/Users/Corbin/Desktop/AIClass/AI_Research_Project/{str(manifest[4][0])[1:]}"
print(img_path)


#Find the pixel scale of the image
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

print(fits.open(img_path))

def first_image_hdu_index(path):
    with fits.open(path) as hdul:
        for i, h in enumerate(hdul):
            if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                return i
    raise RuntimeError("No image HDU found.")

idx=first_image_hdu_index(img_path)

w = WCS(fits.open(img_path)[idx].header)
scale=np.mean(proj_plane_pixel_scales(w)*3600)
print(scale)

#Convolve image with simulated PSF
gal_image = galsim.fits.read((img_path), hdu=idx)
gal_image.write("ground_truth.fits")
obj = galsim.InterpolatedImage(gal_image, scale=scale)
conv = galsim.Convolve([obj, psf])
img = conv.drawImage(nx=256, ny=256, scale=pixel_scale)

noise = galsim.GaussianNoise(galsim.BaseDeviate(12345), sigma=10.0)
img.addNoise(noise)

img.write("hst_convolved.fits")
print("Wrote convolved image")
