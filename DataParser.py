from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u

coord = SkyCoord(10.684*u.deg, 41.269*u.deg)

obs = Observations.query_criteria(
    coordinates=coord,
    radius=3*u.arcmin,
    obs_collection="HST",
    dataproduct_type="image",
    instrument_name=["ACS/WFC", "WFC3/UVIS", "WFC3/IR"],
    wavelength_region=["OPTICAL"],
    pagesize = 5,
    page = 1
)

prod = Observations.get_product_list(obs[:5])
print(len(prod), "products")

manifest = Observations.download_products(
    prod,
    mrp_only=True,
    extension="fits"
)

print(manifest)