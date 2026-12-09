
import numpy as np
from astropy.table import Table
import astropy.units as u
from functions import predict_flux
from pathlib import Path

# This file is to create synthetic catalog data.
# This data is used for testing, to ensure the solver remains accurate.

seed = 42
pop_size = 100_000
frequencies = [100, 150, 750, 1400]
scales = [1, 0.8, 1.5, 1.2]
OUT_DIR = Path(__file__).resolve().parent / "synthetic_data"

# source -> pos, e_pos, spectral index, flux, e_flux, curvature 
def generate_source_population(name, N=1000, loc=[[150,151], [30,31]], e_loc=[0.1, 2],
                                             flux=[1e-3, 1e2], snr=[5, 500],
                                             spx=[-0.8, 0.2], curv=[-0.05, 0.05],
                                             ref_freq=144,
                                             freq=[100, 150, 750, 1400],
                                             scale=[0.5, 1, 1.5, 1.2],
                                             tag="",
                                             seed=seed):
    
    rng = np.random.default_rng(seed)

    # locations, and their errors [degree]
    ra    = rng.uniform(*loc[0], N) # uniform throughout the image [degree]
    dec   = rng.uniform(*loc[1], N)
    e_ra  = rng.uniform(*e_loc, N) / 3600 # store in [degree]
    e_dec = rng.uniform(*e_loc, N) / 3600

    # flux [Jy]
    ref_flux = 10**rng.uniform(np.log10(flux[0]), np.log10(flux[1]), N) # log-uniform

    # spectral index, spectral curvature
    alpha = rng.normal(*spx, N)
    q     = rng.uniform(*curv, N)
    

    for f, s in zip(freq, scale):
        t = Table()

        # predict the flux at the other given frequencies, given the reference freq and flux
        # divide by the scale, as we intend the solver to return that correction factor
        peak_flux = (predict_flux(f, ref_freq, ref_flux, alpha, q)) / s
        e_peak_flux = peak_flux / rng.uniform(snr[0], snr[1], N) # flux_error [Jy] = flux [Jy] / SNR

        # add some noise onto peak_flux to simulate errors
        peak_flux += rng.normal(0, e_peak_flux)

        # adhere to ['ra', 'dec', 'e_ra', 'e_dec', 'flux_jy', 'e_flux_jy']
        t["ra"] = ra * u.deg
        t["dec"] = dec * u.deg
        t["e_ra"] = e_ra * u.deg
        t["e_dec"] = e_dec * u.deg
        t["flux_jy"] = peak_flux * u.Jy
        t["e_flux_jy"] = e_peak_flux * u.Jy

        # set some meta-parameters, such that we can check later
        t.meta["SCALE"] = s
        t.meta["FREQ"] = f
        
        t.write(f"{OUT_DIR}/{name}_F{f}_S{s:.1f}_{tag}.fits", format="fits", overwrite=True)

if __name__ == "__main__":
    print(f"Generating {len(scales)} synthetic catalogs")

    # one dataset with fixed alpha and no curvature
    generate_source_population(f"N{pop_size}", N=pop_size, tag='constrained', freq=frequencies, scale=scales, spx=[-0.8,0], curv=[0,0])

    # one with more realistic data
    generate_source_population(f"N{pop_size}", N=pop_size, tag='normal', freq=frequencies, scale=scales)

    print("Done")
