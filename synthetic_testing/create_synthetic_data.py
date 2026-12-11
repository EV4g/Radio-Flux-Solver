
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
                                             e_loc_scale=None, flat_frac=0, jitter=False, rms=None, e_flux_scale=None,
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

    # optionally replace a fraction of the sources with flat-spectrum sources
    if flat_frac > 0:
        flat = rng.random(N) < flat_frac
        alpha[flat] = rng.normal(0, spx[1], flat.sum())

    # per catalog position error multiplier, per catalog rms [Jy] (None = per source snr), and per catalog flux error multiplier
    if e_loc_scale is None: e_loc_scale = [1] * len(freq)
    if rms is None: rms = [None] * len(freq)
    if e_flux_scale is None: e_flux_scale = [1] * len(freq)

    for f, s, es, r, efs in zip(freq, scale, e_loc_scale, rms, e_flux_scale):
        t = Table()

        # predict the flux at the other given frequencies, given the reference freq and flux
        # divide by the scale, as we intend the solver to return that correction factor
        peak_flux = (predict_flux(f, ref_freq, ref_flux, alpha, q)) / s
        if r is None: e_peak_flux = peak_flux / rng.uniform(snr[0], snr[1], N) # flux_error [Jy] = flux [Jy] / SNR
        else:         e_peak_flux = np.full(N, r)                              # flux_error [Jy] = catalog rms
        e_peak_flux *= efs # a larger flux error lowers the snr, and increases the noise added below

        # add some noise onto peak_flux to simulate errors
        peak_flux += rng.normal(0, e_peak_flux)

        # optionally scatter the positions within their errors, such that matching is not perfect
        cat_ra, cat_dec = ra, dec
        if jitter:
            cat_ra  = ra  + rng.normal(0, e_ra * es) / np.cos(np.deg2rad(dec))
            cat_dec = dec + rng.normal(0, e_dec * es)

        # for a catalog rms, only keep the sources above 5 sigma (flux-limited)
        keep = np.ones(N, dtype=bool) if r is None else peak_flux > 5 * r

        # adhere to ['ra', 'dec', 'e_ra', 'e_dec', 'flux_jy', 'e_flux_jy']
        t["ra"] = cat_ra[keep] * u.deg
        t["dec"] = cat_dec[keep] * u.deg
        t["e_ra"] = e_ra[keep] * es * u.deg
        t["e_dec"] = e_dec[keep] * es * u.deg
        t["flux_jy"] = peak_flux[keep] * u.Jy
        t["e_flux_jy"] = e_peak_flux[keep] * u.Jy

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

    # scenario datasets, smaller to limit the repository size
    many_freqs  = [50, 74, 120, 150, 325, 610, 1400, 3000]
    many_scales = [1, 0.9, 1.1, 1.3, 1, 1.2, 0.8, 1]
    N = 20_000

    # all scales 1, every correction factor should be 1
    generate_source_population(f"N{N}", N=N, tag='null', freq=frequencies, scale=[1, 1, 1, 1])

    # anchor (400 MHz) in between the reference catalogs
    generate_source_population(f"N{N}", N=N, tag='between', freq=[50, 150, 400, 1400, 3000], scale=[1, 1, 1.3, 1, 1])

    # many catalogs
    generate_source_population(f"N{N}", N=N, tag='many', freq=many_freqs, scale=many_scales)

    # anchor at 10 MHz, outside of the reference coverage
    generate_source_population(f"N{N}", N=N, tag='lowanchor', freq=[10, 50, 150, 750, 1400, 3000], scale=[1.3, 1, 1, 1, 1, 1])

    # two close catalogs (LOFAR-like at 144 MHz, TGSS-like at 147 MHz with large position errors)
    generate_source_population(f"N{N}", N=N, tag='close', freq=[144, 147, 325, 750, 1400, 3000], scale=[1.3, 0.9, 1, 1, 1.1, 1], e_loc_scale=[0.5, 8, 1, 1, 1, 1], jitter=True)

    # same, but the TGSS-like catalog also has 10x larger flux errors (lower snr, more noise)
    generate_source_population(f"N{N}", N=N, tag='closenoisy', freq=[144, 147, 325, 750, 1400, 3000], scale=[1.3, 0.9, 1, 1, 1.1, 1], e_loc_scale=[0.5, 8, 1, 1, 1, 1], e_flux_scale=[1, 10, 1, 1, 1, 1], jitter=True)

    # few sources, flux-limited, with many catalogs
    for n in [100, 300, 500]:
        generate_source_population(f"N{n}", N=n, tag='small', freq=many_freqs, scale=many_scales, rms=[1e-3] * len(many_freqs), jitter=True)

    # mixed population: 15% flat-spectrum sources, mean spectral index not equal to the theory value
    generate_source_population(f"N{N}", N=N, tag='mixed', freq=frequencies, scale=scales, spx=[-0.75, 0.2], flat_frac=0.15)

    # anchor at 144 MHz, two reference catalogs (150 and 3000 MHz) are off by 1.5, the test tells the solver one of them is correct
    generate_source_population(f"N{N}", N=N, tag='inflated', freq=[100, 144, 150, 300, 750, 1400, 3000], scale=[1, 1.3, 1.5, 1, 1, 1, 1.5])

    # same, but with fewer references, such that the inflated reference is in most combinations
    generate_source_population(f"N{N}", N=N, tag='inflatedfew', freq=[100, 144, 150, 3000], scale=[1, 1.3, 1.5, 1.5])

    print("Done")
