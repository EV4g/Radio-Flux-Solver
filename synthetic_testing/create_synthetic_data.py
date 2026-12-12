
import numpy as np
from astropy.table import Table
import astropy.units as u
from functions import predict_flux
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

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
                                             resolution=None, rms_scatter=0, detection_sigma=5, offset=None, e_loc_snr=False,
                                             scale_slope=None, footprint=None, beam=None, pb_corrected=None,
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
    # per catalog resolution [arcsec] to allow for multiple low res sources to be blended
    # into one larger source. e.g. LOFAR 6" vs TGSS 25"
    if resolution is None: resolution = [None] * len(freq)
    # per catalog astrometric offset [arcsec]
    if offset is None: offset = [0] * len(freq)
    # per catalog flux-dependent scale: s(S) = s * (S / 0.1 Jy)^slope
    if scale_slope is None: scale_slope = [0] * len(freq)
    # per catalog footprint [[ra0, ra1], [dec0, dec1]] (None = whole field)
    if footprint is None: footprint = [None] * len(freq)
    # per catalog gaussian primary beam FWHM [degree] centred on the field (None = no beam), and whether it is corrected for
    if beam is None: beam = [None] * len(freq)
    if pb_corrected is None: pb_corrected = [True] * len(freq)
    ra_c, dec_c = np.mean(loc[0]), np.mean(loc[1])

    for f, s, es, r, efs, res, off, slope, fp, fwhm, pbc in zip(freq, scale, e_loc_scale, rms, e_flux_scale, resolution, offset, scale_slope, footprint, beam, pb_corrected):
        t = Table()
        cat_ra, cat_dec, cat_e_ra, cat_e_dec = ra, dec, e_ra * es, e_dec * es

        # predict the flux at the other given frequencies, given the reference freq and flux
        # divide by the scale, as we intend the solver to return that correction factor
        peak_flux = (predict_flux(f, ref_freq, ref_flux, alpha, q)) / s

        # optionally make the scale flux dependent (e.g. residual calibration / CLEAN effects), pivot at 0.1 Jy
        if slope: peak_flux /= (peak_flux * s / 0.1)**slope

        # optionally blend all sources closer than the resolution into one source
        # flux gets summed, and position is flux-weighted average of them all.
        if res is not None:
            pairs = cKDTree(np.c_[ra * np.cos(np.deg2rad(dec)), dec] * 3600).query_pairs(res, output_type="ndarray")
            _, group = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(N, N)))
            order = np.lexsort((-peak_flux, group))
            brightest = order[np.unique(group[order], return_index=True)[1]] # brightest source per group
            cat_ra    = np.bincount(group, peak_flux * ra)  / np.bincount(group, peak_flux)
            cat_dec   = np.bincount(group, peak_flux * dec) / np.bincount(group, peak_flux)
            cat_e_ra  = np.maximum(cat_e_ra[brightest],  res / 25 / 3600)
            cat_e_dec = np.maximum(cat_e_dec[brightest], res / 25 / 3600)
            peak_flux = np.bincount(group, peak_flux)
        M = len(peak_flux)

        # optionally attenuate by a gaussian primary beam, the noise (catalog rms) stays constant in the apparent image
        pb = 1
        if fwhm is not None:
            r2 = ((cat_ra - ra_c) * np.cos(np.deg2rad(dec_c)))**2 + (cat_dec - dec_c)**2
            pb = np.exp(-4 * np.log(2) * r2 / fwhm**2)
            peak_flux = peak_flux * pb

        if r is None and e_loc_snr: e_peak_flux = peak_flux / rng.uniform(*np.sqrt(snr), M)**2 # uniform in sqrt(SNR): more low snr sources
        elif r is None: e_peak_flux = peak_flux / rng.uniform(snr[0], snr[1], M) # flux_error [Jy] = flux [Jy] / SNR
        else:         e_peak_flux = np.full(M, r)                              # flux_error [Jy] = catalog rms
        if r is not None and rms_scatter > 0: e_peak_flux *= np.exp(rng.normal(0, rms_scatter, M)) # local noise, e.g. near artefacts
        e_peak_flux *= efs # a larger flux error lowers the snr, and increases the noise added below

        # optionally make the position error depend on the snr
        # min(0.5 * FWHM / SNR, ~0.25")
        if e_loc_snr:
            floor = 0.25 + rng.exponential(0.05, M)
            cat_e_ra = cat_e_dec = np.hypot(0.5 * (res or 6) * e_peak_flux / peak_flux, floor) / 3600

        # add some noise onto peak_flux to simulate errors
        peak_flux += rng.normal(0, e_peak_flux)

        # optionally scatter the positions within their errors, such that matching is not perfect
        if jitter:
            cat_ra  = cat_ra  + rng.normal(0, cat_e_ra) / np.cos(np.deg2rad(cat_dec))
            cat_dec = cat_dec + rng.normal(0, cat_e_dec)

        # optionally offset the whole catalog along the diagonal
        if off:
            cat_ra  = cat_ra  + off / np.sqrt(2) / 3600 / np.cos(np.deg2rad(cat_dec))
            cat_dec = cat_dec + off / np.sqrt(2) / 3600

        # for a catalog rms, only keep the sources above the detection limit (flux-limited)
        keep = np.ones(M, dtype=bool) if r is None else peak_flux > detection_sigma * e_peak_flux

        # primary beam correction (flux and error, so noisier towards the edge), detection was done on the apparent flux
        if fwhm is not None and pbc:
            peak_flux, e_peak_flux = peak_flux / pb, e_peak_flux / pb

        # optionally only keep the sources inside of the catalog footprint
        if fp is not None:
            keep &= (cat_ra >= fp[0][0]) & (cat_ra <= fp[0][1]) & (cat_dec >= fp[1][0]) & (cat_dec <= fp[1][1])

        # adhere to ['ra', 'dec', 'e_ra', 'e_dec', 'flux_jy', 'e_flux_jy']
        t["ra"] = cat_ra[keep] * u.deg
        t["dec"] = cat_dec[keep] * u.deg
        t["e_ra"] = cat_e_ra[keep] * u.deg
        t["e_dec"] = cat_e_dec[keep] * u.deg
        t["flux_jy"] = peak_flux[keep] * u.Jy
        t["e_flux_jy"] = e_peak_flux[keep] * u.Jy

        # set some meta-parameters, such that we can check later
        t.meta["SCALE"] = s
        t.meta["FREQ"] = f
        if slope: t.meta["SLOPE"] = slope
        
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

    # resolution blending
    # one low resolution reference (25" and 45"), next to the anchor (F150) or far away (F3000)
    # locations chosen such to keep a ~LoTSS-like source density, for accurate blending
    blend_freqs = [100, 144, 150, 325, 750, 1400, 3000]
    for res, r in [(25, 3e-3), (45, 10e-3)]:
        for where, i in [("near", 2), ("far", 6)]:
            generate_source_population(f"N{N}", N=N, tag=f'blend{res}{where}', loc=[[150, 156], [30, 35]], freq=blend_freqs, scale=[1, 1.3, 1, 1, 1, 1, 1],
                                       resolution=[res if j == i else None for j in range(7)], rms=[r if j == i else None for j in range(7)],
                                       rms_scatter=0.5, detection_sigma=7, jitter=True)

    # astrometric offset of the anchor (F144) by 1, 2 and 3", with flux-independent or snr-dependent position errors
    for off in [1, 2, 3]:
        generate_source_population(f"N{N}", N=N, tag=f'offset{off}',    freq=[50, 144, 325, 1400, 3000], scale=[1, 1.3, 1, 1, 1], offset=[0, off, 0, 0, 0], jitter=True)
        generate_source_population(f"N{N}", N=N, tag=f'offset{off}snr', freq=[50, 144, 325, 1400, 3000], scale=[1, 1.3, 1, 1, 1], offset=[0, off, 0, 0, 0], jitter=True, e_loc_snr=True)

    # partial overlap / incompleteness, anchor F144 on a wider field
    wide, wide_freqs, wide_scales = [[150, 156], [30, 35]], [50, 144, 325, 1400, 3000], [1, 1.3, 1, 1, 1]
    # each reference covers another 2/3 of the field (west, east, south, north), such that any three references still overlap
    parts = [[[150, 154], [30, 35]], None, [[152, 156], [30, 35]], [[150, 156], [30, 33.5]], [[150, 156], [31.5, 35]]]
    generate_source_population(f"N{N}", N=N, tag='overlap',       loc=wide, freq=wide_freqs, scale=wide_scales, footprint=parts, jitter=True)
    # the anchor only covers a corner of the references
    generate_source_population(f"N{N}", N=N, tag='overlapanchor', loc=wide, freq=wide_freqs, scale=wide_scales, footprint=[None, [[150, 152], [30, 32]], None, None, None], jitter=True)
    # references with very different flux limits (5 sigma), the anchor keeps per source snr
    generate_source_population(f"N{N}", N=N, tag='fluxlimit',     loc=wide, freq=wide_freqs, scale=wide_scales, rms=[50e-3, None, 10e-3, 1e-3, 50e-3], jitter=True)
    # primary beams: LOFAR-like anchor (4 deg FWHM) and VLA-like F1400 (1.5 deg FWHM), both flux-limited on the apparent flux
    for tag, pbc in [("pbcorr", [True] * 5), ("pbuncorr", [True, True, True, False, True]), ("pbuncorranchor", [True, False, True, True, True])]:
        generate_source_population(f"N{N}", N=N, tag=tag, loc=wide, freq=wide_freqs, scale=wide_scales, rms=[None, 0.5e-3, None, 0.5e-3, None], beam=[None, 4, None, 1.5, None], pb_corrected=pbc, jitter=True)

    # flux-dependent scale (pivot 0.1 Jy), anchor F144 at 1.3 and/or a TGSS-like F150 at 1.1
    # slope 0.02 (~5% per decade, a TGSS-like residual) and a strong 0.05
    fluxdep_freqs = [100, 144, 150, 325, 1400, 3000]
    generate_source_population(f"N{N}", N=N, tag='fluxdepanchor', freq=fluxdep_freqs, scale=[1, 1.3, 1,   1, 1, 1], scale_slope=[0, 0.02, 0,    0, 0, 0])
    generate_source_population(f"N{N}", N=N, tag='fluxdepref',    freq=fluxdep_freqs, scale=[1, 1.3, 1.1, 1, 1, 1], scale_slope=[0, 0,    0.02, 0, 0, 0])
    generate_source_population(f"N{N}", N=N, tag='fluxdepboth',   freq=fluxdep_freqs, scale=[1, 1.3, 1.1, 1, 1, 1], scale_slope=[0, 0.02, 0.02, 0, 0, 0])
    generate_source_population(f"N{N}", N=N, tag='fluxdepstrong', freq=fluxdep_freqs, scale=[1, 1.3, 1,   1, 1, 1], scale_slope=[0, 0.05, 0,    0, 0, 0])

    print("Done")
