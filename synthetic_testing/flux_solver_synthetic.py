import numpy as np
#import matplotlib.pyplot as plt
from functions import get_combinations, solve_flux_scales
from functions import compute_flux_correction_factor, calculate_correction_factor_weight, calculate_1d_peak
from catalog_manager import Catalog, Config, Catalog_set
from joblib import Parallel, delayed
from termcolor import colored
from astropy.io import fits
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "synthetic_data"

tag = "normal"

#### set catalogs
cats, true_scales = [], []
for p in sorted(DATA_DIR.glob(f"N100000_*_{tag}.fits"), key=lambda p: fits.getheader(p, 1)["FREQ"]):
    hdr = fits.getheader(p, 1)
    cats.append(Catalog(str(p), hdr["FREQ"] * 1e6, f"F{hdr['FREQ']}", scale=1))
    true_scales.append(hdr["SCALE"])
all_catalogs = Catalog_set(cats)

# set the tolerance for equality based on data-type
tolerance = 1.1 # for 'normal' data, 10% is good enough
if tag == "constrained":
    tolerance = 1.001 # for constrained data, -any- deviation is concerning, so we take 0.1%

#### available configurations
config = Config(spectral_damping_factor = 5,
                spectral_index_theory = -0.8,
                snr_lower_limit = 7,
                nsigma = 2,
                minimum_points = 10,
                crowd_radius_arc = None,
                minimum_frequency_spacing = 0,
                catalogs = all_catalogs.catalogs,
                reference_file = None,
                anchor_catalog = all_catalogs.catalogs[0],
                )

#### Parameters
debug = False
config.setup()

# debug print
print("\n")
for cat in config.catalogs: print(f"  {cat.name:>6s}  {cat.freq/1e6:7.1f} MHz  flux={np.median(cat.flux):.4f} Jy  e_flux={np.median(cat.e_flux):.4f} Jy")
print("\n")

##############################################
#### System of equations flux-pair solver ####
##############################################
cor_matrix = np.zeros((len(config.catalogs), len(config.catalogs)))
weight_matrix = np.zeros((len(config.catalogs), len(config.catalogs)))

all_combinations = get_combinations(config.catalogs, size=2)
output_width = len(str(len(all_combinations)))

outputs = Parallel(n_jobs=-1)(delayed(compute_flux_correction_factor)([config.catalogs[j] for j in combo], config, anchor_override=0) for combo in all_combinations)

for i, (combination, out) in enumerate(zip(all_combinations, outputs)):
    local_cats = [config.catalogs[j] for j in combination]
    
    if out is not None:
        output = out

        print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{cat.name:9}' for cat in local_cats)}]", f"Matches: {len(output)}")

        tot_wf = calculate_correction_factor_weight(output, config)

        filter = tot_wf > 0
        tot_wf = tot_wf[filter]
        output = output[filter]
        
        _, _, py = calculate_1d_peak(output["correction_factor"], tot_wf, log=True)
        
        y, x = combination
        cor_matrix[x, y] = 1.0 / py
        cor_matrix[y, x] = py
        
        weight_matrix[y, x] = np.sum(tot_wf)
        weight_matrix[x, y] = np.sum(tot_wf)
    else:
        print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{cat.name:9}' for cat in local_cats)}]", "Matches:", colored("None", "yellow"))



scales = solve_flux_scales(cor_matrix, weight_matrix, normalize=True)

print("--------------------------------------------------------------------------")
for i, (scale, cat) in enumerate(zip(scales / scales[config.catalogs.index(config.anchor_catalog)], config.catalogs)):
    print(f"Catalog {cat.name:9} should be multiplied by {scale:.4f}, to get {cat.scale * scale:.4f}", colored("baseline", "yellow") if i == config.catalogs.index(config.anchor_catalog) else "")

print("--------------------------------------------------------------------------")
total_outside_tolerance = 0
for i, (scale, cat) in enumerate(zip(scales / scales[config.catalogs.index(config.anchor_catalog)], config.catalogs)):

    # check for outside of tolerance or not
    diff = abs(np.log(scale / true_scales[i]))
    outside_tolerance = diff > np.log(tolerance)
    if outside_tolerance: total_outside_tolerance += 1

    print(f"Catalog {cat.name:9} scale: {scale:.4f}, true scale: {true_scales[i]:.4f}, diff: {diff*100:.2f}%", colored("FAIL", "red") if outside_tolerance else colored("PASS", "green"))

# pass / fail
if total_outside_tolerance == 0:
    print(colored("\n---- ALL PASS ----", "green"))
else:
    print("Total outside tolerance:", colored(f"{total_outside_tolerance}/{len(config.catalogs)}", "red"))
