import numpy as np
#import matplotlib.pyplot as plt
from functions import get_combinations, solve_flux_scales
from functions import compute_flux_correction_factor, calculate_correction_factor_weight, calculate_1d_peak, biweight_location
from catalog_manager import Catalog, Config, Catalog_set
from joblib import Parallel, delayed
from termcolor import colored
from astropy.io import fits
from astropy.table import vstack
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "synthetic_data"

# helper for loading cats
def load_cats(tag=None, N=100_000):
    if tag is None: raise ValueError("Specify the tag")
    
    cats, true_scales = [], []
    for p in sorted(DATA_DIR.glob(f"N{N}_*_{tag}.fits"), key=lambda p: fits.getheader(p, 1)["FREQ"]):
        hdr = fits.getheader(p, 1)
        cats.append(Catalog(str(p), hdr["FREQ"] * 1e6, f"F{hdr['FREQ']}", scale=1))
        true_scales.append(hdr["SCALE"])

    return Catalog_set(cats), true_scales, tag

def check_tolerance(config, scales, true_scales, tolerance, output=True):
    outside_tolerance = 0
    for (scale, true_scale, cat) in zip(scales / scales[config.catalogs.index(config.anchor_catalog)], true_scales, config.catalogs):
    
        # check for outside of tolerance or not
        diff = abs(np.log(scale / true_scale))
        failed = diff > np.log(tolerance)
    
        if failed: 
            outside_tolerance += 1
    
        if output: 
            print(f"Catalog {cat.name:9} scale: {scale:.4f}, true scale: {true_scale:.4f}, diff: {diff*100:.2f}%", colored("FAIL", "red") if failed else colored("PASS", "green"))

    return outside_tolerance

def check_correction_factor(cats, true_scales, tolerance, combination_size, anchors=None, assumed_scales=None, spectral_index_theory=-0.8, mute=False):
    # anchors: indices of the catalogs to recover (default all), assumed_scales: scales the references are loaded at (default true)
    if anchors is None: anchors = range(len(cats.catalogs))
    if assumed_scales is None: assumed_scales = true_scales

    outside_tolerance = 0
    for k in anchors:

        # all catalogs are set to their (assumed) scale, except the anchor, which should be recovered
        local_cats = Catalog_set([Catalog(str(cat.path), cat.freq, cat.name, scale=1 if j == k else assumed_scales[j]) for j, cat in enumerate(cats.catalogs)])

        config = Config(spectral_damping_factor = 5,
                        spectral_index_theory = spectral_index_theory,
                        snr_lower_limit = 7,
                        nsigma = 2,
                        minimum_points = 10,
                        crowd_radius_arc = None,
                        minimum_frequency_spacing = 0,
                        catalogs = local_cats.catalogs,
                        reference_file = None,
                        anchor_catalog = local_cats.catalogs[k],
                        fitting_order = combination_size - 1,
                        )
        config.setup(mute=True)

        all_combinations = get_combinations(config.catalogs, size=combination_size, required_index=config.anchor_catalog_index, minimum_spacing=config.minimum_frequency_spacing)
        output_width = len(str(len(all_combinations)))

        outputs = Parallel(n_jobs=-1, backend='threading')(delayed(compute_flux_correction_factor)([config.catalogs[j] for j in combo], config) for combo in all_combinations)

        output_table = []
        for i, (combination, out) in enumerate(zip(all_combinations, outputs)):
            combo_cats = [config.catalogs[j] for j in combination]

            if out is not None:
                if not mute: print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{cat.name:9}' for cat in combo_cats)}]", f"Matches: {len(out)}")
                output_table.append(out)
            else:
                if not mute: print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{cat.name:9}' for cat in combo_cats)}]", "Matches:", colored("None", "yellow"))

        results = vstack(output_table)
        tot_wf = calculate_correction_factor_weight(results, config)

        filter = (tot_wf > 0) & (results["correction_factor"] > 0) & np.isfinite(results["correction_factor"])
        tot_wf = tot_wf[filter]
        results = results[filter]

        _, mcor, _ = biweight_location(results["spectral_index"], np.log10(results["correction_factor"]), results["spectral_curvature"], weights=tot_wf)
        mcor = 10**mcor

        # check for outside of tolerance or not
        diff = abs(np.log(mcor / true_scales[k]))
        failed = diff > np.log(tolerance)
        if failed: outside_tolerance += 1

        print(f"Catalog {config.anchor_catalog.name:9} correction factor: {mcor:.4f}, true scale: {true_scales[k]:.4f}, diff: {diff*100:.2f}%", colored("FAIL", "red") if failed else colored("PASS", "green"))
        if not mute: print("--------------------------------------------------------------------------")

    return outside_tolerance

#### loading the catalogs
normal_cats,      normal_true_scales,      normal_tag = load_cats("normal", N=100_000)
constrained_cats, constrained_true_scales, constrained_tag = load_cats("constrained", N=100_000)

#### set the tolerances
normal_tolerance = 1.05 # for 'normal' data, 5% is good enough
constrained_tolerance = 1.001 # for constrained data, -any- deviation is concerning, so we take 0.1%

#### available configurations
normal_config = Config(spectral_damping_factor = 5,
                spectral_index_theory = -0.8,
                snr_lower_limit = 7,
                nsigma = 2,
                minimum_points = 10,
                crowd_radius_arc = None,
                minimum_frequency_spacing = 0,
                catalogs = normal_cats.catalogs,
                reference_file = None,
                anchor_catalog = normal_cats.catalogs[0],
                )

constrained_config = Config(spectral_damping_factor = 5,
                spectral_index_theory = -0.8,
                snr_lower_limit = 7,
                nsigma = 2,
                minimum_points = 10,
                crowd_radius_arc = None,
                minimum_frequency_spacing = 0,
                catalogs = constrained_cats.catalogs,
                reference_file = None,
                anchor_catalog = constrained_cats.catalogs[0],
                )

#### Parameters
debug = False
minimal_terminal_output = True

for v, (cats, config, tolerance, true_scales, tag) in enumerate(zip([normal_cats, constrained_cats],
                                                                    [normal_config, constrained_config], 
                                                                    [normal_tolerance, constrained_tolerance], 
                                                                    [normal_true_scales, constrained_true_scales],
                                                                    [normal_tag, constrained_tag])):

    config.setup(mute=True)
    total_outside_tolerance = 0
    total_checks = 0


    #############################################
    #### check combined scale recovery in C2 ####
    #############################################
    print(colored(f"\n\n######## Running test 'c2 scale recovery' on config: {tag} ########", "blue", attrs=["bold"]))

    cor_matrix    = np.zeros((len(config.catalogs), len(config.catalogs)))
    weight_matrix = np.zeros((len(config.catalogs), len(config.catalogs)))
    
    all_combinations = get_combinations(config.catalogs, size=2)
    output_width = len(str(len(all_combinations)))
    
    outputs = Parallel(n_jobs=-1)(delayed(compute_flux_correction_factor)([config.catalogs[j] for j in combo], config, anchor_override=0) for combo in all_combinations)
    
    for i, (combination, out) in enumerate(zip(all_combinations, outputs)):
        local_cats = [config.catalogs[j] for j in combination]
        
        if out is not None:
            output = out
    
            if not minimal_terminal_output: print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{cat.name:9}' for cat in local_cats)}]", f"Matches: {len(output)}")
    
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
            if not minimal_terminal_output: print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{cat.name:9}' for cat in local_cats)}]", "Matches:", colored("None", "yellow"))
    
    
    scales = solve_flux_scales(cor_matrix, weight_matrix, normalize=True)
    
    if not minimal_terminal_output: print("--------------------------------------------------------------------------")
    total_outside_tolerance += check_tolerance(config, scales, true_scales, tolerance, output=True)
    total_checks += len(config.catalogs)
    


    ########################################################################################
    #### check if two catalogs can be extrapolated to the third for a correction factor ####
    ########################################################################################
    print(colored(f"\n\n######## Running test 'C2 correction factor fitting' on config: {tag} ########", "blue", attrs=["bold"]))

    total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size=3, mute=minimal_terminal_output)
    total_checks += len(cats.catalogs)


    ###########################################################################################
    #### check if three catalogs can be extrapolated to the fourth for a correction factor ####
    ###########################################################################################
    print(colored(f"\n\n######## Running test 'C3 correction factor fitting' on config: {tag} ########", "blue", attrs=["bold"]))

    total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size=4, mute=minimal_terminal_output)
    total_checks += len(cats.catalogs)


    # pass / fail
    if total_outside_tolerance == 0:
        print(colored("\n---- ALL PASS ----", "green"))
    else:
        print("Total outside tolerance:", colored(f"{total_outside_tolerance}/{total_checks}", "red"))


################################################################################
#### scenario tests: recover the off-scale anchor(s) with C2 and C3 fitting ####
################################################################################
# (tag, N, tolerance, anchors to recover (None = all), extra options for check_correction_factor)
scenarios = [("null",      20_000, 1.001, None, {}),
             ("between",   20_000, 1.001, [2],  {}), # anchor at 400 MHz, in between the references
             ("many",      20_000, 1.001, None, {}),
             ("lowanchor", 20_000, 1.001, [0],  {}), # anchor at 10 MHz, outside of the references
             ("close",     20_000, 1.001, None, {}), # 144 and 147 MHz, the latter with large position errors
             ("small",     100,    1.01,  None, {}),
             ("small",     300,    1.01,  None, {}),
             ("small",     500,    1.01,  None, {}),
             ("mixed",     20_000, 1.01,  None, {}),
             ("mixed",     20_000, 1.01,  None, {"spectral_index_theory": -0.7}), # wrong theory value
             ("inflated",  20_000, 1.001, [0],  {"assumed_scales": [1.3, 1, 1, 1, 1]}), # F150 is truly 1.5, EXPECTED TO FAIL for now
             ]

for tag, N, tolerance, anchors, options in scenarios:
    cats, true_scales, tag = load_cats(tag, N=N)
    total_outside_tolerance = 0
    total_checks = 0

    for combination_size in [3, 4]:
        print(colored(f"\n\n######## Running test 'C{combination_size - 1} correction factor fitting' on config: {tag} (N={N}) {options} ########", "blue", attrs=["bold"]))

        total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size, anchors=anchors, **options, mute=minimal_terminal_output)
        total_checks += len(cats.catalogs) if anchors is None else len(anchors)

    # pass / fail
    if total_outside_tolerance == 0:
        print(colored("\n---- ALL PASS ----", "green"))
    else:
        print("Total outside tolerance:", colored(f"{total_outside_tolerance}/{total_checks}", "red"))
