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

def check_correction_factor(cats, true_scales, tolerance, combination_size, anchors=None, assumed_scales=None, spectral_index_theory=-0.8, nsigma=2, split=None, mute=False):
    # anchors: indices of the catalogs to recover (default all), assumed_scales: scales the references are loaded at (default true)
    # split: catalog indices to show the per-combination estimates for (default the wrongly assumed references)
    if anchors is None: anchors = range(len(cats.catalogs))
    if assumed_scales is None: assumed_scales = true_scales

    outside_tolerance = 0
    for k in anchors:

        # all catalogs are set to their (assumed) scale, except the anchor, which should be recovered
        local_cats = Catalog_set([Catalog(str(cat.path), cat.freq, cat.name, scale=1 if j == k else assumed_scales[j]) for j, cat in enumerate(cats.catalogs)])

        config = Config(spectral_damping_factor = 5,
                        spectral_index_theory = spectral_index_theory,
                        snr_lower_limit = 7,
                        nsigma = nsigma,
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

        if not output_table:
            print(f"Catalog {config.anchor_catalog.name:9} no matches in any combination", colored("FAIL", "red"))
            outside_tolerance += 1
            continue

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

        print(f"Catalog {config.anchor_catalog.name:9} correction factor: {mcor:.4f}, true scale: {true_scales[k]:.4f}, diff: {diff*100:.2f}%, matches: {len(results)}", colored("FAIL", "red") if failed else colored("PASS", "green"))

        # for wrongly assumed reference scales, show the per-combination estimates, split by whether a wrong reference is included
        bad = split if split is not None else [j for j in range(len(cats.catalogs)) if j != k and assumed_scales[j] != true_scales[j]]
        if bad:
            per_combination = {True: [], False: []}
            for combination, out in zip(all_combinations, outputs):
                if out is None: continue
                wf = calculate_correction_factor_weight(out, config)
                f = (wf > 0) & (out["correction_factor"] > 0) & np.isfinite(out["correction_factor"])
                if not f.any(): continue
                _, cor, _ = biweight_location(out["spectral_index"][f], np.log10(out["correction_factor"][f]), out["spectral_curvature"][f], weights=wf[f])
                per_combination[any(j in combination for j in bad)].append(10**cor)

            bad_names = ", ".join(cats.catalogs[j].name for j in bad)
            for with_bad, cors in per_combination.items():
                if cors: print(f"    combinations {'with' if with_bad else 'without'} {bad_names}: {len(cors)}, correction factor range: {min(cors):.4f} - {max(cors):.4f}")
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

#### printing helpers, to keep the terminal output organised per group of tests
def print_group(title):
    print(colored(f"\n\n######## {title} ########", "blue", attrs=["bold"]))

def print_subtest(title, tolerance):
    # anything from 'EXPECTED TO FAIL' onwards is printed in red, such that known failures stand out
    title, sep, expected = title.partition("EXPECTED TO FAIL")
    print(colored(f"\n{title}", attrs=["bold"]) + colored(sep + expected, "red", attrs=["bold"]), colored(f"(tolerance: {(tolerance - 1) * 100:g}%)", "yellow"))

def print_result(total_outside_tolerance, total_checks):
    if total_outside_tolerance == 0:
        print(colored(f"\n---- ALL PASS ({total_checks}/{total_checks}) ----", "green"))
    else:
        print(colored(f"\n---- {total_outside_tolerance}/{total_checks} OUTSIDE TOLERANCE ----", "red"))


#############################################################################
#### basic tests: c2 scale recovery, C2 and C3 correction factor fitting ####
#############################################################################
print_group("Basic recovery (all catalogs off-scale)")
total_outside_tolerance = 0
total_checks = 0

for v, (cats, config, tolerance, true_scales, tag) in enumerate(zip([normal_cats, constrained_cats],
                                                                    [normal_config, constrained_config], 
                                                                    [normal_tolerance, constrained_tolerance], 
                                                                    [normal_true_scales, constrained_true_scales],
                                                                    [normal_tag, constrained_tag])):

    config.setup(mute=True)


    #############################################
    #### check combined scale recovery in C2 ####
    #############################################
    print_subtest(f"{tag}: c2 scale recovery", tolerance)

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
    print_subtest(f"{tag}: C2 correction factor fitting", tolerance)

    total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size=3, mute=minimal_terminal_output)
    total_checks += len(cats.catalogs)


    ###########################################################################################
    #### check if three catalogs can be extrapolated to the fourth for a correction factor ####
    ###########################################################################################
    print_subtest(f"{tag}: C3 correction factor fitting", tolerance)

    total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size=4, mute=minimal_terminal_output)
    total_checks += len(cats.catalogs)

print_result(total_outside_tolerance, total_checks)


################################################################################
#### scenario tests: recover the off-scale anchor(s) with C2 and C3 fitting ####
################################################################################
# {group title: [(tag, N, (C2 tolerance, C3 tolerance), anchors to recover (None = all), extra options for check_correction_factor, description)]}
# C2 cannot fit the curvature, so it gets a looser tolerance than C3
inflated_150  = [1, 1, 1, 1, 1, 1, 1.5] # F150 is truly 1.5, but the solver is told it is 1
inflated_3000 = [1, 1, 1.5, 1, 1, 1, 1] # same for F3000, far away from the anchor (F144), so it should matter less
scenario_groups = {
    "Frequency coverage": [
        ("null",        20_000, (1.005, 1.001), None, {}, "all scales 1"),
        ("between",     20_000, (1.005, 1.001), [2],  {}, "anchor at 400 MHz, in between the references"),
        ("many",        20_000, (1.005, 1.001), None, {}, "8 catalogs, 50 - 3000 MHz"),
        ("lowanchor",   20_000, (1.005, 1.001), [0],  {}, "anchor at 10 MHz, outside of the references"),
        ("close",       20_000, (1.005, 1.001), None, {}, "144 and 147 MHz, the latter with large position errors"),
        ("closenoisy",  20_000, (1.005, 1.001), None, {}, "same, but 147 MHz also has 10x larger flux errors, EXPECTED TO FAIL for now (C3 F147, until error-based spectral fitting)"),
        ],
    "Source population": [
        # few bright sources dominate, so C2 is biased by their curvature
        ("small",       100,    (1.2,   1.01),  None, {}, "few sources, flux-limited"),
        ("small",       300,    (1.2,   1.01),  None, {}, "few sources, flux-limited"),
        ("small",       500,    (1.2,   1.01),  None, {}, "few sources, flux-limited"),
        ("mixed",       20_000, (1.01,  1.01),  None, {}, "15% flat spectrum sources"),
        ("mixed",       20_000, (1.01,  1.01),  None, {"spectral_index_theory": -0.7}, "15% flat spectrum sources, wrong theory value"),
        ],
    "Inflated reference catalog (anchor F144)": [
        ("inflated",    20_000, (1.005, 1.001), [1],  {}, "control: all references at their true scale"),
        ("inflated",    20_000, (1.005, 1.001), [1],  {"assumed_scales": inflated_150},  "F150 inflated"),
        ("inflated",    20_000, (1.005, 1.001), [1],  {"assumed_scales": inflated_3000}, "F3000 inflated"),
        ("inflatedfew", 20_000, (1.005, 1.001), [1],  {"assumed_scales": [1, 1, 1, 1.5]}, "F150 inflated, only 4 catalogs, EXPECTED TO FAIL for now"),
        ("inflatedfew", 20_000, (1.005, 1.001), [1],  {"assumed_scales": [1, 1, 1.5, 1]}, "F3000 inflated, only 4 catalogs, far away so only a small effect"),
        ],
    # one low resolution reference (flux-limited), on a LoTSS-like source density
    "Resolution blending (anchor F144)": [
        ("blend25near", 20_000, (1.01, 1.01), [1], {"split": [2]}, "F150 at 25\" (WENSS-like)"),
        ("blend45near", 20_000, (1.01, 1.01), [1], {"split": [2]}, "F150 at 45\" (GLEAM-like)"),
        ("blend25far",  20_000, (1.01, 1.01), [1], {"split": [6]}, "F3000 at 25\""),
        ("blend45far",  20_000, (1.01, 1.01), [1], {"split": [6]}, "F3000 at 45\""),
        ],
    # the anchor is offset, matched with the normal (3) and a wider (5) nsigma
    # with snr-dependent position errors matching breaks down once the offset exceeds nsigma * 0.4"
    "Astrometric offset (anchor F144)": [
        (f"offset{off}{snr}", 20_000, (1.005, 1.001), [1], {"nsigma": nsigma}, f"{off}\" offset, nsigma={nsigma}, {'snr-dependent' if snr else 'flux-independent'} position errors" + (", EXPECTED TO FAIL for now (until offsets are solved)" if snr and off / 0.4 > nsigma else ""))
        for off in [1, 2, 3] for snr in ["", "snr"] for nsigma in [3, 5]
        ],
    }

for group, scenarios in scenario_groups.items():
    print_group(group)
    total_outside_tolerance = 0
    total_checks = 0

    for tag, N, tolerances, anchors, options, description in scenarios:
        cats, true_scales, tag = load_cats(tag, N=N)

        for combination_size, tolerance in zip([3, 4], tolerances):
            print_subtest(f"{tag} (N={N}): C{combination_size - 1} correction factor fitting" + (f" - {description}" if description else ""), tolerance)

            total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size, anchors=anchors, **options, mute=minimal_terminal_output)
            total_checks += len(cats.catalogs) if anchors is None else len(anchors)

    print_result(total_outside_tolerance, total_checks)
