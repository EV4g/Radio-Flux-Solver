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

#### Parameters
minimal_terminal_output = True

# helper for loading cats, sorted by frequency
def load_cats(tag, N=100_000):
    cats, true_scales = [], []
    for p in sorted(DATA_DIR.glob(f"N{N}_*_{tag}.fits"), key=lambda p: fits.getheader(p, 1)["FREQ"]):
        hdr = fits.getheader(p, 1)
        cats.append(Catalog(str(p), hdr["FREQ"] * 1e6, f"F{hdr['FREQ']}", scale=1))
        true_scales.append(hdr["SCALE"])

    # no files would give zero checks ('ALL PASS'), and a stale file at the same frequency could silently replace a catalog
    if not cats: raise FileNotFoundError(f"No catalogs found for N{N}_*_{tag}.fits, run create_synthetic_data.py")
    if len({cat.name for cat in cats}) != len(cats): raise ValueError(f"Duplicate frequencies for N{N}_*_{tag}.fits, remove the stale files")

    return Catalog_set(cats), true_scales

# solver settings shared by all tests
def make_config(catalogs, anchor_catalog, spectral_index_theory=-0.8, nsigma=2, fitting_order=1):
    return Config(spectral_damping_factor   = 5,
                  spectral_index_theory     = spectral_index_theory,
                  snr_lower_limit           = 7,
                  nsigma                    = nsigma,
                  minimum_points            = 10,
                  crowd_radius_arc          = None,
                  minimum_frequency_spacing = 0,
                  catalogs                  = catalogs,
                  reference_file            = None,
                  anchor_catalog            = anchor_catalog,
                  fitting_order             = fitting_order,
                  )

# weighted (biweight) correction factor of a set of results, as in flux_calibrator_cli.py
def combined_correction_factor(results, config):
    tot_wf = calculate_correction_factor_weight(results, config)
    filter = (tot_wf > 0) & (results["correction_factor"] > 0) & np.isfinite(results["correction_factor"])

    # nan if nothing is left
    _, mcor, _ = biweight_location(results["spectral_index"][filter], np.log10(results["correction_factor"][filter]), results["spectral_curvature"][filter], weights=tot_wf[filter])
    return 10**mcor, filter.sum()

# a nan scale (e.g. nothing matched) also counts as outside of tolerance
def compare_scale(scale, true_scale, tolerance):
    diff = abs(np.log(scale / true_scale))
    return not diff <= np.log(tolerance), diff

#### printing helpers, to keep the terminal output organised per group of tests
def print_group(title):
    print(colored(f"\n\n######## {title} ########", "blue", attrs=["bold"]))

def print_subtest(title, tolerance):
    # anything from 'EXPECTED TO FAIL' onwards is printed in red, such that known failures stand out
    title, sep, expected = title.partition("EXPECTED TO FAIL")
    print(colored(f"\n{title}", attrs=["bold"]) + colored(sep + expected, "red", attrs=["bold"]), colored(f"(tolerance: {(tolerance - 1) * 100:g}%)", "yellow"))

def print_progress(config, all_combinations, outputs):
    output_width = len(str(len(all_combinations)))
    for i, (combination, out) in enumerate(zip(all_combinations, outputs)):
        print(f"({i+1:{output_width}}/{len(all_combinations)})", f"Completed set [{', '.join(f'{config.catalogs[j].name:9}' for j in combination)}]", "Matches:", len(out) if out is not None else colored("None", "yellow"))
    print("--------------------------------------------------------------------------")

def print_result(total_outside_tolerance, total_checks):
    if total_outside_tolerance == 0:
        print(colored(f"\n---- ALL PASS ({total_checks}/{total_checks}) ----", "green"))
    else:
        print(colored(f"\n---- {total_outside_tolerance}/{total_checks} OUTSIDE TOLERANCE ----", "red"))

def check_tolerance(config, scales, true_scales, tolerance):
    outside_tolerance = 0
    for (scale, true_scale, cat) in zip(scales / scales[config.anchor_catalog_index], true_scales, config.catalogs):
        failed, diff = compare_scale(scale, true_scale, tolerance)
        if failed: outside_tolerance += 1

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
        local_cats = [Catalog(str(cat.path), cat.freq, cat.name, scale=1 if j == k else assumed_scales[j]) for j, cat in enumerate(cats.catalogs)]
        config = make_config(local_cats, local_cats[k], spectral_index_theory, nsigma, fitting_order=combination_size - 1)
        config.setup(mute=True)

        all_combinations = get_combinations(config.catalogs, size=combination_size, required_index=config.anchor_catalog_index, minimum_spacing=config.minimum_frequency_spacing)
        outputs = Parallel(n_jobs=-1, backend='threading')(delayed(compute_flux_correction_factor)([config.catalogs[j] for j in combo], config) for combo in all_combinations)
        if not mute: print_progress(config, all_combinations, outputs)

        output_table = [out for out in outputs if out is not None]
        mcor, matches = combined_correction_factor(vstack(output_table), config) if output_table else (np.nan, 0)

        # check for outside of tolerance or not
        failed, diff = compare_scale(mcor, true_scales[k], tolerance)
        if failed: outside_tolerance += 1

        print(f"Catalog {config.anchor_catalog.name:9} correction factor: {mcor:.4f}, true scale: {true_scales[k]:.4f}, diff: {diff*100:.2f}%, matches: {matches}", colored("FAIL", "red") if failed else colored("PASS", "green"))

        # for wrongly assumed reference scales, show the per-combination estimates, split by whether a wrong reference is included
        bad = split if split is not None else [j for j in range(len(cats.catalogs)) if j != k and assumed_scales[j] != true_scales[j]]
        if bad:
            per_combination = {True: [], False: []}
            for combination, out in zip(all_combinations, outputs):
                if out is None: continue
                cor, n = combined_correction_factor(out, config)
                if n: per_combination[any(j in combination for j in bad)].append(cor)

            bad_names = ", ".join(cats.catalogs[j].name for j in bad)
            for with_bad, cors in per_combination.items():
                if cors: print(f"    combinations {'with' if with_bad else 'without'} {bad_names}: {len(cors)}, correction factor range: {min(cors):.4f} - {max(cors):.4f}")

    return outside_tolerance


#############################################################################
#### basic tests: c2 scale recovery, C2 and C3 correction factor fitting ####
#############################################################################
print_group("Basic recovery (all catalogs off-scale)")
total_outside_tolerance = 0
total_checks = 0

# for 'normal' data, 5% is good enough. For constrained data (no curvature, all spectral indices at the theory value), -any- deviation is concerning, so we take 0.1%
for tag, tolerance in [("normal", 1.05), ("constrained", 1.001)]:
    cats, true_scales = load_cats(tag, N=100_000)
    config = make_config(cats.catalogs, cats.catalogs[0])
    config.setup(mute=True)


    #############################################
    #### check combined scale recovery in C2 ####
    #############################################
    print_subtest(f"{tag}: c2 scale recovery", tolerance)

    cor_matrix    = np.zeros((len(config.catalogs), len(config.catalogs)))
    weight_matrix = np.zeros((len(config.catalogs), len(config.catalogs)))

    all_combinations = get_combinations(config.catalogs, size=2)
    outputs = Parallel(n_jobs=-1)(delayed(compute_flux_correction_factor)([config.catalogs[j] for j in combo], config, anchor_override=0) for combo in all_combinations)
    if not minimal_terminal_output: print_progress(config, all_combinations, outputs)

    for (y, x), output in zip(all_combinations, outputs):
        if output is None: continue

        tot_wf = calculate_correction_factor_weight(output, config)
        filter = tot_wf > 0
        _, _, py = calculate_1d_peak(output["correction_factor"][filter], tot_wf[filter], log=True)

        cor_matrix[x, y] = 1.0 / py
        cor_matrix[y, x] = py
        weight_matrix[y, x] = weight_matrix[x, y] = np.sum(tot_wf[filter])

    scales = solve_flux_scales(cor_matrix, weight_matrix, normalize=True)

    total_outside_tolerance += check_tolerance(config, scales, true_scales, tolerance)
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
    # references only partly covering the anchor, different flux limits, and primary beams (LOFAR-like anchor 4 deg, VLA-like F1400 1.5 deg)
    "Partial overlap / incompleteness (anchor F144)": [
        ("overlap",        20_000, (1.005, 1.001), [1], {}, "each reference covers another 2/3 of the field"),
        ("overlapanchor",  20_000, (1.005, 1.001), [1], {}, "anchor only covers a corner of the references"),
        ("fluxlimit",      20_000, (1.01,  1.01),  [1], {}, "references with 1, 10 and 50 mJy rms (5 sigma)"),
        ("pbcorr",         20_000, (1.005, 1.001), [1], {}, "primary beam corrected anchor and F1400"),
        ("pbuncorr",       20_000, (1.005, 1.001), [1], {"split": [3]}, "F1400 not primary beam corrected, its combinations should be rejected"),
        ("pbuncorranchor", 20_000, (1.005, 1.001), [1], {}, "anchor not primary beam corrected, EXPECTED TO FAIL"),
        ],
    # scale s(S) = s0 * (S / 0.1 Jy)^slope, compared against s0
    # to be run through calibration_flux_dependance_solver first later on, which should fix the residual flux dependence
    "Flux-dependent scale (anchor F144)": [
        ("fluxdepanchor", 20_000, (1.005, 1.001), [1], {}, "anchor slope 0.02, EXPECTED TO FAIL for now"),
        ("fluxdepref",    20_000, (1.005, 1.001), [1], {"split": [2]}, "F150 at 1.1 with slope 0.02, EXPECTED TO FAIL for now"),
        # the equal anchor and F150 slopes cancel in the combinations with F150, so this one may pass by coincidence
        ("fluxdepboth",   20_000, (1.005, 1.001), [1], {"split": [2]}, "anchor and F150 slope 0.02, EXPECTED TO FAIL for now"),
        ("fluxdepstrong", 20_000, (1.005, 1.001), [1], {}, "anchor slope 0.05, EXPECTED TO FAIL for now"),
        ],
    }

for group, scenarios in scenario_groups.items():
    print_group(group)
    total_outside_tolerance = 0
    total_checks = 0

    for tag, N, tolerances, anchors, options, description in scenarios:
        cats, true_scales = load_cats(tag, N=N)

        for combination_size, tolerance in zip([3, 4], tolerances):
            print_subtest(f"{tag} (N={N}): C{combination_size - 1} correction factor fitting - {description}", tolerance)

            total_outside_tolerance += check_correction_factor(cats, true_scales, tolerance, combination_size, anchors=anchors, **options, mute=minimal_terminal_output)
            total_checks += len(cats.catalogs) if anchors is None else len(anchors)

    print_result(total_outside_tolerance, total_checks)
