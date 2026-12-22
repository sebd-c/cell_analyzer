# This module makes seaborn jointplots (scatter + kde marginals per class) of pairs of
# morphological and textural features, coloured by the classes made from the manual labels
# (plot_label_classes: 4class and 8class, one set per label source).
# Feature sets (19 each, as in outputs/jointplots):
#   - <compartment>_morph: the morphological features (plot_cytnuc_features.MORPHO_FEATURES)
#   - <compartment>_texture: the grayscale texture features (glcm at distance 3, lbp, local)
# Folders (as in outputs/jointplots):
#   - within a set (e.g. cyto_morph): every pair once (171 plots)
#   - between two sets (e.g. cyto_morph__x__nuc_texture): every feature x every feature (361 plots)
# Plots with only cytoplasmic features use one row per cytoplasm, the others one row per
# nucleus. Axes are in log scale when plot_cytnuc_features.use_log_scale says so.
# Input: the cytnuc df and the label csvs (as in plot_label_classes)
# Outputs (in -o): <source>/<scheme>/<set or set__x__set>/<x>_x_<y>.png
##################################################################
# imports
import os
import itertools
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf
from src.plotters.plot_label_classes import SCHEMES
from src.plotters.plot_label_classes import register_classes
from src.plotters.plot_label_classes import get_source_name
from src.plotters.plot_label_classes import read_labels
from src.plotters.plot_label_classes import get_classes

#################################################################
# globals
TEXTURE_FEATURES = (['grayscale_glcm_' + name + '_d3' for name in
                     ('ASM', 'contrast', 'correlation', 'dissimilarity', 'energy', 'entropy', 'homogeneity')] +
                    ['grayscale_lbp_' + name for name in
                     ('asm', 'energy', 'entropy', 'kurtosis', 'mean_code', 'skewness', 'var_code')] +
                    ['grayscale_local_' + name for name in
                     ('entropy_mean', 'entropy_std', 'gradient_mean', 'gradient_std', 'mean_std')])

FEATURE_SETS = {f'{compartment}_{kind}': [f'{compartment}_{feature}' for feature in features]
                for compartment in ('cyto', 'nuc')
                for kind, features in (('morph', pcf.MORPHO_FEATURES), ('texture', TEXTURE_FEATURES))}


#################################################################
# plots
def get_pairs() -> list:
    """
    [(folder, [(x, y)...])]: every pair within each set and every feature x feature between sets
    """
    pairs = [(name, list(itertools.combinations(features, 2))) for name, features in FEATURE_SETS.items()]
    pairs += [(f'{name_x}__x__{name_y}', list(itertools.product(FEATURE_SETS[name_x], FEATURE_SETS[name_y])))
              for name_x, name_y in itertools.combinations(FEATURE_SETS, 2)]

    return pairs


def draw_jointplot(plot_df: pd.DataFrame,
                   x_feature: str,
                   y_feature: str,
                   class_column: str,
                   output_path: str
                   ) -> None:
    """
    Scatter coloured by class with filled kde marginals (each class normalised on its own)
    """
    order = pcf.get_group_order(plot_df, class_column)
    palette = pcf.get_group_palette(order)
    counts = plot_df[class_column].value_counts()
    plot_df = plot_df.assign(**{class_column: plot_df[class_column].map(lambda name: f'{name} (n={counts[name]})')})
    hue_order = [f'{name} (n={counts[name]})' for name in order]
    palette = {f'{name} (n={counts[name]})': color for name, color in palette.items()}

    grid = sns.JointGrid(data=plot_df, x=x_feature, y=y_feature, hue=class_column,
                         hue_order=hue_order, palette=palette, height=6.5)
    x_log = pcf.use_log_scale(plot_df[x_feature], x_feature)
    y_log = pcf.use_log_scale(plot_df[y_feature], y_feature)
    # log axes set before plotting, so the marginal kdes are computed in log space
    if x_log:
        grid.ax_joint.set_xscale('log')
    if y_log:
        grid.ax_joint.set_yscale('log')
    grid.plot_joint(sns.scatterplot, s=14, alpha=0.6, linewidth=0)
    # marginal kdes clipped to the observed range, so they don't spill past impossible values
    # (e.g. solidity > 1 or areas < 0)
    # (on log axes seaborn computes the kde in log10 units, so the clip is given in them too)
    for axis, feature, marginal_ax, log in (('x', x_feature, grid.ax_marg_x, x_log),
                                            ('y', y_feature, grid.ax_marg_y, y_log)):
        clip = (plot_df[feature].min(), plot_df[feature].max())
        clip = tuple(np.log10(clip)) if log else clip
        sns.kdeplot(data=plot_df, hue=class_column, hue_order=hue_order, palette=palette,
                    clip=clip, fill=True, common_norm=False,
                    alpha=0.25, warn_singular=False, legend=False, ax=marginal_ax, **{axis: feature})
    grid.ax_joint.set_xlabel(pcf.get_axis_label(x_feature) + (' (log)' if x_log else ''))
    grid.ax_joint.set_ylabel(pcf.get_axis_label(y_feature) + (' (log)' if y_log else ''))
    grid.ax_joint.legend(fontsize=7, markerscale=1.2, loc='best', framealpha=0.8)
    grid.figure.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close(grid.figure)


def plot_folder(cytnuc_df: pd.DataFrame,
                class_column: str,
                pairs: list,
                output_folder: str
                ) -> str:
    """
    All jointplots of one folder (one source x scheme x feature set pair)
    """
    register_classes()
    os.makedirs(output_folder, exist_ok=True)
    cyto_df = pcf.get_cyto_df(cytnuc_df)
    for x_feature, y_feature in pairs:
        cyto_only = x_feature.startswith('cyto_') and y_feature.startswith('cyto_')
        plot_df = (cyto_df if cyto_only else cytnuc_df)[[x_feature, y_feature, class_column]]
        draw_jointplot(plot_df, x_feature, y_feature, class_column,
                       join(output_folder, f'{x_feature}_x_{y_feature}.png'))

    return output_folder


#################################################################
# main pipeline
def make_jointplots(input_df_path: str,
                    label_paths: list,
                    output_folder: str,
                    workers: int
                    ) -> None:
    """
    Jointplots of every source x scheme x folder, folders in parallel
    """
    register_classes()
    cytnuc_df = pd.read_pickle(input_df_path).reset_index(drop=True)
    missing = [feature for features in FEATURE_SETS.values() for feature in features if feature not in cytnuc_df]
    if missing:
        raise ValueError(f'features missing from the df: {missing}')

    jobs = []
    for label_path in label_paths:
        source = get_source_name(label_path)
        labels_df = get_classes(read_labels(label_path))
        for scheme in SCHEMES:
            scheme_df = cytnuc_df.assign(**{scheme: labels_df[scheme]}).dropna(subset=[scheme])
            for folder, pairs in get_pairs():
                jobs.append((scheme_df, scheme, pairs, join(output_folder, source, scheme, folder)))

    total = sum(len(job[2]) for job in jobs)
    print(f'{len(jobs)} folders, {total} jointplots')
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(plot_folder, *job) for job in jobs]
        for index, future in enumerate(futures, 1):
            print(f'{index}/{len(jobs)} {future.result()}', flush=True)

    print(f'output saved to {output_folder}')
    print('plotting complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='jointplots of morphological and textural features by label classes')
    parser.add_argument('-i', '--input-dataframe',
                        dest='input_dataframe',
                        required=True,
                        help='defines path to input cytnuc pickle (contours_cytnuc.pickle)')
    parser.add_argument('-l', '--label-csvs',
                        dest='label_csvs',
                        required=True,
                        nargs='+',
                        help='defines paths to label csvs (to_label_contours_<source>.csv), one per label source')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder (<source>/<scheme>/<folder>/ are created inside it)')
    parser.add_argument('-w', '--workers',
                        dest='workers',
                        required=False,
                        type=int,
                        default=8,
                        help='defines how many folders are plotted in parallel')

    return vars(parser.parse_args())


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    make_jointplots(input_df_path=args_dict['input_dataframe'],
                    label_paths=args_dict['label_csvs'],
                    output_folder=args_dict['output_folder'],
                    workers=args_dict['workers'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
