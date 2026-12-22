# This module turns the per-cell manual labels (xgal, size, starry; 1/0, -1 = spurious
# nucleus, dropped) into classes and makes the cytnuc plots (plot_cytnuc_features) split by them.
# Two class schemes:
#   - 4class: xgal x morpho, where morpho = size OR starry
#       normal (0,0), quiescent (1,0), fully senescent (1,1), senescent-like (0,1)
#   - 8class: xgal, size, starry
#       0,0,0 normal | 1,0,0 quiescent
#       1,1,0 type F senescent | 1,0,1 type S senescent | 1,1,1 type W senescent
#       0,1,0 type A sen-like  | 0,0,1 type B sen-like  | 0,1,1 type C sen-like
# Each label file (-l) is one label source (e.g. claude_blind, claude_human_based): its three
# label columns are the ones starting with xgal_, size_ and starry_.
# Input: the cytnuc df (contours_cytnuc.pickle) and one or more label csvs with the same rows
# (to_label_contours_*.csv: image_name, cell_id, nuc_id, ..., label columns)
# Outputs (in -o): classes.csv (labels and classes of every row, for every source) and, per
# <source>/<scheme>/: class_counts.png and the kde, kde_density, violin, scatter and
# multinucleated folders of plot_cytnuc_features
##################################################################
# imports
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf

#################################################################
# globals
CLASSES_4 = {(0, 0): 'Normal',
             (1, 0): 'Quiescent',
             (1, 1): 'Fully Senescent',
             (0, 1): 'Senescent-like'}

CLASSES_8 = {(0, 0, 0): 'Normal',
             (1, 0, 0): 'Quiescent',
             (1, 1, 0): 'Type F Senescent',
             (1, 0, 1): 'Type S Senescent',
             (1, 1, 1): 'Type W Senescent',
             (0, 1, 0): 'Type A Sen-like',
             (0, 0, 1): 'Type B Sen-like',
             (0, 1, 1): 'Type C Sen-like'}

# colours of the 8 classes: senescent subtypes in oranges/browns, sen-like ones in reds/purples
# (Normal, Quiescent and the 4class names keep plot_cytnuc_features' colours)
CLASS_8_COLORS = {'Type F Senescent': '#ff7f0e',
                  'Type S Senescent': '#bcbd22',
                  'Type W Senescent': '#8c564b',
                  'Type A Sen-like': '#d62728',
                  'Type B Sen-like': '#e377c2',
                  'Type C Sen-like': '#9467bd'}

SCHEMES = ('4class', '8class')
LABELS = ('xgal', 'size', 'starry')
SOURCE_KEYS = ['image_name', 'cell_id', 'nuc_id']


#################################################################
# classes
def register_classes() -> None:
    """
    Adds the 8class names and colours to plot_cytnuc_features' group names / colours
    (at runtime only), so every plot shows the classes in the same order and colours
    """
    for name in CLASSES_8.values():
        # names already there (Normal, Quiescent) are not added again, or they'd repeat in the plot order
        if name not in pcf.GROUP_NAMES.values():
            pcf.GROUP_NAMES[name] = name
    pcf.GROUP_COLORS.update(CLASS_8_COLORS)


def get_source_name(label_path: str) -> str:
    """
    to_label_contours_claude_blind.csv -> claude_blind
    """
    name = os.path.splitext(os.path.basename(label_path))[0]

    return name.replace('to_label_contours_', '')


def read_labels(label_path: str) -> pd.DataFrame:
    """
    Returns the source's xgal, size and starry columns (renamed to these names)
    """
    labels_df = pd.read_csv(label_path, encoding='utf-8-sig')
    columns = {}
    for label in LABELS:
        matches = [column for column in labels_df.columns if column.startswith(f'{label}_')]
        if len(matches) != 1:
            raise ValueError(f'{label_path}: expected one {label}_ column, found {matches}')
        columns[matches[0]] = label

    return labels_df[SOURCE_KEYS + list(columns)].rename(columns=columns)


def get_classes(labels_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds morpho (size OR starry), 4class and 8class columns.
    Rows with any label missing or -1 get no class (nan).
    """
    valid = labels_df[list(LABELS)].isin([0, 1]).all(axis=1)
    labels = labels_df[list(LABELS)].where(valid).astype('Int64')
    labels_df['morpho'] = (labels['size'] | labels['starry']).astype('Int64')
    labels_df['4class'] = [CLASSES_4.get((x, m)) if v else None
                           for x, m, v in zip(labels['xgal'], labels_df['morpho'], valid)]
    labels_df['8class'] = [CLASSES_8.get((x, s, t)) if v else None
                           for x, s, t, v in zip(labels['xgal'], labels['size'], labels['starry'], valid)]

    return labels_df


#################################################################
# plots
def get_treatment(image_names: pd.Series) -> pd.Series:
    """
    01_ctr.tif -> ctr
    """
    return image_names.str.split('_').str[1].str.replace('.tif', '', regex=False)


def plot_class_counts(cytnuc_df: pd.DataFrame,
                      scheme: str,
                      output_folder: str,
                      file_format: str
                      ) -> None:
    """
    Cells (one row per cytoplasm) of each class: in total and as share of each treatment
    """
    cyto_df = pcf.get_cyto_df(cytnuc_df)
    order = pcf.get_group_order(cyto_df, scheme)
    palette = pcf.get_group_palette(order)
    counts = cyto_df[scheme].value_counts().reindex(order)
    shares = pd.crosstab(get_treatment(cyto_df['cyto_image_name']), cyto_df[scheme], normalize='index')
    shares = shares.reindex(columns=order).reindex(['ctr', 'tmz50', 'tmz100'])

    fig, (count_ax, share_ax) = plt.subplots(1, 2, figsize=(13, 5))
    count_ax.bar(range(len(order)), counts.to_numpy(), color=[palette[name] for name in order])
    count_ax.set_xticks(range(len(order)), order, rotation=35, ha='right')
    for index, count in enumerate(counts.to_numpy()):
        count_ax.text(index, count, str(count), ha='center', va='bottom', fontsize=8)
    count_ax.set_ylabel('cells')
    count_ax.set_title(f'cells per class ({len(cyto_df)} cytoplasms)')
    shares.plot.bar(stacked=True, color=[palette[name] for name in order], ax=share_ax, rot=0)
    share_ax.set_ylabel('share of the treatment\'s cells')
    share_ax.set_xlabel('')
    share_ax.set_title('classes per treatment')
    share_ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1, 1), loc='upper left')
    pcf.save_fig(fig, output_folder, 'class_counts', file_format)


def make_scheme_plots(cytnuc_df: pd.DataFrame,
                      scheme: str,
                      output_folder: str,
                      file_format: str
                      ) -> None:
    """
    All plot_cytnuc_features plots split by group (correlations don't depend on the
    groups, so they are not repeated), for one source x scheme
    """
    register_classes()
    folders = {name: join(output_folder, name)
               for name in ('kde', 'kde_density', 'violin', 'scatter', 'multinucleated')}
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)

    plot_class_counts(cytnuc_df, scheme, output_folder, file_format)
    cyto_features = pcf.get_features(pcf.get_cyto_df(cytnuc_df), 'cyto_')
    nuc_features = pcf.get_features(cytnuc_df, 'nuc_')
    pcf.plot_distributions(cytnuc_df=cytnuc_df,
                           features=cyto_features + nuc_features,
                           group_column=scheme,
                           kde_folder=folders['kde'],
                           kde_density_folder=folders['kde_density'],
                           violin_folder=folders['violin'],
                           file_format=file_format)
    pcf.plot_scatters(cytnuc_df=cytnuc_df,
                      group_column=scheme,
                      scatter_folder=folders['scatter'],
                      file_format=file_format)
    pcf.plot_multinucleated(cytnuc_df=cytnuc_df,
                            group_column=scheme,
                            multinucleated_folder=folders['multinucleated'],
                            file_format=file_format)
    print(f'{output_folder} done')


#################################################################
# main pipeline
def make_plots(input_df_path: str,
               label_paths: list,
               output_folder: str,
               file_format: str,
               workers: int
               ) -> None:
    """
    Builds the classes of every label source and plots each source x scheme (in parallel)
    """
    register_classes()
    cytnuc_df = pd.read_pickle(input_df_path).reset_index(drop=True)
    os.makedirs(output_folder, exist_ok=True)

    jobs, classes_dfs = [], []
    for label_path in label_paths:
        source = get_source_name(label_path)
        labels_df = get_classes(read_labels(label_path))

        # label csvs are row aligned copies of the pickle: checking it
        same_rows = ((labels_df['image_name'] == cytnuc_df['cyto_image_name']).all()
                     and (labels_df['cell_id'] == cytnuc_df['cyto_index']).all()
                     and (labels_df['nuc_id'] == cytnuc_df['nuc_index']).all())
        if not same_rows:
            raise ValueError(f'{label_path}: rows do not match {input_df_path}')

        classes_dfs.append(labels_df.add_prefix(f'{source}__').rename(
            columns={f'{source}__{key}': key for key in SOURCE_KEYS}).set_index(SOURCE_KEYS))
        for scheme in SCHEMES:
            scheme_df = cytnuc_df.assign(**{scheme: labels_df[scheme]}).dropna(subset=[scheme])
            print(f'{source} {scheme}: {len(scheme_df)} rows, '
                  f'{scheme_df[scheme].value_counts().to_dict()}')
            jobs.append((scheme_df, scheme, join(output_folder, source, scheme), file_format))

    pd.concat(classes_dfs, axis=1).reset_index().to_csv(join(output_folder, 'classes.csv'), index=False)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in [executor.submit(make_scheme_plots, *job) for job in jobs]:
            future.result()

    print(f'output saved to {output_folder}')
    print('plotting complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='plots the cytnuc features split by classes made from manual labels')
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
                        help='defines path to output folder (<source>/<scheme>/ subfolders are created inside it)')
    parser.add_argument('-f', '--file-format',
                        dest='file_format',
                        required=False,
                        default='png',
                        help='defines the plots file format (png, svg, pdf)')
    parser.add_argument('-w', '--workers',
                        dest='workers',
                        required=False,
                        type=int,
                        default=4,
                        help='defines how many source x scheme plot sets are made in parallel')

    return vars(parser.parse_args())


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    make_plots(input_df_path=args_dict['input_dataframe'],
               label_paths=args_dict['label_csvs'],
               output_folder=args_dict['output_folder'],
               file_format=args_dict['file_format'],
               workers=args_dict['workers'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
