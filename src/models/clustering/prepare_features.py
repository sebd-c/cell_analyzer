# This module prepares per-cell feature tables for unsupervised phenotype discovery.
# Steps:
#   1. joins one or more segmentation dfs (one per experiment), adding 'experiment'
#      and a unique 'cell_id' column
#   2. drops features the clustering must NOT see (--drop-regex, by default the
#      brightfield rgb channels, where the x-gal stain lives: clusters should be found
#      from morphology/fluorescence and x-gal used afterwards as external validation)
#   3. rule drops (definitional duplicates, constants, too many NaNs) from feature_selection
#   4. log1p of heavily right-skewed non-negative features, then robust scaling
#      (median / IQR) inside each group of --norm-by (experiment by default), so that
#      acquisition differences between experiments don't become clusters; values are
#      clipped to +-clip to keep outliers from dominating distances
#   5. redundancy reduction with the greedy selection of feature_selection
#   6. batch check: for each cell, the fraction of its k nearest neighbours coming
#      from the same image / experiment, divided by what is expected if cells were
#      mixed at random (1 = well mixed, >> 1 = that grouping dominates the feature space).
#      Computed before (global scaling) and after (per-group scaling) normalization
# Outputs: prepared_features.pickle (metadata + scaled kept features),
# raw_features.pickle (every numeric feature in its original units, for interpretation),
# selected_features.csv (features used downstream), dropped_features.csv,
# batch_check.csv and pca plots colored by experiment before/after normalization
# Note: if experiments differ biologically (e.g. day 2 vs day 6), per-experiment
# normalization also removes that real difference; use --norm-by none to keep it
##################################################################
# imports
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from os.path import normpath
from argparse import ArgumentParser
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.utils.feature_selection import read_df
from src.utils.feature_selection import get_feature_columns
from src.utils.feature_selection import apply_rule_drops
from src.utils.feature_selection import standardize
from src.utils.feature_selection import greedy_selection
from src.utils.feature_selection import describe_dropped

#################################################################
# globals
# brightfield rgb channel features (x-gal stain)
DEFAULT_DROP_REGEX = r'^(red|green|blue)_'

# columns that are positions or object ids, not phenotype
POSITION_COLUMNS = ['cx_coords', 'cy_coords', 'index']

# |skewness| above which non-negative features are log1p transformed
SKEW_THRESHOLD = 1.0

# neighbours used in the batch check
BATCH_K = 15

RANDOM_STATE = 42


#################################################################
# loading
def get_experiment_names(paths: list) -> list:
    """
    Names each input by the part of its path that differs from the other inputs
    (common leading and trailing folders are stripped)
    """
    split_paths = [normpath(path).split('/') for path in paths]
    if len(split_paths) == 1:
        return [split_paths[0][-2] if len(split_paths[0]) > 1 else split_paths[0][0]]

    start = 0
    while all(len(parts) > start + 1 for parts in split_paths) \
            and len({parts[start] for parts in split_paths}) == 1:
        start += 1
    end = 0
    while all(len(parts) > start + end + 1 for parts in split_paths) \
            and len({parts[-1 - end] for parts in split_paths}) == 1:
        end += 1

    return ['/'.join(parts[start:len(parts) - end]) for parts in split_paths]


def load_inputs(paths: list,
                names: list
                ) -> pd.DataFrame:
    """
    Reads and concatenates the input dfs, adding experiment and cell_id columns
    """
    dfs = []
    for path, name in zip(paths, names):
        df = read_df(path)
        df.insert(0, 'experiment', name)
        dfs.append(df)
        print(f'{name}: {len(df)} cells')

    df = pd.concat(dfs, ignore_index=True)

    # cell_id = experiment|image|object index (the same id is given to crops)
    object_ids = df['index'] if 'index' in df.columns else pd.Series(range(len(df)))
    df.insert(0, 'cell_id', [f'{experiment}|{image}|{int(object_id)}'
                             for experiment, image, object_id
                             in zip(df['experiment'], df['image_name'], object_ids)])
    if df['cell_id'].duplicated().any():
        raise ValueError('duplicated cell ids (same experiment, image and object index)')

    return df


#################################################################
# transforms
def log_skewed(df: pd.DataFrame,
               columns: list
               ) -> list:
    """
    log1p (in place) of non-negative features with |skewness| > SKEW_THRESHOLD.
    Returns the transformed columns
    """
    transformed = []
    for column in columns:
        values = df[column].to_numpy(dtype=float)
        valid = values[~np.isnan(values)]
        if valid.size and valid.min() >= 0 and abs(skew(valid)) > SKEW_THRESHOLD:
            df[column] = np.log1p(values)
            transformed.append(column)

    return transformed


def robust_scale(df: pd.DataFrame,
                 columns: list,
                 group_column: str | None,
                 clip: float
                 ) -> pd.DataFrame:
    """
    (x - median) / (IQR / 1.349) inside each group (whole df if group_column is None),
    NaNs imputed with 0 (the group median), clipped to +-clip.
    Groups where a feature has IQR 0 fall back to the global IQR of that feature
    """
    values = df[columns].astype(float)
    global_iqr = (values.quantile(0.75) - values.quantile(0.25)) / 1.349
    global_iqr = global_iqr.replace(0, np.nan).fillna(values.std()).replace(0, 1)

    groups = [np.arange(len(df))] if group_column is None \
        else [np.flatnonzero(df[group_column].to_numpy() == group)
              for group in df[group_column].unique()]

    scaled = pd.DataFrame(index=df.index, columns=columns, dtype=float)
    for rows in groups:
        group_values = values.iloc[rows]
        median = group_values.median()
        iqr = (group_values.quantile(0.75) - group_values.quantile(0.25)) / 1.349
        iqr = iqr.where(iqr > 0, global_iqr)
        scaled.iloc[rows] = ((group_values - median) / iqr).to_numpy()

    return scaled.fillna(0).clip(-clip, clip)


#################################################################
# batch check
def neighbour_enrichment(matrix: np.ndarray,
                         groups: np.ndarray,
                         k: int = BATCH_K
                         ) -> float:
    """
    Mean fraction of each cell's k nearest neighbours sharing its group,
    divided by the fraction expected under random mixing
    """
    if len(np.unique(groups)) < 2 or len(groups) <= k:
        return np.nan

    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(matrix).kneighbors(matrix, return_distance=False)[:, 1:]
    observed = (groups[neighbours] == groups[:, None]).mean()

    # expected: probability that a random other cell is in the same group
    _, counts = np.unique(groups, return_counts=True)
    expected = ((counts * (counts - 1)).sum()) / (len(groups) * (len(groups) - 1))

    return observed / expected


def batch_check(df: pd.DataFrame,
                matrix: np.ndarray,
                stage: str
                ) -> list:
    """
    Neighbour enrichment by experiment (all cells) and by image (inside each experiment)
    """
    rows = [{'stage': stage, 'grouping': 'experiment', 'scope': 'all',
             'n_cells': len(df),
             'enrichment': neighbour_enrichment(matrix, df['experiment'].to_numpy())}]
    for experiment in df['experiment'].unique():
        rows_mask = (df['experiment'] == experiment).to_numpy()
        rows.append({'stage': stage, 'grouping': 'image', 'scope': experiment,
                     'n_cells': int(rows_mask.sum()),
                     'enrichment': neighbour_enrichment(matrix[rows_mask],
                                                        df.loc[rows_mask, 'image_name'].to_numpy())})

    return rows


def plot_pca_by_experiment(matrix: np.ndarray,
                           experiments: np.ndarray,
                           title: str,
                           output_path: str
                           ) -> None:
    """
    First two principal components colored by experiment
    """
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(matrix)

    fig, ax = plt.subplots(figsize=(7, 6))
    for experiment in np.unique(experiments):
        selected = experiments == experiment
        ax.scatter(coords[selected, 0], coords[selected, 1], s=6, alpha=0.6, label=experiment)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title(title)
    ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# main pipeline
def prepare_features(input_paths: list,
                     names: list | None,
                     drop_regex: str,
                     exclude: list,
                     norm_by: str,
                     clip: float,
                     threshold: float,
                     no_selection: bool,
                     max_nan: float,
                     output_folder: str
                     ) -> None:
    """
    Runs the preparation steps, saving the prepared df and the reports
    """
    makedirs(output_folder, exist_ok=True)
    names = names or get_experiment_names(input_paths)
    df = load_inputs(input_paths, names)

    # candidate features
    metadata = exclude + POSITION_COLUMNS + ['experiment', 'cell_id']
    columns = get_feature_columns(df, metadata)
    dropped = []
    if drop_regex:
        regex_dropped = [column for column in columns if re.search(drop_regex, column)]
        columns = [column for column in columns if column not in regex_dropped]
        dropped += [{'feature': column, 'stage': 'regex', 'reason': f'matches {drop_regex}'}
                    for column in regex_dropped]
    columns, rule_dropped = apply_rule_drops(df, columns, max_nan, use_rules=True)
    dropped += rule_dropped
    print(f'\n{len(columns)} features after regex and rule drops ({len(dropped)} dropped)')

    # raw (untransformed) values of every numeric feature, for interpretation in real units
    raw_columns = get_feature_columns(df, metadata)
    df[['cell_id', 'experiment', 'image_name'] + POSITION_COLUMNS[:2] + raw_columns].to_pickle(
        join(output_folder, 'raw_features.pickle'))

    # transforms
    transformed = log_skewed(df, columns)
    print(f'{len(transformed)} skewed features log1p transformed')
    global_scaled = robust_scale(df, columns, None, clip)
    group_column = None if norm_by == 'none' else norm_by
    scaled = robust_scale(df, columns, group_column, clip)

    # redundancy reduction
    if no_selection:
        selected = columns
        selection_rows = [{'feature': column} for column in columns]
    else:
        rank_matrix = standardize(scaled, columns)
        selection_rows, residual, _ = greedy_selection(matrix=rank_matrix,
                                                       columns=columns,
                                                       keep=[],
                                                       prefer=[],
                                                       prefer_tolerance=0.05,
                                                       threshold=threshold)
        selected = [row['feature'] for row in selection_rows]
        dropped += describe_dropped(rank_matrix, residual, columns, selected)
    print(f'{len(selected)} features kept')

    # batch check
    batch_rows = batch_check(df, global_scaled[selected].to_numpy(), 'global scaling')
    batch_rows += batch_check(df, scaled[selected].to_numpy(), f'scaled by {norm_by}')
    batch_df = pd.DataFrame(batch_rows)
    plot_pca_by_experiment(global_scaled[selected].to_numpy(), df['experiment'].to_numpy(),
                           'global scaling', join(output_folder, 'pca_before_norm.png'))
    plot_pca_by_experiment(scaled[selected].to_numpy(), df['experiment'].to_numpy(),
                           f'scaled by {norm_by}', join(output_folder, 'pca_after_norm.png'))

    # saving
    carried = [column for column in df.columns if column not in columns]
    carried = [column for column in carried if pd.api.types.is_scalar(df[column].iloc[0])
               or isinstance(df[column].iloc[0], str)]
    prepared = pd.concat([df[carried], scaled[selected]], axis=1)
    prepared.to_pickle(join(output_folder, 'prepared_features.pickle'))
    selected_df = pd.DataFrame(selection_rows)
    selected_df['log1p'] = selected_df['feature'].isin(transformed)
    selected_df.to_csv(join(output_folder, 'selected_features.csv'), index=False)
    pd.DataFrame(dropped).to_csv(join(output_folder, 'dropped_features.csv'), index=False)
    batch_df.to_csv(join(output_folder, 'batch_check.csv'), index=False)

    # console digest
    print('\nbatch check (neighbour enrichment, 1 = well mixed):')
    print(batch_df.to_string(index=False, float_format='%.2f'))
    print('\nimage-level enrichment well above 1 after normalization means cells cluster '
          'by image: check illumination/segmentation of those images before clustering')
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'prepares per-cell feature tables (selection, normalization, batch check) for clustering'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-dfs',
                        dest='input_dfs',
                        required=True,
                        nargs='+',
                        help='paths to segmentation dfs (.pickle or .csv), one per experiment')
    parser.add_argument('-n', '--names',
                        dest='names',
                        required=False,
                        nargs='+',
                        default=None,
                        help='experiment names, in the same order as the inputs '
                             '(default: the differing part of the input paths)')
    parser.add_argument('-d', '--drop-regex',
                        dest='drop_regex',
                        required=False,
                        default=DEFAULT_DROP_REGEX,
                        help='regex of features the clustering must not see '
                             f'(default "{DEFAULT_DROP_REGEX}": brightfield rgb / x-gal; "" keeps all)')
    parser.add_argument('-e', '--exclude',
                        dest='exclude',
                        required=False,
                        nargs='*',
                        default=['label'],
                        help='numeric metadata columns carried but not used as features (e.g. label)')
    parser.add_argument('--norm-by',
                        dest='norm_by',
                        required=False,
                        default='experiment',
                        choices=['experiment', 'image_name', 'none'],
                        help='group inside which features are robust scaled')
    parser.add_argument('--clip',
                        dest='clip',
                        required=False,
                        type=float,
                        default=5.0,
                        help='scaled values are clipped to +-clip')
    parser.add_argument('-t', '--threshold',
                        dest='threshold',
                        required=False,
                        type=float,
                        default=0.95,
                        help='redundancy threshold (R2) of the greedy selection')
    parser.add_argument('--no-selection',
                        dest='no_selection',
                        action='store_true',
                        help='skips the redundancy reduction')
    parser.add_argument('--max-nan',
                        dest='max_nan',
                        required=False,
                        type=float,
                        default=0.2,
                        help='features with more than this fraction of NaNs are dropped')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain the prepared df and the reports')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    prepare_features(input_paths=args_dict['input_dfs'],
                     names=args_dict['names'],
                     drop_regex=args_dict['drop_regex'],
                     exclude=args_dict['exclude'],
                     norm_by=args_dict['norm_by'],
                     clip=args_dict['clip'],
                     threshold=args_dict['threshold'],
                     no_selection=args_dict['no_selection'],
                     max_nan=args_dict['max_nan'],
                     output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
