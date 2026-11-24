# This module reduces redundant features (morphometric, intensity and texture)
# while keeping as much information as possible.
# Steps:
#   1. rule drops: features that are a mathematical copy of another one
#      (lbp/glcm energy = sqrt(ASM), mean/sum/int_density vs median), constant
#      features and features with too many missing values
#   2. greedy selection (column subset selection, as a pivoted QR): features are
#      rank-gaussianized and standardized, then at each step the feature with the most
#      variance NOT yet explained by the already kept features is added, until every
#      dropped feature is at least --threshold (R2) linearly predictable from the kept ones.
#      Features given in --keep are always kept first, and among candidates almost as
#      informative as the best one (within --prefer-tolerance), the ones matching
#      --prefer are picked (e.g. red channel)
# Outputs: the list of kept features (in selection order, with cumulative variance kept),
# the dropped features (with their R2 from the kept ones and the kept feature that best
# represents them), the information curve and the reduced df
# Image and treatment are not used: only morphometric, intensity and texture features enter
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
from argparse import ArgumentParser
from scipy.stats import norm
from scipy.stats import rankdata
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters

#################################################################
# globals
# columns that are identifiers, not features
ID_KEYS = ('image_name', '_index', 'coords', 'contour')

# definitional duplicates: (regex of the dropped column, why)
RULE_DROPS = [(r'_lbp_energy$', 'sqrt of lbp_asm'),
              (r'_glcm_energy_d\d+$', 'sqrt of glcm_ASM'),
              (r'_(grayscale|red|green|blue)_mean$', 'median is kept instead (non gaussian intensities)'),
              (r'_(grayscale|red|green|blue)_sum$', 'median x area'),
              (r'_(grayscale|red|green|blue)_int_density$', 'sum / area, same ranking as mean')]


#################################################################
# loading and cleaning
def read_df(df_path: str) -> pd.DataFrame:
    """
    Reads a pickle or csv df
    """
    if df_path.endswith('.csv'):
        return pd.read_csv(df_path)

    return pd.read_pickle(df_path)


def get_feature_columns(df: pd.DataFrame,
                        exclude: list
                        ) -> list:
    """
    Numeric columns that are not identifiers nor explicitly excluded (labels, metadata)
    """
    return [column for column in df.columns
            if pd.api.types.is_numeric_dtype(df[column])
            and not any(key in column for key in ID_KEYS)
            and column not in exclude]


def apply_rule_drops(df: pd.DataFrame,
                     columns: list,
                     max_nan: float,
                     use_rules: bool
                     ) -> tuple:
    """
    Removes definitional duplicates, constant columns and columns with too many NaNs.
    Returns (remaining columns, list of dropped row dicts)
    """
    dropped = []
    remaining = []
    for column in columns:
        reason = None
        if use_rules:
            reason = next((why for pattern, why in RULE_DROPS if re.search(pattern, column)), None)
        if reason is None and df[column].isna().mean() > max_nan:
            reason = f'more than {max_nan:.0%} missing values'
        if reason is None and df[column].nunique(dropna=True) < 2:
            reason = 'constant'

        if reason is None:
            remaining.append(column)
        else:
            dropped.append({'feature': column, 'stage': 'rule', 'reason': reason})

    return remaining, dropped


def standardize(df: pd.DataFrame,
                columns: list
                ) -> np.ndarray:
    """
    Rank-gaussianizes and standardizes features, so skewed features and outliers
    don't dominate. Missing values are set to 0 (the center) after standardizing.
    """
    matrix = np.empty((len(df), len(columns)))
    for column_index, column in enumerate(columns):
        values = df[column].to_numpy(dtype=float)
        valid = ~np.isnan(values)
        scores = np.zeros(len(values))
        scores[valid] = norm.ppf((rankdata(values[valid]) - 0.5) / valid.sum())
        scores[valid] = (scores[valid] - scores[valid].mean()) / (scores[valid].std() + 1e-12)
        matrix[:, column_index] = scores

    return matrix


#################################################################
# greedy selection
def greedy_selection(matrix: np.ndarray,
                     columns: list,
                     keep: list,
                     prefer: list,
                     prefer_tolerance: float,
                     threshold: float
                     ) -> tuple:
    """
    Greedy column subset selection: at each step, picks the feature whose unexplained part
    explains the most of the remaining (unexplained) variance of ALL features,
    then removes that part from every feature (Gram-Schmidt).
    Stops when every non-selected feature has R2 >= threshold from the selected ones.
    Returns (selection rows, residual matrix, history rows)
    """
    residual = matrix.copy()
    total_variance = (matrix ** 2).sum(axis=0)
    # gram matrix of the residuals, updated after each pick
    gram = residual.T @ residual
    selected = []
    selection_rows = []
    history = []

    def matches(column, patterns):
        return any(pattern in column for pattern in patterns)

    forced = [index for index, column in enumerate(columns) if matches(column, keep)]

    while True:
        residual_variance = (residual ** 2).sum(axis=0)
        r2 = 1 - residual_variance / total_variance
        not_selected = np.setdiff1d(np.arange(len(columns)), selected)
        worst_r2 = r2[not_selected].min() if len(not_selected) else 1.0

        history.append({'n_selected': len(selected),
                        'variance_kept': 1 - residual_variance.sum() / total_variance.sum(),
                        'worst_dropped_r2': worst_r2})

        pending_forced = [index for index in forced if index not in selected]
        if not pending_forced and worst_r2 >= threshold:
            break
        if len(not_selected) == 0:
            break

        if pending_forced:
            pick = pending_forced[0]
            reason = 'forced (--keep)'
        else:
            # primary criterion: the least explained feature (fraction of its variance not yet explained),
            # which is what brings the worst dropped R2 above the threshold with fewer features
            diagonal = np.diag(gram)
            unexplained = np.where(np.isin(np.arange(len(columns)), selected), -1, diagonal / total_variance)
            near_best = np.where(unexplained >= (1 - prefer_tolerance) * unexplained.max())[0]

            # tie-break: variance of ALL features explained by each candidate's unexplained part,
            # so among near ties the most informative feature is taken
            scores = (gram[:, near_best] ** 2).sum(axis=0) / np.maximum(diagonal[near_best], 1e-12)
            best_index = int(near_best[np.argmax(scores)])
            preferred = [index for index, score in zip(near_best, scores) if matches(columns[index], prefer)]
            if preferred:
                pick = max(preferred, key=lambda index: scores[list(near_best).index(index)])
            else:
                pick = best_index
            reason = 'preferred (--prefer)' if pick != best_index else 'least explained, most informative'

        # unexplained part of the picked feature, used to clean every other feature
        direction = residual[:, pick].copy()
        norm_value = np.linalg.norm(direction)
        selected.append(pick)
        selection_rows.append({'feature': columns[pick],
                               'order': len(selected),
                               'reason': reason,
                               'new_information': residual_variance[pick] / total_variance[pick]})
        if norm_value < 1e-9:
            continue
        direction /= norm_value
        projection = direction @ residual
        residual -= np.outer(direction, projection)
        gram -= np.outer(projection, projection)

    # cumulative variance kept after each selection (history[i + 1] is after i + 1 picks)
    for row_index, row in enumerate(selection_rows):
        row['variance_kept_cumulative'] = history[row_index + 1]['variance_kept']

    return selection_rows, residual, history


def describe_dropped(matrix: np.ndarray,
                     residual: np.ndarray,
                     columns: list,
                     selected_names: list
                     ) -> list:
    """
    For each non-selected feature: R2 from the selected ones and
    the selected feature with the highest absolute correlation to it
    """
    total_variance = (matrix ** 2).sum(axis=0)
    r2 = 1 - (residual ** 2).sum(axis=0) / total_variance
    selected_index = [columns.index(name) for name in selected_names]
    correlations = np.corrcoef(matrix, rowvar=False)

    rows = []
    for index, column in enumerate(columns):
        if column in selected_names:
            continue
        best = selected_index[int(np.argmax(np.abs(correlations[index, selected_index])))] if selected_index else None
        rows.append({'feature': column,
                     'stage': 'redundant',
                     'reason': 'predictable from kept features',
                     'r2_from_kept': r2[index],
                     'represented_by': columns[best] if best is not None else None,
                     'correlation_with_representative': correlations[index, best] if best is not None else np.nan})

    return rows


def plot_curve(history: list,
               threshold: float,
               output_path: str
               ) -> None:
    """
    Information kept vs number of selected features
    """
    history_df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history_df['n_selected'], history_df['variance_kept'], label='total variance kept')
    ax.plot(history_df['n_selected'], history_df['worst_dropped_r2'].clip(lower=0), label='worst dropped feature R2')
    ax.axhline(threshold, color='grey', ls='--', lw=0.8, label=f'threshold {threshold}')
    ax.set_xlabel('number of kept features')
    ax.set_ylabel('fraction')
    ax.set_ylim(0, 1.01)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# main analysis
def run_selection(df_path: str,
                  threshold: float,
                  keep: list,
                  prefer: list,
                  prefer_tolerance: float,
                  exclude: list,
                  max_nan: float,
                  use_rules: bool,
                  output_folder: str
                  ) -> None:
    """
    Runs rule drops and greedy selection, saving the reports and the reduced df
    """
    makedirs(output_folder, exist_ok=True)
    df = read_df(df_path)

    columns = get_feature_columns(df, exclude)
    print(f'\n{len(columns)} candidate features')

    columns, rule_dropped = apply_rule_drops(df, columns, max_nan, use_rules)
    print(f'{len(rule_dropped)} dropped by rules, {len(columns)} enter the selection')

    matrix = standardize(df, columns)
    selection_rows, residual, history = greedy_selection(matrix=matrix,
                                                         columns=columns,
                                                         keep=keep,
                                                         prefer=prefer,
                                                         prefer_tolerance=prefer_tolerance,
                                                         threshold=threshold)
    selected_names = [row['feature'] for row in selection_rows]
    redundant_rows = describe_dropped(matrix, residual, columns, selected_names)

    selected_df = pd.DataFrame(selection_rows)
    dropped_df = pd.DataFrame(rule_dropped + redundant_rows)
    selected_df.to_csv(join(output_folder, 'selected_features.csv'), index=False)
    dropped_df.to_csv(join(output_folder, 'dropped_features.csv'), index=False)
    pd.DataFrame(history).to_csv(join(output_folder, 'selection_curve.csv'), index=False)
    plot_curve(history, threshold, join(output_folder, 'selection_curve.png'))

    # reduced df: identifiers + excluded columns (labels, metadata) + selected features
    carried = [column for column in df.columns
               if any(key in column for key in ID_KEYS) or column in exclude]
    df[carried + selected_names].to_pickle(join(output_folder, 'selected_features_df.pickle'))

    # console digest
    final = history[-1]
    print(f'\n{len(selected_names)} features kept: '
          f'{final["variance_kept"]:.1%} of total variance, '
          f'every dropped feature R2 >= {final["worst_dropped_r2"]:.3f}')
    family = selected_df['feature'].str.extract(r'_(lbp|glcm|local|spot)_')[0].fillna('morpho/intensity')
    print('\nkept features per family:')
    print(family.value_counts().to_string())

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'removes redundant features keeping a target amount of information'

    parser = ArgumentParser(description=description)

    parser.add_argument('-i', '--input-df',
                        dest='input_df',
                        required=True,
                        help='defines path to features df (.pickle or .csv)')

    parser.add_argument('-t', '--threshold',
                        dest='threshold',
                        required=False,
                        type=float,
                        default=0.95,
                        help='every dropped feature must be at least this R2 predictable '
                             'from the kept ones (default 0.95)')

    parser.add_argument('-k', '--keep',
                        dest='keep',
                        required=False,
                        default='',
                        help='comma separated column names (or parts of names) always kept')

    parser.add_argument('-p', '--prefer',
                        dest='prefer',
                        required=False,
                        default='_red_',
                        help='comma separated parts of names preferred when almost as informative '
                             'as the best candidate (default: _red_)')

    parser.add_argument('--prefer-tolerance',
                        dest='prefer_tolerance',
                        required=False,
                        type=float,
                        default=0.05,
                        help='a preferred candidate can be picked if its new information is within '
                             'this fraction of the best candidate (default 0.05)')

    parser.add_argument('-e', '--exclude',
                        dest='exclude',
                        required=False,
                        default='',
                        help='comma separated numeric columns that are not features (labels, metadata), '
                             'carried to the output df but not used')

    parser.add_argument('--max-nan',
                        dest='max_nan',
                        required=False,
                        type=float,
                        default=0.2,
                        help='drops features with more than this fraction of missing values')

    parser.add_argument('--no-rules',
                        dest='no_rules',
                        action='store_true',
                        help='skips the definitional duplicates drops')

    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')

    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function


def main():
    """Runs main code."""
    args_dict = get_args_dict()

    print_execution_parameters(params_dict=args_dict)

    enter_to_continue()

    def split(value):
        return [part.strip() for part in value.split(',') if part.strip()]

    run_selection(df_path=args_dict['input_df'],
                  threshold=args_dict['threshold'],
                  keep=split(args_dict['keep']),
                  prefer=split(args_dict['prefer']),
                  prefer_tolerance=args_dict['prefer_tolerance'],
                  exclude=split(args_dict['exclude']),
                  max_nan=args_dict['max_nan'],
                  use_rules=not args_dict['no_rules'],
                  output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
