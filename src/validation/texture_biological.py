# This module checks if texture features carry biological information,
# once the human labels (e.g. xgal positive/negative, senescent morphology) are available.
# For each texture feature it reports:
#   - within-image AUC: how well the feature separates positive from negative cells
#     of the SAME image, pooled over images (images with only one class are skipped),
#     so differences of staining/illumination between images can't create the separation
#   - adjusted AUC: the same, after removing size and brightness from the feature
#     (residualized on area and the intensity of its compartment/channel),
#     i.e. what texture tells beyond the cell being big or dark
#   - permutation p-values (labels shuffled within each image) with Benjamini-Hochberg correction
# AUC 0.5 = no information, 1 = higher in positives, 0 = lower in positives.
# The AUC of area and intensity alone are reported as baselines
##################################################################
# imports
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from scipy.stats import rankdata
from scipy.stats import false_discovery_control
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.validation._validation_utils import read_df
from src.validation._validation_utils import get_texture_columns
from src.validation._validation_utils import get_reference_columns
from src.validation._validation_utils import residualize


#################################################################
# within-image AUC with permutations
def get_permuted_labels(labels: np.ndarray,
                        groups: np.ndarray,
                        n_permutations: int,
                        rng: np.random.Generator
                        ) -> np.ndarray:
    """
    Returns a (n_cells, n_permutations + 1) matrix of labels shuffled within each group,
    the first column being the observed labels.
    The same permutations are used for every feature.
    """
    permuted = np.empty((len(labels), n_permutations + 1), dtype=np.int8)
    permuted[:, 0] = labels
    for group in np.unique(groups):
        group_index = np.where(groups == group)[0]
        for permutation in range(1, n_permutations + 1):
            permuted[group_index, permutation] = rng.permutation(labels[group_index])

    return permuted


def within_group_auc(values: np.ndarray,
                     groups: np.ndarray,
                     permuted_labels: np.ndarray
                     ) -> np.ndarray:
    """
    Pooled within-group AUC (sum of mann-whitney U over groups / sum of n_pos * n_neg),
    for every column of permuted_labels. Cells with NaN values are dropped.
    """
    u_total = np.zeros(permuted_labels.shape[1])
    pairs_total = 0
    for group in np.unique(groups):
        group_mask = (groups == group) & ~np.isnan(values)
        group_labels = permuted_labels[group_mask]
        n_pos = int(group_labels[:, 0].sum())
        n_neg = int(group_mask.sum()) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(values[group_mask])
        u_total += ranks @ group_labels - n_pos * (n_pos + 1) / 2
        pairs_total += n_pos * n_neg

    if pairs_total == 0:
        return np.full(permuted_labels.shape[1], np.nan)

    return u_total / pairs_total


def auc_and_p(values: np.ndarray,
              groups: np.ndarray,
              permuted_labels: np.ndarray
              ) -> tuple:
    """
    Observed AUC and two-sided permutation p-value
    """
    aucs = within_group_auc(values, groups, permuted_labels)
    observed = aucs[0]
    null = aucs[1:]
    p_value = (1 + np.sum(np.abs(null - 0.5) >= abs(observed - 0.5))) / (1 + len(null))

    return float(observed), float(p_value)


#################################################################
# main analysis
def run_biological(df_path: str,
                   label_column: str,
                   positive: list,
                   negative: list | None,
                   group_column: str,
                   features: str,
                   n_permutations: int,
                   seed: int,
                   output_folder: str
                   ) -> None:
    """
    Computes raw and size/brightness adjusted within-image AUCs for every texture feature
    """
    makedirs(output_folder, exist_ok=True)
    rng = np.random.default_rng(seed)

    df = read_df(df_path)

    # binary label, labels as strings so numeric and text labels work the same way
    label_values = df[label_column].astype(str)
    is_positive = label_values.isin(positive)
    is_negative = label_values.isin(negative) if negative else ~is_positive
    df = df[is_positive | is_negative].reset_index(drop=True)
    labels = is_positive[is_positive | is_negative].to_numpy().astype(np.int8)
    groups = df[group_column].astype(str).to_numpy()
    print(f'\n{labels.sum()} positive and {(1 - labels).sum()} negative cells, '
          f'{len(np.unique(groups))} groups')

    permuted_labels = get_permuted_labels(labels, groups, n_permutations, rng)

    if features == 'all':
        columns = get_texture_columns(df)
    else:
        columns = [column.strip() for column in features.split(',')]

    # baselines: size and brightness alone
    baseline_columns = sorted({reference for column in columns
                               for reference in get_reference_columns(df, column)})
    baseline_rows = []
    for column in baseline_columns:
        auc, p_value = auc_and_p(df[column].to_numpy(dtype=float), groups, permuted_labels)
        baseline_rows.append({'feature': column, 'auc': auc, 'p_value': p_value})
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(join(output_folder, 'baseline_auc.csv'), index=False)

    rows = []
    for column_index, column in enumerate(columns, 1):
        print_progress_message(base_string='testing feature #INDEX# of #TOTAL#',
                               index=column_index,
                               total=len(columns))
        auc_raw, p_raw = auc_and_p(df[column].to_numpy(dtype=float), groups, permuted_labels)

        references = get_reference_columns(df, column)
        residuals, r2 = residualize(df, column, references)
        auc_adjusted, p_adjusted = auc_and_p(residuals, groups, permuted_labels)

        rows.append({'feature': column,
                     'references': ','.join(references),
                     'r2_size_brightness': r2,
                     'auc_raw': auc_raw,
                     'p_raw': p_raw,
                     'auc_adjusted': auc_adjusted,
                     'p_adjusted': p_adjusted})

    results_df = pd.DataFrame(rows)
    results_df['fdr_raw'] = false_discovery_control(results_df['p_raw'])
    results_df['fdr_adjusted'] = false_discovery_control(results_df['p_adjusted'])
    results_df['effect_adjusted'] = (results_df['auc_adjusted'] - 0.5).abs()
    results_df = results_df.sort_values('effect_adjusted', ascending=False).drop(columns='effect_adjusted')
    results_df.to_csv(join(output_folder, 'texture_biological.csv'), index=False)

    plot_results(results_df, output_folder)

    # console digest
    print('\nbaselines (size/brightness alone):')
    print(baseline_df.round(4).to_string(index=False))
    print('\ntop features by adjusted AUC:')
    print(results_df.head(20)[['feature', 'auc_raw', 'fdr_raw', 'auc_adjusted', 'fdr_adjusted']]
          .round(4).to_string(index=False))

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


def plot_results(results_df: pd.DataFrame,
                 output_folder: str
                 ) -> None:
    """
    Raw vs adjusted AUC, one dot per feature, filled if adjusted fdr < 0.05
    """
    significant = results_df['fdr_adjusted'] < 0.05

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(results_df.loc[~significant, 'auc_raw'], results_df.loc[~significant, 'auc_adjusted'],
               s=14, facecolors='none', edgecolors='grey', label='adjusted fdr >= 0.05')
    ax.scatter(results_df.loc[significant, 'auc_raw'], results_df.loc[significant, 'auc_adjusted'],
               s=14, color='tab:red', label='adjusted fdr < 0.05')
    ax.axhline(0.5, color='grey', lw=0.5)
    ax.axvline(0.5, color='grey', lw=0.5)
    ax.plot([0, 1], [0, 1], color='grey', lw=0.5, ls='--')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('within-image AUC (raw feature)')
    ax.set_ylabel('within-image AUC (size/brightness removed)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(join(output_folder, 'texture_biological.png'), dpi=150)
    plt.close(fig)


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'tests texture features against human labels, within images'

    parser = ArgumentParser(description=description)

    parser.add_argument('-i', '--input-df',
                        dest='input_df',
                        required=True,
                        help='defines path to labeled features df (.pickle or .csv)')

    parser.add_argument('-l', '--label-column',
                        dest='label_column',
                        required=True,
                        help='defines label column (e.g. cons_xgal, cons_morph_status, label)')

    parser.add_argument('-P', '--positive',
                        dest='positive',
                        required=False,
                        default='1',
                        help='comma separated label values counted as positive (e.g. "1" or "2,3")')

    parser.add_argument('-N', '--negative',
                        dest='negative',
                        required=False,
                        default=None,
                        help='comma separated label values counted as negative (default: all the others)')

    parser.add_argument('-g', '--group-column',
                        dest='group_column',
                        required=False,
                        default='cyto_image_name',
                        help='defines column grouping cells of the same image')

    parser.add_argument('-f', '--features',
                        dest='features',
                        required=False,
                        default='all',
                        help='comma separated feature columns, or "all" for every texture column')

    parser.add_argument('-n', '--permutations',
                        dest='permutations',
                        required=False,
                        type=int,
                        default=1000,
                        help='defines number of within-image label permutations')

    parser.add_argument('-s', '--seed',
                        dest='seed',
                        required=False,
                        type=int,
                        default=0,
                        help='defines random seed')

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

    run_biological(df_path=args_dict['input_df'],
                   label_column=args_dict['label_column'],
                   positive=args_dict['positive'].split(','),
                   negative=args_dict['negative'].split(',') if args_dict['negative'] else None,
                   group_column=args_dict['group_column'],
                   features=args_dict['features'],
                   n_permutations=args_dict['permutations'],
                   seed=args_dict['seed'],
                   output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
