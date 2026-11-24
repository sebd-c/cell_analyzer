# This module scores the blind ratings exported by texture_montage.py (blind mode).
# For each feature it reports how often the rater picked the cell with the high value.
#   - agreement ~1: the feature increases with the property asked (e.g. granularity)
#   - agreement ~0: the feature decreases with it (e.g. homogeneity vs granularity)
#   - agreement ~0.5: the rater can't see what the feature measures
# A two-sided binomial test against 0.5 is used, with Benjamini-Hochberg correction.
# Several answer sheets (raters) can be given, and the agreement between raters is reported
##################################################################
# imports
import numpy as np
import pandas as pd
from os import makedirs
from os.path import join
from os.path import basename
from argparse import ArgumentParser
from scipy.stats import binomtest
from scipy.stats import false_discovery_control
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters


#################################################################
# scoring
def read_answers(answers_path: str) -> pd.DataFrame:
    """
    Reads an answer sheet, keeping only valid A/B answers
    """
    answers_df = pd.read_csv(answers_path)
    answers_df['answer'] = answers_df['answer'].astype(str).str.strip().str.upper()
    answers_df = answers_df[answers_df['answer'].isin(['A', 'B'])]
    answers_df['rater'] = basename(answers_path)

    return answers_df[['pair_id', 'rater', 'answer']]


def score_ratings(key_path: str,
                  answers_paths: list,
                  output_folder: str
                  ) -> None:
    """
    Scores each rater and all raters pooled, per feature
    """
    makedirs(output_folder, exist_ok=True)
    key_df = pd.read_csv(key_path)

    answers_df = pd.concat([read_answers(path) for path in answers_paths], ignore_index=True)
    merged_df = answers_df.merge(key_df[['pair_id', 'feature', 'high_side']], on='pair_id')
    merged_df['picked_high'] = merged_df['answer'] == merged_df['high_side']

    rows = []
    for rater, rater_df in list(merged_df.groupby('rater')) + [('pooled', merged_df)]:
        for feature, feature_df in rater_df.groupby('feature'):
            n = len(feature_df)
            hits = int(feature_df['picked_high'].sum())
            rows.append({'rater': rater,
                         'feature': feature,
                         'n_pairs': n,
                         'agreement': hits / n,
                         'p_value': binomtest(hits, n, 0.5).pvalue})

    scores_df = pd.DataFrame(rows)
    scores_df['p_fdr'] = np.nan
    for rater, rater_index in scores_df.groupby('rater').groups.items():
        scores_df.loc[rater_index, 'p_fdr'] = false_discovery_control(scores_df.loc[rater_index, 'p_value'])
    scores_df = scores_df.sort_values(['rater', 'p_value'])
    scores_df.to_csv(join(output_folder, 'blind_scores.csv'), index=False)

    # agreement between raters, on the pairs they all answered
    raters = merged_df['rater'].unique()
    if len(raters) > 1:
        wide_df = merged_df.pivot(index='pair_id', columns='rater', values='answer').dropna()
        agreement_rows = []
        for i, rater_a in enumerate(raters):
            for rater_b in raters[i + 1:]:
                agreement_rows.append({'rater_a': rater_a,
                                       'rater_b': rater_b,
                                       'n_pairs': len(wide_df),
                                       'same_answer': (wide_df[rater_a] == wide_df[rater_b]).mean()})
        pd.DataFrame(agreement_rows).to_csv(join(output_folder, 'inter_rater_agreement.csv'), index=False)
        print('\ninter-rater agreement:')
        print(pd.DataFrame(agreement_rows).round(3).to_string(index=False))

    print('\npooled scores:')
    print(scores_df[scores_df['rater'] == 'pooled'].round(4).to_string(index=False))

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'scores blind ratings of texture feature pairs'

    parser = ArgumentParser(description=description)

    parser.add_argument('-k', '--key',
                        dest='key',
                        required=True,
                        help='defines path to key.csv exported by texture_montage.py')

    parser.add_argument('-a', '--answers',
                        dest='answers',
                        required=True,
                        help='comma separated paths to filled answer sheets (one per rater)')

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

    score_ratings(key_path=args_dict['key'],
                  answers_paths=args_dict['answers'].split(','),
                  output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
