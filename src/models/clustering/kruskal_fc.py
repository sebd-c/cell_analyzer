# This module tests, for each feature, whether it differs between the sorting groups with
# the Kruskal-Wallis test (rank based, no normality assumption):
#   - fc_group: the 4 groups (f+c+, f+c-, f-c+, f-c-)
#   - f: f+ vs f-   (with 2 groups Kruskal-Wallis is equivalent to Mann-Whitney)
#   - c: c+ vs c-
# Groups come from the image name (e.g. 01_f+c-_t100.tif). Tests are made per experiment
# and with all experiments together ('all'); q_value is the Benjamini-Hochberg correction
# over the features of one experiment x target.
# Caution: cells are the units here, but cells of one image are not independent (one image
# holds one group), so p-values are optimistic; read them as a ranking of the features.
# Input: one or more feature dfs (contours_df.pickle, cell_table.pickle...)
# Outputs: <experiment>/kruskal_fc_group.csv, kruskal_f.csv and kruskal_c.csv, one folder per
# experiment and one for all together ('all'); one row per feature, with the medians and
# number of cells of each group of that target
##################################################################
# imports
import pandas as pd
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from scipy.stats import kruskal
from scipy.stats import false_discovery_control
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters

#################################################################
# globals
GROUP_PATTERN = r'_(?P<f>f[+-])(?P<c>c[+-])_t\d+'
NOT_FEATURES = ('index', 'cx_coords', 'cy_coords')
TARGETS = ('fc_group', 'f', 'c')


#################################################################
# functions
def load_dfs(paths: list,
             names: list
             ) -> pd.DataFrame:
    """
    Concatenates the dfs with an experiment column and the f, c and fc_group columns
    """
    dfs = [pd.read_pickle(path).assign(experiment=name) for path, name in zip(paths, names)]
    df = pd.concat(dfs, ignore_index=True)
    groups = df['image_name'].str.extract(GROUP_PATTERN)
    df['f'], df['c'] = groups['f'], groups['c']
    df['fc_group'] = df['f'] + df['c']

    return df.dropna(subset=['fc_group'])


def get_features(df: pd.DataFrame) -> list:
    """
    Numeric columns that are not ids / positions and are not constant
    """
    return [column for column in df.select_dtypes('number').columns
            if not column.endswith(NOT_FEATURES) and df[column].nunique() > 1]


def test_features(df: pd.DataFrame,
                  features: list,
                  target: str
                  ) -> pd.DataFrame:
    """
    Kruskal-Wallis of each feature between the groups of target
    """
    rows = []
    for feature in features:
        samples = {group: part[feature].dropna() for group, part in df.groupby(target)}
        if len(samples) < 2 or min(len(values) for values in samples.values()) < 3 or df[feature].nunique() < 2:
            continue  # too few cells, or constant in this experiment
        statistic, p_value = kruskal(*samples.values())
        row = {'feature': feature, 'H': statistic, 'p_value': p_value}
        row.update({f'median_{group}': values.median() for group, values in samples.items()})
        row.update({f'n_{group}': len(values) for group, values in samples.items()})
        rows.append(row)
    results = pd.DataFrame(rows)
    results['q_value'] = false_discovery_control(results['p_value'].fillna(1))

    return results.sort_values('p_value')


def run_kruskal(paths: list,
                names: list,
                output_folder: str
                ) -> None:
    """
    Runs the tests per experiment and for all experiments together, and saves them
    """
    makedirs(output_folder, exist_ok=True)
    df = load_dfs(paths, names)
    features = get_features(df.drop(columns=['experiment']))
    print(f'{len(df)} cells, {len(features)} features')

    results = []
    for experiment, part in [('all', df)] + list(df.groupby('experiment')):
        for target in TARGETS:
            result = test_features(part, features, target)
            results.append(result.assign(experiment=experiment, target=target))
            significant = (result['q_value'] < 0.05).sum()
            top = ', '.join(result['feature'].head(5))
            print(f'{experiment:8s} {target:9s} {significant:4d}/{len(result)} features with q < 0.05 | top: {top}')

    results = pd.concat(results, ignore_index=True)
    first = ['feature', 'H', 'p_value', 'q_value']
    for (experiment, target), part in results.groupby(['experiment', 'target']):
        part = part.dropna(axis=1, how='all')  # medians / counts of the other targets' groups
        makedirs(join(output_folder, experiment), exist_ok=True)
        part[first + [column for column in part.columns if column not in first + ['experiment', 'target']]].to_csv(
            join(output_folder, experiment, f'kruskal_{target}.csv'), index=False)
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'kruskal-wallis p-value of each feature between fc groups, f groups and c groups'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-dfs', dest='input_dfs', nargs='+', required=True,
                        help='feature dfs (pickle) with an image_name column, one per experiment')
    parser.add_argument('-n', '--names', dest='names', nargs='+', required=True,
                        help='experiment names, in the order of the input dfs')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain <experiment>/kruskal_<target>.csv')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    run_kruskal(paths=args_dict['input_dfs'],
                names=args_dict['names'],
                output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
