# This module compares what each INPUT tells about the sorting (FC) groups: the same
# classifier is trained on one input at a time, e.g.
#   - brightfield only (phase contrast + x-gal), cytoplasm fluorescence only, mask only
#     (shape and size), as handcrafted features and / or as image embeddings
# Each input is given as name=path[:regex]: a prepared_features.pickle (of prepare_features
# or embed_crops) and an optional regex selecting its feature columns. All inputs are
# restricted to the cells they share, so they are compared on the same cells.
# The classifier is the one of analyze_fc_groups: logistic regression, cross validated by
# IMAGE (no image in train and test), balanced accuracy of fc_group, f and c inside each
# experiment, against a null where the labels are shuffled between images (within dose)
# Outputs: comparison.csv, comparison.png, confusion_<experiment>_<input>.png, inputs.csv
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
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.models.clustering.analyze_fc_groups import DEFAULT_PATTERN
from src.models.clustering.analyze_fc_groups import METADATA_COLUMNS
from src.models.clustering.analyze_fc_groups import TARGETS
from src.models.clustering.analyze_fc_groups import add_groups
from src.models.clustering.analyze_fc_groups import separability

#################################################################
# globals
KEYS = ['cell_id', 'experiment', 'image_name']


#################################################################
# loading
def parse_input(definition: str) -> tuple:
    """
    'name=path[:regex]' -> (name, path, regex or None)
    """
    name, rest = definition.split('=', 1)
    path, regex = (rest.split(':', 1) + [None])[:2] if ':' in rest else (rest, None)

    return name, path, regex


def load_input(path: str,
               regex: str | None
               ) -> tuple:
    """
    Keys and feature columns (numeric, not metadata, at most 20% missing, matching regex)
    """
    df = pd.read_pickle(path)
    columns = [column for column in df.select_dtypes('number').columns
               if column not in METADATA_COLUMNS and df[column].isna().mean() <= 0.2
               and (regex is None or re.search(regex, column))]
    if not columns:
        raise ValueError(f'no feature column in {path} matches {regex}')

    return df[KEYS + columns], columns


def load_inputs(definitions: list,
                pattern: str
                ) -> tuple:
    """
    One df with the columns of every input (prefixed by its name) on the shared cells,
    and {input name: its columns}
    """
    merged, feature_sets = None, {}
    for definition in definitions:
        name, path, regex = parse_input(definition)
        df, columns = load_input(path, regex)
        renamed = {column: f'{name}__{column}' for column in columns}
        df = df.rename(columns=renamed)
        feature_sets[name] = list(renamed.values())
        print(f'{name}: {len(columns)} features, {len(df)} cells ({path}{":" + regex if regex else ""})')
        merged = df if merged is None else merged.merge(df.drop(columns=['experiment', 'image_name']),
                                                        on='cell_id', how='inner')
    print(f'{len(merged)} cells shared by all inputs')

    return add_groups(merged, pattern).reset_index(drop=True), feature_sets


#################################################################
# plot
def plot_comparison(results: pd.DataFrame,
                    output_path: str
                    ) -> None:
    """
    Balanced accuracy per input (bars) for each target (columns) and experiment (groups of bars),
    with chance (dashed) and the 95th percentile of the null (black tick)
    """
    inputs = list(dict.fromkeys(results['features']))
    experiments = sorted(results['experiment'].unique())
    colors = plt.get_cmap('tab10').colors
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(4.5 * len(TARGETS), 4), sharey=True)
    width = 0.8 / len(inputs)
    for ax, target in zip(axes, TARGETS):
        part = results[results['target'] == target]
        for index, name in enumerate(inputs):
            rows = part[part['features'] == name].set_index('experiment').reindex(experiments)
            x = np.arange(len(experiments)) + (index - (len(inputs) - 1) / 2) * width
            ax.bar(x, rows['balanced_accuracy'], width, color=colors[index % 10], label=name)
            ax.scatter(x, rows['null_95'], marker='_', color='black', s=120, zorder=3)
            for x_value, (_, row) in zip(x, rows.iterrows()):
                if pd.notna(row['p_value']) and row['p_value'] < 0.05:
                    ax.text(x_value, row['balanced_accuracy'] + 0.01, '*', ha='center', fontsize=11)
        ax.axhline(part['chance'].iloc[0], color='#E24B4A', linestyle='--', linewidth=1)
        ax.set_xticks(range(len(experiments)))
        ax.set_xticklabels(experiments)
        ax.set_title(target)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel('balanced accuracy on held-out images')
    axes[-1].legend(fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
    fig.suptitle('dashed = chance, black tick = 95% of the shuffled-images null, * = p < 0.05', fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


#################################################################
# main pipeline
def compare_inputs(definitions: list,
                   pattern: str,
                   n_permutations: int,
                   output_folder: str
                   ) -> None:
    """
    Runs the classifier on each input and saves the comparison
    """
    makedirs(output_folder, exist_ok=True)
    df, feature_sets = load_inputs(definitions, pattern)
    pd.DataFrame([{'input': name, 'n_features': len(columns), 'definition': definition}
                  for (name, columns), definition in zip(feature_sets.items(), definitions)]).to_csv(
        join(output_folder, 'inputs.csv'), index=False)
    results = separability(df, feature_sets, n_permutations, output_folder)
    results = results.rename(columns={'features': 'input'}).sort_values(['target', 'experiment', 'input'])
    results.to_csv(join(output_folder, 'comparison.csv'), index=False)
    plot_comparison(results.rename(columns={'input': 'features'}), join(output_folder, 'comparison.png'))
    print('\n' + results.pivot_table(index=['target', 'experiment'], columns='input',
                                     values='balanced_accuracy').to_string(float_format='%.2f'))
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'compares how well each input (e.g. brightfield, cytoplasm, mask) predicts the fc groups'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--inputs', dest='inputs', nargs='+', required=True,
                        help='name=path[:regex] per input, path to a prepared_features.pickle, '
                             'regex selecting its feature columns (e.g. bf=prep/prepared_features.pickle:^red_)')
    parser.add_argument('-p', '--pattern', dest='pattern', default=DEFAULT_PATTERN,
                        help='regex with named groups f, c and dose, applied to the image name')
    parser.add_argument('--n-permutations', dest='n_permutations', type=int, default=100,
                        help='image level label shuffles for the null')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain the comparison')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    compare_inputs(definitions=args_dict['inputs'],
                   pattern=args_dict['pattern'],
                   n_permutations=args_dict['n_permutations'],
                   output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
