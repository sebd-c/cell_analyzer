# This module fits, for every feature ALONE, a logistic regression predicting the classes
# made from the manual labels (plot_label_classes: 4class and 8class, one set per label
# source), to rank single features by how much class information each carries.
# Same data, preprocessing and evaluation as lda_logreg_by_feature_type (one row per
# cytoplasm, robust scaling per experiment, 5-fold cross-validation grouped by image,
# balanced accuracy: chance = 1 / number of classes).
# It also draws the feature type table of lda_logreg_by_feature_type (its logreg_summary.csv) as an image.
# Caution: a single feature can only order the classes along one axis, so with 4 or 8 classes
# even a very informative feature stays far from 1; read the values as a ranking.
# Input: the cytnuc df, the label csvs, source_map.csv and (optional) the logreg_summary.csv of
# lda_logreg_by_feature_type
# Outputs (in -o): by_feature.csv (every feature x target), top_features_by_target.png
# (best features of each target), top_features_heatmap.png (features in the top of any target,
# all targets side by side) and logreg_by_feature_type.png (the feature type table)
##################################################################
# imports
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf
from src.models.df_based.lda_logreg_by_feature_type import load_data
from src.models.df_based.lda_logreg_by_feature_type import get_feature_types
from src.models.df_based.lda_logreg_by_feature_type import get_feature_type
from src.models.df_based.lda_logreg_by_feature_type import preprocess

#################################################################
# globals
N_FOLDS = 5
TOP_N = 20
RANDOM_STATE = 42
TEXT_COLOR = '#222222'
MUTED_COLOR = '#666666'
BAR_COLOR = '#2a6fb0'


#################################################################
# fits
def fit_feature(values: np.ndarray,
                classes: pd.Series,
                groups: pd.Series
                ) -> float:
    """
    Balanced accuracy of a cross-validated logistic regression on one feature
    """
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    model = LogisticRegression(class_weight='balanced', max_iter=2000)
    predicted = cross_val_predict(model, values.reshape(-1, 1), classes, groups=groups, cv=cv)

    return balanced_accuracy_score(classes, predicted)


def fit_target(matrix: pd.DataFrame,
               classes: pd.Series,
               groups: pd.Series,
               target: str
               ) -> list:
    """
    Every feature alone, for one target
    """
    return [{'target': target, 'feature': feature, 'feature_type': get_feature_type(feature),
             'balanced_accuracy': fit_feature(matrix[feature].to_numpy(), classes, groups),
             'chance': 1 / classes.nunique()}
            for feature in matrix.columns]


#################################################################
# plots
def short_target(target: str) -> str:
    """
    claude_human_based__4class -> human-based, 4 classes
    """
    source, scheme = target.split('__')
    source = source.replace('claude_', '').replace('_', '-')

    return f'{source}, {scheme.replace("class", "")} classes'


def style_axis(ax: plt.Axes) -> None:
    """
    Recessive spines and ticks
    """
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bbbbbb')
    ax.tick_params(colors=MUTED_COLOR, labelcolor=TEXT_COLOR)


def plot_top_by_target(by_feature: pd.DataFrame,
                       output_path: str
                       ) -> None:
    """
    Best TOP_N single features of each target (one panel per target), chance as a dashed line
    """
    targets = list(dict.fromkeys(by_feature['target']))
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 0.32 * TOP_N + 1.8))
    for ax, target in zip(np.atleast_1d(axes), targets):
        top = by_feature[by_feature['target'] == target].nlargest(TOP_N, 'balanced_accuracy')[::-1]
        ax.barh(range(len(top)), top['balanced_accuracy'], height=0.6, color=BAR_COLOR)
        ax.set_yticks(range(len(top)), top['feature'], fontsize=7)
        for index, value in enumerate(top['balanced_accuracy']):
            ax.text(value + 0.005, index, f'{value:.2f}', va='center', fontsize=6.5, color=TEXT_COLOR)
        chance = top['chance'].iloc[0]
        ax.axvline(chance, color=MUTED_COLOR, linestyle='--', linewidth=1)
        ax.text(chance, len(top) - 0.3, ' chance', fontsize=7, color=MUTED_COLOR, va='bottom')
        ax.set_xlim(0, max(0.6, top['balanced_accuracy'].max() + 0.08))
        ax.set_xlabel('balanced accuracy (image-grouped CV)', fontsize=8, color=TEXT_COLOR)
        ax.set_title(short_target(target), fontsize=10, color=TEXT_COLOR)
        style_axis(ax)
    fig.suptitle(f'Logistic regression on one feature at a time: top {TOP_N} features per class set',
                 fontsize=11, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_heatmap(table: pd.DataFrame,
                 chance: pd.Series,
                 title: str,
                 output_path: str,
                 row_label_size: float = 7.5
                 ) -> None:
    """
    Value table as a single-hue heatmap (light = low, dark = high) with every value written
    """
    fig, ax = plt.subplots(figsize=(2.0 * table.shape[1] + 3.5, 0.3 * table.shape[0] + 2.2))
    image = ax.imshow(table.to_numpy(), cmap='Blues', vmin=0, vmax=max(0.8, np.nanmax(table.to_numpy())),
                      aspect='auto')
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            value = table.iat[row, column]
            color = 'white' if value > 0.5 else TEXT_COLOR
            ax.text(column, row, f'{value:.2f}', ha='center', va='center', fontsize=7.5, color=color)
    ax.set_xticks(range(table.shape[1]),
                  [f'{short_target(target)}\n(chance {chance[target]:.3g})' for target in table.columns],
                  fontsize=8, color=TEXT_COLOR)
    ax.xaxis.tick_top()
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=row_label_size, color=TEXT_COLOR)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # thin white gaps between cells
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label('balanced accuracy', fontsize=8, color=TEXT_COLOR)
    colorbar.ax.tick_params(labelsize=7)
    colorbar.outline.set_visible(False)
    ax.set_title(title, fontsize=10.5, color=TEXT_COLOR, pad=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_type_table(summary_path: str,
                    output_path: str
                    ) -> None:
    """
    lda_logreg_by_feature_type's logreg_summary.csv (logistic regression rows), feature types
    sorted by their mean balanced accuracy
    """
    summary = pd.read_csv(summary_path)
    summary = summary[summary['model'] == 'logreg']
    table = summary.pivot(index='feature_type', columns='target', values='balanced_accuracy')
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    chance = summary.drop_duplicates('target').set_index('target')['chance']
    plot_heatmap(table, chance, 'Logistic regression by type of feature (balanced accuracy, image-grouped 5-fold CV)',
                 output_path)


#################################################################
# main pipeline
def run(input_df_path: str,
        label_paths: list,
        source_map_path: str,
        summary_path: str,
        output_folder: str,
        workers: int
        ) -> None:
    """
    Fits every feature x target, saves the ranking and plots
    """
    os.makedirs(output_folder, exist_ok=True)
    if summary_path:
        plot_type_table(summary_path, join(output_folder, 'logreg_by_feature_type.png'))

    df, class_columns = load_data(input_df_path, label_paths, source_map_path)
    matrix = preprocess(df, get_feature_types(df)['all'])
    print(f'{len(df)} cytoplasms, {matrix.shape[1]} features, {len(class_columns)} targets')

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fit_target, matrix, df[target], df['cyto_image_name'], target)
                   for target in class_columns]
        for future in futures:
            rows += future.result()
    by_feature = pd.DataFrame(rows).sort_values(['target', 'balanced_accuracy'], ascending=[True, False])
    by_feature.to_csv(join(output_folder, 'by_feature.csv'), index=False)

    plot_top_by_target(by_feature, join(output_folder, 'top_features_by_target.png'))
    table = by_feature.pivot(index='feature', columns='target', values='balanced_accuracy')[class_columns]
    top_any = by_feature.groupby('target').head(TOP_N)['feature'].unique()
    table = table.loc[top_any]
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    chance = by_feature.drop_duplicates('target').set_index('target')['chance']
    plot_heatmap(table, chance, f'Logistic regression by single feature: features in the top {TOP_N} of any class set',
                 join(output_folder, 'top_features_heatmap.png'), row_label_size=6.5)

    for target in class_columns:
        top = by_feature[by_feature['target'] == target].head(10)
        print(f'\n{target} (chance {top["chance"].iloc[0]:.3f})')
        print(top[['feature', 'balanced_accuracy']].to_string(index=False, float_format='%.3f'))
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='logistic regression of label classes on every feature alone')
    parser.add_argument('-i', '--input-dataframe',
                        dest='input_dataframe',
                        required=True,
                        help='defines path to input cytnuc pickle (contours_cytnuc.pickle)')
    parser.add_argument('-l', '--label-csvs',
                        dest='label_csvs',
                        required=True,
                        nargs='+',
                        help='defines paths to label csvs (to_label_contours_<source>.csv), one per label source')
    parser.add_argument('-s', '--source-map',
                        dest='source_map',
                        required=True,
                        help='defines path to source_map.csv (image_name -> source_experiment)')
    parser.add_argument('-t', '--type-summary',
                        dest='type_summary',
                        required=False,
                        default=None,
                        help='defines path to lda_logreg_by_feature_type\'s logreg_summary.csv, to draw its table')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')
    parser.add_argument('-w', '--workers',
                        dest='workers',
                        required=False,
                        type=int,
                        default=4,
                        help='defines how many targets are fitted in parallel')

    return vars(parser.parse_args())


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    run(input_df_path=args_dict['input_dataframe'],
        label_paths=args_dict['label_csvs'],
        source_map_path=args_dict['source_map'],
        summary_path=args_dict['type_summary'],
        output_folder=args_dict['output_folder'],
        workers=args_dict['workers'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
