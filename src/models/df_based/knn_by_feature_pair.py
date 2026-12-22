# This module fits one k-nearest-neighbours classifier per jointplot of
# plot_label_class_jointplots (every pair of features of its feature sets: cyto / nuc
# morphology and grayscale texture, 2850 pairs) and per feature alone, predicting the
# classes made from the manual labels (4class, 8class) and the single markers (xgal, size,
# starry, morpho), one set per label source. The score of a pair says how well the classes
# are separated in that jointplot.
# Same data, preprocessing and evaluation as lda_logreg_by_feature_type (one row per
# cytoplasm, its first nucleus; log1p of skewed features, robust scaling per experiment;
# 5-fold cross-validation grouped by image; balanced accuracy, chance = 1 / number of classes).
# The scaling puts both axes of a pair on comparable units, so kNN distances are not
# dominated by the feature with the larger range.
# gain = pair score - best of its two single-feature scores: how much the second feature
# adds. A pair with a high score but no gain is carried by one feature.
# Feature ranking (per target): best_pair = best score of any pair with the feature;
# n_top_pairs = in how many of the target's top pairs (--top-pairs) it is credited: a feature
# is credited if it is the better feature of the pair alone, or if the pair beats its better
# feature by >= MIN_GAIN (so the partners of one dominant feature, e.g. cyto_area for size,
# are not credited just for riding along).
# Caution: picking the best of 2850 pairs is optimistic (the best of many noisy scores is
# above its true value), so differences of ~0.02 between top pairs are noise; read the
# scores as a ranking and validate the chosen features on held-out data (e.g. the other experiment).
# Input: the cytnuc df, the label csvs and source_map.csv
# Outputs (in -o): pairs.csv (every target x pair, with the jointplot path), singles.csv,
# feature_ranking.csv; per <source>/<target>/: pair_matrix.png (score of every pair, single
# scores on the diagonal), top_pairs.png; selected_features.png (features x targets:
# number of top pairs each feature appears in)
##################################################################
# imports
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf
from src.plotters.plot_label_class_jointplots import FEATURE_SETS
from src.plotters.plot_label_class_jointplots import get_pairs
from src.models.df_based.lda_logreg_by_feature_type import load_data
from src.models.df_based.lda_logreg_by_feature_type import preprocess

#################################################################
# globals
N_FOLDS = 5
RANDOM_STATE = 42
MIN_GAIN = 0.02
TEXT_COLOR = '#222222'
MUTED_COLOR = '#666666'
BAR_COLOR = '#2a6fb0'
SET_COLORS = {'cyto_morph': '#2a6fb0', 'cyto_texture': '#7fb2e0', 'nuc_morph': '#b5651d', 'nuc_texture': '#e0b07f'}


#################################################################
# fits
def get_folds(classes: pd.Series,
              groups: pd.Series
              ) -> list:
    """
    The image-grouped folds, made once per target so every pair is scored on the same split
    """
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    return list(cv.split(np.zeros(len(classes)), classes, groups))


def score_knn(values: np.ndarray,
              classes: np.ndarray,
              folds: list,
              k: int
              ) -> float:
    """
    Balanced accuracy of the out-of-fold kNN predictions
    """
    predicted = np.empty_like(classes)
    for train, test in folds:
        model = KNeighborsClassifier(n_neighbors=k).fit(values[train], classes[train])
        predicted[test] = model.predict(values[test])

    return balanced_accuracy_score(classes, predicted)


def fit_target(matrix: pd.DataFrame,
               classes: pd.Series,
               groups: pd.Series,
               pairs: list,
               k: int
               ) -> tuple:
    """
    (singles df, pairs df) of one target
    """
    folds = get_folds(classes, groups)
    labels = classes.astype(str).to_numpy()
    singles = {feature: score_knn(matrix[[feature]].to_numpy(), labels, folds, k) for feature in matrix.columns}
    rows = []
    for folder, x, y in pairs:
        score = score_knn(matrix[[x, y]].to_numpy(), labels, folds, k)
        rows.append({'folder': folder, 'x': x, 'y': y, 'score': score,
                     'single_x': singles[x], 'single_y': singles[y],
                     'gain': score - max(singles[x], singles[y])})
    singles_df = pd.DataFrame({'feature': list(singles), 'score': list(singles.values())})

    return singles_df, pd.DataFrame(rows)


#################################################################
# plots
def short_feature(feature: str) -> str:
    """
    cyto_grayscale_glcm_contrast_d3 -> cyto glcm_contrast_d3
    """
    compartment, name = feature.split('_', 1)

    return f'{compartment} {name.replace("grayscale_", "")}'


def get_feature_set(feature: str) -> str:
    """
    Name of the FEATURE_SETS set holding the feature
    """
    return next(name for name, features in FEATURE_SETS.items() if feature in features)


def plot_pair_matrix(pairs_df: pd.DataFrame,
                     singles_df: pd.DataFrame,
                     chance: float,
                     title: str,
                     output_path: str
                     ) -> None:
    """
    Feature x feature matrix of pair scores (single-feature scores on the diagonal),
    features grouped by set
    """
    features = [feature for set_features in FEATURE_SETS.values() for feature in set_features
                if feature in set(singles_df['feature'])]
    matrix = pd.DataFrame(np.nan, index=features, columns=features)
    for x, y, score in pairs_df[['x', 'y', 'score']].itertuples(index=False):
        matrix.loc[x, y] = matrix.loc[y, x] = score
    for feature, score in singles_df[['feature', 'score']].itertuples(index=False):
        matrix.loc[feature, feature] = score
    labels = [short_feature(feature) for feature in features]

    fig, ax = plt.subplots(figsize=(17, 15.5))
    sns.heatmap(matrix.to_numpy(), cmap='Blues', vmin=chance, vmax=np.nanmax(matrix.to_numpy()),
                xticklabels=labels, yticklabels=labels, square=True, ax=ax,
                cbar_kws={'label': 'balanced accuracy (kNN, image-grouped CV)', 'shrink': 0.6})
    for boundary in np.cumsum([len(set_features) for set_features in FEATURE_SETS.values()])[:-1]:
        ax.axhline(boundary, color='white', linewidth=3)
        ax.axvline(boundary, color='white', linewidth=3)
    ax.tick_params(labelsize=6, length=0)
    ax.set_title(f'{title}\nscore of each jointplot (pair of features); diagonal = feature alone; '
                 f'colour starts at chance ({chance:.2f})', fontsize=10, color=TEXT_COLOR, loc='left')
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_top_pairs(pairs_df: pd.DataFrame,
                   chance: float,
                   top_n: int,
                   title: str,
                   output_path: str
                   ) -> None:
    """
    Best pairs: pair score as a bar, the better single feature of the pair as a tick
    """
    top = pairs_df.nlargest(top_n, 'score').iloc[::-1]
    labels = [f'{short_feature(x)}  ×  {short_feature(y)}' for x, y in zip(top['x'], top['y'])]
    best_single = top[['single_x', 'single_y']].max(axis=1)

    fig, ax = plt.subplots(figsize=(10, 0.28 * top_n + 1.6))
    positions = np.arange(len(top))
    ax.barh(positions, top['score'], height=0.7, color=BAR_COLOR, label='pair')
    ax.scatter(best_single, positions, marker='|', s=160, color=TEXT_COLOR, linewidths=2,
               label='better feature of the pair, alone', zorder=3)
    ax.axvline(chance, color=MUTED_COLOR, linestyle='--', linewidth=1)
    ax.text(chance, len(top) - 0.2, ' chance', color=MUTED_COLOR, fontsize=8, va='bottom')
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel('balanced accuracy (kNN, image-grouped CV)', color=MUTED_COLOR)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.grid(axis='x', color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.set_title(title, fontsize=10, color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_selected(ranking: pd.DataFrame,
                  top_pairs: int,
                  output_path: str
                  ) -> None:
    """
    Features x targets: number of the target's top pairs each feature appears in
    (features in the top pairs of at least one target)
    """
    table = ranking.pivot(index='feature', columns='target', values='n_top_pairs').fillna(0)
    table = table[(table > 0).any(axis=1)]
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    targets = list(dict.fromkeys(ranking['target']))
    table = table[targets]
    table.index = [short_feature(feature) for feature in table.index]
    table.columns = [target.replace('claude_', '').replace('__', '\n') for target in targets]

    fig, ax = plt.subplots(figsize=(0.75 * len(targets) + 4, 0.24 * len(table) + 2))
    sns.heatmap(table, annot=True, fmt='.0f', cmap='Blues', linewidths=1.5, linecolor='white',
                cbar=False, ax=ax, annot_kws={'size': 7})
    for text in ax.texts:
        if text.get_text() == '0':
            text.set_text('')
    ax.tick_params(labelsize=7, length=0)
    ax.set_ylabel('')
    ax.set_xlabel('')
    ax.set_title(f'number of top-{top_pairs} kNN pairs each feature is credited in, per target\n'
                 f'(credited: the better feature of the pair, or both when the pair beats its better '
                 f'feature by >= {MIN_GAIN})',
                 fontsize=10, color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


#################################################################
# main pipeline
def get_ranking(pairs_df: pd.DataFrame,
                singles_df: pd.DataFrame,
                top_pairs: int
                ) -> pd.DataFrame:
    """
    Per feature: single score, best pair score, number of top pairs it is in
    """
    long = pd.concat([pairs_df.rename(columns={'x': 'feature'})[['feature', 'score']],
                      pairs_df.rename(columns={'y': 'feature'})[['feature', 'score']]])
    top = pairs_df.nlargest(top_pairs, 'score')
    # a feature is credited for a top pair if it carries the pair (it is the better feature
    # alone) or if the pair adds to its better feature (gain >= MIN_GAIN); a partner that
    # just rides along with a strong feature is not credited
    synergy = top['gain'] >= MIN_GAIN
    x_carries = top['single_x'] >= top['single_y']
    credited = pd.concat([top.loc[synergy | x_carries, 'x'], top.loc[synergy | ~x_carries, 'y']])
    in_top = credited.value_counts()
    ranking = singles_df.rename(columns={'score': 'single'}).set_index('feature')
    ranking['best_pair'] = long.groupby('feature')['score'].max()
    ranking['n_top_pairs'] = in_top.reindex(ranking.index).fillna(0).astype(int)
    ranking['feature_set'] = [get_feature_set(feature) for feature in ranking.index]

    return ranking.sort_values(['n_top_pairs', 'best_pair'], ascending=False).reset_index()


def run_target(matrix: pd.DataFrame,
               classes: pd.Series,
               groups: pd.Series,
               pairs: list,
               target: str,
               k: int,
               top_pairs: int,
               output_folder: str
               ) -> tuple:
    """
    Scores, plots and ranking of one target
    """
    singles_df, pairs_df = fit_target(matrix, classes, groups, pairs, k)
    chance = 1 / classes.nunique()
    source, name = target.split('__')
    title = f'{source} | {name} (kNN, k={k}, {len(classes)} cells)'
    folder = join(output_folder, source, name)
    os.makedirs(folder, exist_ok=True)
    plot_pair_matrix(pairs_df, singles_df, chance, title, join(folder, 'pair_matrix'))
    plot_top_pairs(pairs_df, chance, 30, title, join(folder, 'top_pairs'))
    ranking = get_ranking(pairs_df, singles_df, top_pairs).assign(target=target, chance=chance)
    pairs_df = pairs_df.assign(target=target, chance=chance)
    singles_df = singles_df.assign(target=target, chance=chance)

    return pairs_df, singles_df, ranking


def run(input_df_path: str,
        label_paths: list,
        source_map_path: str,
        jointplots_folder: str,
        output_folder: str,
        k: int,
        top_pairs: int,
        workers: int
        ) -> None:
    """
    Scores every pair of every target (targets in parallel) and ranks the features
    """
    os.makedirs(output_folder, exist_ok=True)
    df, targets = load_data(input_df_path, label_paths, source_map_path, markers=True)
    features = [feature for set_features in FEATURE_SETS.values() for feature in set_features]
    missing = [feature for feature in features if feature not in df.columns]
    if missing:
        raise ValueError(f'features missing from the df: {missing}')
    matrix = preprocess(df, features)
    pairs = [(folder, x, y) for folder, folder_pairs in get_pairs() for x, y in folder_pairs]
    print(f'{len(df)} cytoplasms, {len(features)} features, {len(pairs)} pairs, {len(targets)} targets')

    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_target, matrix, df[target], df['cyto_image_name'], pairs, target, k,
                                   top_pairs, output_folder) for target in targets]
        for index, future in enumerate(futures, 1):
            results.append(future.result())
            print(f'\r{index}/{len(targets)} targets', end='', flush=True)
    print()

    pairs_df = pd.concat([result[0] for result in results], ignore_index=True)
    pairs_df['jointplot'] = [join(jointplots_folder, *target.split('__'), folder, f'{x}_x_{y}.png')
                             if target.split('__')[1] in ('4class', '8class') else ''
                             for target, folder, x, y in pairs_df[['target', 'folder', 'x', 'y']].itertuples(index=False)]
    pairs_df.sort_values(['target', 'score'], ascending=[True, False]).to_csv(join(output_folder, 'pairs.csv'), index=False)
    pd.concat([result[1] for result in results]).to_csv(join(output_folder, 'singles.csv'), index=False)
    ranking = pd.concat([result[2] for result in results], ignore_index=True)
    ranking.to_csv(join(output_folder, 'feature_ranking.csv'), index=False)
    plot_selected(ranking, top_pairs, join(output_folder, 'selected_features'))

    best = pairs_df.loc[pairs_df.groupby('target')['score'].idxmax()]
    print(best[['target', 'x', 'y', 'score', 'single_x', 'single_y', 'chance']].round(3).to_string(index=False))
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='kNN separation score of every jointplot feature pair')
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
    parser.add_argument('-j', '--jointplots-folder',
                        dest='jointplots_folder',
                        required=True,
                        help='defines path to the plot_label_class_jointplots output (to link each pair to its plot)')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')
    parser.add_argument('-k', '--neighbours',
                        dest='neighbours',
                        required=False,
                        type=int,
                        default=25,
                        help='defines number of neighbours of the kNN')
    parser.add_argument('-t', '--top-pairs',
                        dest='top_pairs',
                        required=False,
                        type=int,
                        default=50,
                        help='defines how many best pairs of each target count for the feature ranking')
    parser.add_argument('-w', '--workers',
                        dest='workers',
                        required=False,
                        type=int,
                        default=12,
                        help='defines how many targets run in parallel')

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
        jointplots_folder=args_dict['jointplots_folder'],
        output_folder=args_dict['output_folder'],
        k=args_dict['neighbours'],
        top_pairs=args_dict['top_pairs'],
        workers=args_dict['workers'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
