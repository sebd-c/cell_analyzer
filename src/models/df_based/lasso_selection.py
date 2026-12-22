# This module selects features with the lasso (L1-penalised logistic regression), with the
# labels as target, and shows the weight of every selected feature in the final regression.
# Targets: the classes made from the manual labels (4class, 8class) and the single markers
# (xgal, size, starry, morpho), one set per label source.
# Same data, preprocessing and evaluation as lda_logreg_by_feature_type (one row per
# cytoplasm; log1p of skewed features, robust scaling per experiment, so a coefficient is the
# change in log-odds per inter-quartile range of the feature; 5-fold cross-validation grouped
# by image; balanced accuracy, chance = 1 / number of classes).
# Steps, per target:
#   1. lasso path: cross-validated balanced accuracy and number of features kept along a
#      grid of penalties (C, smaller = stronger penalty = fewer features). C_1se = the
#      strongest penalty whose score is within one standard error of the best score
#      (as sparse as possible without a clear loss).
#   2. stability selection: the lasso at C_1se refitted on many random halves of the
#      IMAGES; frequency = share of the fits in which the feature had a non-zero
#      coefficient. A lasso fit alone picks one feature of a correlated group almost at
#      random (e.g. area vs perimeter); the frequency shows which choices are stable.
#      selected = frequency >= --threshold.
#   3. final regression: logistic regression (L2, C=1, balanced) on the selected features
#      only; its cross-validated score is compared with the regression on all features.
#      Its coefficients are refitted on bootstrap samples of the images (95% intervals):
#      a coefficient whose interval crosses 0 has no reliable direction.
#      For the multiclass targets (multinomial), there is one coefficient per class: a
#      positive value means the feature raises the odds of that class relative to the
#      others; importance = norm of the feature's coefficients over the classes.
# Caution: the selected features are chosen on all images, so the score of the final
# regression is slightly optimistic; validate on held-out data (e.g. the other experiment).
# Input: the cytnuc df, the label csvs and source_map.csv
# Outputs (in -o): summary.csv / summary.png (scores and number of selected features per
# target), stability.csv and stability_heatmap.png (selection frequency, features x targets),
# coefficients.csv (final coefficients with intervals); per <source>/<target>/: path.png,
# stability.png, coefficients.png
##################################################################
# imports
import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf
from src.plotters.plot_label_classes import register_classes
from src.models.df_based.lda_logreg_by_feature_type import load_data
from src.models.df_based.lda_logreg_by_feature_type import get_feature_types
from src.models.df_based.lda_logreg_by_feature_type import get_feature_type
from src.models.df_based.lda_logreg_by_feature_type import preprocess

#################################################################
# globals
N_FOLDS = 5
RANDOM_STATE = 42
C_GRID = np.logspace(-2.5, 0.5, 13)
N_SUBSAMPLES = 100
N_BOOTSTRAPS = 200
TEXT_COLOR = '#222222'
MUTED_COLOR = '#666666'
BAR_COLOR = '#2a6fb0'
LIGHT_BAR_COLOR = '#a9c7e8'
KIND_COLORS = {'morpho': '#2a6fb0', 'intensity': '#d9822b', 'texture': '#3a9a5b', 'spots': '#8e5bb5',
               'other': '#888888'}


#################################################################
# models
def get_lasso(C: float) -> LogisticRegression:
    """
    L1-penalised logistic regression (multinomial when more than 2 classes)
    """
    return LogisticRegression(penalty='l1', C=C, solver='saga', class_weight='balanced',
                              max_iter=3000, tol=1e-3, random_state=RANDOM_STATE)


def get_final(C: float = 1.0) -> LogisticRegression:
    """
    L2 logistic regression used for the final model (and, with C=0.1, for all features)
    """
    return LogisticRegression(C=C, class_weight='balanced', max_iter=5000)


def cv_scores(model: LogisticRegression,
              matrix: np.ndarray,
              classes: np.ndarray,
              folds: list
              ) -> np.ndarray:
    """
    Balanced accuracy of each fold
    """
    scores = []
    for train, test in folds:
        fitted = model.fit(matrix[train], classes[train])
        scores.append(balanced_accuracy_score(classes[test], fitted.predict(matrix[test])))

    return np.array(scores)


def cv_score(model: LogisticRegression,
             matrix: np.ndarray,
             classes: np.ndarray,
             folds: list
             ) -> float:
    """
    Balanced accuracy of the pooled out-of-fold predictions (as in lda_logreg_by_feature_type)
    """
    predicted = np.empty_like(classes)
    for train, test in folds:
        predicted[test] = model.fit(matrix[train], classes[train]).predict(matrix[test])

    return balanced_accuracy_score(classes, predicted)


def nonzero_features(model: LogisticRegression) -> np.ndarray:
    """
    Mask of features with a non-zero coefficient for any class
    """
    return (np.abs(model.coef_) > 1e-8).any(axis=0)


def image_halves(groups: np.ndarray,
                 rng: np.random.Generator
                 ) -> np.ndarray:
    """
    Indices of the cells of a random half of the images
    """
    images = np.unique(groups)
    chosen = rng.choice(images, size=len(images) // 2, replace=False)

    return np.flatnonzero(np.isin(groups, chosen))


def image_bootstrap(groups: np.ndarray,
                    rng: np.random.Generator
                    ) -> np.ndarray:
    """
    Indices of a bootstrap sample of images (all cells of each drawn image)
    """
    images = np.unique(groups)
    by_image = {image: np.flatnonzero(groups == image) for image in images}

    return np.concatenate([by_image[image] for image in rng.choice(images, size=len(images), replace=True)])


def get_coefficient_table(model: LogisticRegression,
                          features: list
                          ) -> pd.DataFrame:
    """
    features x classes (binary: one column, named after the positive class)
    """
    classes = [str(name) for name in model.classes_]
    columns = classes[1:] if len(classes) == 2 else classes

    return pd.DataFrame(model.coef_.T, index=features, columns=columns)


#################################################################
# plots
def short_feature(feature: str) -> str:
    """
    cyto_grayscale_glcm_contrast_d3 -> cyto glcm_contrast_d3
    """
    compartment, name = feature.split('_', 1)

    return f'{compartment} {name.replace("grayscale_", "gray_")}'


def feature_kind(feature: str) -> str:
    """
    morpho / intensity / texture / spots / other
    """
    return get_feature_type(feature).rsplit('_', 1)[-1]


def style_axis(ax: plt.Axes) -> None:
    """
    Recessive spines and grid
    """
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color('#bbbbbb')
    ax.tick_params(colors=MUTED_COLOR, labelsize=8)
    ax.set_axisbelow(True)


def kind_legend(ax: plt.Axes,
                kinds: list
                ) -> None:
    """
    Legend of the feature kinds shown
    """
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLORS[kind]) for kind in KIND_COLORS if kind in kinds]
    ax.legend(handles, [kind for kind in KIND_COLORS if kind in kinds], frameon=False, fontsize=8,
              loc='lower right', title='feature kind', title_fontsize=8)


def plot_path(path: pd.DataFrame,
              C_1se: float,
              chance: float,
              title: str,
              output_path: str
              ) -> None:
    """
    CV balanced accuracy (mean +- SE over folds) and number of features kept, along C
    """
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax = axes[0]
    ax.errorbar(path['C'], path['mean'], yerr=path['se'], color=BAR_COLOR, marker='o', markersize=5,
                linewidth=2, capsize=3)
    ax.axhline(chance, color=MUTED_COLOR, linestyle='--', linewidth=1)
    ax.text(path['C'].min(), chance, 'chance', color=MUTED_COLOR, fontsize=8, va='bottom')
    ax.set_ylabel('balanced accuracy\n(image-grouped CV)', color=MUTED_COLOR, fontsize=9)
    ax = axes[1]
    ax.plot(path['C'], path['n_features'], color=BAR_COLOR, marker='o', markersize=5, linewidth=2)
    ax.set_ylabel('features kept', color=MUTED_COLOR, fontsize=9)
    ax.set_xlabel('C (smaller = stronger penalty)', color=MUTED_COLOR, fontsize=9)
    ax.set_xscale('log')
    for ax in axes:
        style_axis(ax)
        ax.grid(color='#eeeeee', linewidth=0.8)
        ax.axvline(C_1se, color=TEXT_COLOR, linewidth=1)
    axes[0].text(C_1se, axes[0].get_ylim()[1], ' C_1se', color=TEXT_COLOR, fontsize=8, va='top')
    axes[0].set_title(title, fontsize=10, color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_stability(frequency: pd.Series,
                   threshold: float,
                   title: str,
                   output_path: str,
                   top_n: int = 40
                   ) -> None:
    """
    Selection frequency of the most often selected features, coloured by feature kind
    """
    top = frequency[frequency > 0].nlargest(top_n).iloc[::-1]
    kinds = [feature_kind(feature) for feature in top.index]
    fig, ax = plt.subplots(figsize=(8, 0.24 * max(len(top), 5) + 1.6))
    ax.barh(range(len(top)), top.to_numpy(), height=0.72, color=[KIND_COLORS[kind] for kind in kinds])
    ax.axvline(threshold, color=TEXT_COLOR, linestyle='--', linewidth=1)
    ax.text(threshold, len(top) - 0.3, f' selected (>= {threshold:.0%})', color=TEXT_COLOR, fontsize=8,
            va='bottom')
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([short_feature(feature) for feature in top.index], fontsize=7, color=TEXT_COLOR)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f'selection frequency (lasso at C_1se on {N_SUBSAMPLES} random halves of the images)',
                  color=MUTED_COLOR, fontsize=8)
    style_axis(ax)
    ax.grid(axis='x', color='#eeeeee', linewidth=0.8)
    kind_legend(ax, kinds)
    ax.set_title(title, fontsize=10, color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_binary_coefficients(coefficients: pd.DataFrame,
                             title: str,
                             output_path: str
                             ) -> None:
    """
    One bar per feature (log-odds per IQR), 95% bootstrap interval, sorted by |coefficient|;
    pale bars: interval crosses 0
    """
    table = coefficients.reindex(coefficients['coefficient'].abs().sort_values().index)
    reliable = (table['low'] > 0) | (table['high'] < 0)
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * max(len(table), 4) + 1.8))
    positions = np.arange(len(table))
    ax.barh(positions, table['coefficient'], height=0.7,
            color=[BAR_COLOR if flag else LIGHT_BAR_COLOR for flag in reliable])
    ax.errorbar(table['coefficient'], positions,
                xerr=[table['coefficient'] - table['low'], table['high'] - table['coefficient']],
                fmt='none', ecolor=TEXT_COLOR, elinewidth=1, capsize=2)
    ax.axvline(0, color=MUTED_COLOR, linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels([f'{short_feature(feature)}  (OR {np.exp(value):.2f})'
                        for feature, value in zip(table['feature'], table['coefficient'])],
                       fontsize=7, color=TEXT_COLOR)
    ax.set_xlabel('coefficient = change in log-odds of 1 per IQR of the feature\n'
                  '(OR = odds ratio per IQR; whiskers: 95% image-bootstrap interval; '
                  'pale: interval crosses 0)', color=MUTED_COLOR, fontsize=8)
    style_axis(ax)
    ax.grid(axis='x', color='#eeeeee', linewidth=0.8)
    ax.set_title(title, fontsize=10, color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_multiclass_coefficients(coefficients: pd.DataFrame,
                                 order: list,
                                 title: str,
                                 output_path: str,
                                 top_n: int = None,
                                 subtitle: str = None
                                 ) -> None:
    """
    Heatmap features x classes of the coefficients (diverging, 0 = white), plus a bar of the
    importance (norm over classes); values whose 95% interval (low / high columns, when
    given) crosses 0 are shown in grey. top_n: only the most important features.
    """
    table = coefficients.pivot(index='feature', columns='class', values='coefficient')
    if 'low' in coefficients.columns:
        reliable = coefficients.assign(reliable=(coefficients['low'] > 0) | (coefficients['high'] < 0)).pivot(
            index='feature', columns='class', values='reliable')
    else:
        reliable = table.notna()
    order = [name for name in order if name in table.columns]
    importance = np.sqrt((table ** 2).sum(axis=1)).sort_values(ascending=False)
    if top_n is not None:
        importance = importance.head(top_n)
    table = table.loc[importance.index, order]
    reliable = reliable.loc[importance.index, order]
    limit = np.abs(table.to_numpy()).max()

    height = 0.3 * max(len(table), 4) + 2.6
    fig = plt.figure(figsize=(0.95 * len(order) + 6.5, height))
    grid = fig.add_gridspec(2, 2, width_ratios=[len(order), 2.2], height_ratios=[height - 1.3, 0.12],
                            wspace=0.04, hspace=1.1 / ((height - 1.18) / 2))
    ax = fig.add_subplot(grid[0, 0])
    bar_ax = fig.add_subplot(grid[0, 1], sharey=ax)
    cbar_ax = fig.add_subplot(grid[1, 0])
    sns.heatmap(table, cmap='RdBu_r', center=0, vmin=-limit, vmax=limit, linewidths=1.5, linecolor='white',
                cbar_ax=cbar_ax, cbar_kws={'label': 'coefficient (log-odds per IQR)', 'orientation': 'horizontal'},
                ax=ax, annot=False)
    cbar_ax.tick_params(labelsize=7, colors=MUTED_COLOR)
    cbar_ax.xaxis.label.set_size(8)
    cbar_ax.xaxis.label.set_color(MUTED_COLOR)
    for i, feature in enumerate(table.index):
        for j, name in enumerate(order):
            value = table.loc[feature, name]
            strong = abs(value) > 0.55 * limit
            color = ('white' if strong else TEXT_COLOR) if reliable.loc[feature, name] else '#9a9a9a'
            ax.text(j + 0.5, i + 0.5, f'{value:.2f}', ha='center', va='center', fontsize=6.5, color=color)
    ax.set_yticks(np.arange(len(table)) + 0.5)
    ax.set_yticklabels([short_feature(feature) for feature in table.index], fontsize=7, color=TEXT_COLOR)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=7, rotation=35, length=0)
    for label in ax.get_xticklabels():
        label.set_ha('right')
    ax.set_xlabel('')
    ax.set_ylabel('')
    bar_ax.barh(np.arange(len(table)) + 0.5, importance.to_numpy(), height=0.7, color=BAR_COLOR)
    bar_ax.set_xlabel('importance\n(norm over classes)', color=MUTED_COLOR, fontsize=8)
    style_axis(bar_ax)
    bar_ax.spines['left'].set_visible(False)
    bar_ax.tick_params(axis='y', length=0, labelleft=False)
    bar_ax.grid(axis='x', color='#eeeeee', linewidth=0.8)
    if subtitle is None:
        subtitle = ('positive = raises the odds of that class vs the others; grey values: 95% '
                    'image-bootstrap interval crosses 0')
    ax.set_title(f'{title}\n{subtitle}', fontsize=9, color=TEXT_COLOR, loc='left')
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_stability_heatmap(stability: pd.DataFrame,
                           threshold: float,
                           output_path: str
                           ) -> None:
    """
    Selection frequency, features (selected in any target) x targets
    """
    table = stability.pivot(index='feature', columns='target', values='frequency')
    targets = list(dict.fromkeys(stability['target']))
    table = table[targets]
    table = table[(table >= threshold).any(axis=1)]
    table = table.loc[(table >= threshold).sum(axis=1).add(table.mean(axis=1)).sort_values(ascending=False).index]
    labels = [short_feature(feature) for feature in table.index]
    table.columns = [target.replace('claude_', '').replace('__', '\n') for target in targets]

    fig, ax = plt.subplots(figsize=(0.8 * len(targets) + 4.5, 0.24 * len(table) + 2))
    sns.heatmap(table, cmap='Blues', vmin=0, vmax=1, linewidths=1.5, linecolor='white', ax=ax,
                cbar_kws={'label': 'selection frequency', 'shrink': 0.5})
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            if value >= threshold:
                ax.text(j + 0.5, i + 0.5, f'{value:.2f}', ha='center', va='center', fontsize=6.5,
                        color='white' if value > 0.7 else TEXT_COLOR)
    ax.set_yticks(np.arange(len(table)) + 0.5)
    ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(labelsize=7, length=0)
    ax.set_ylabel('')
    ax.set_xlabel('')
    ax.set_title(f'lasso stability selection: features selected (>= {threshold:.0%}) for at least one '
                 f'target\n(values shown where selected)', fontsize=10, color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_summary(summary: pd.DataFrame,
                 output_path: str
                 ) -> None:
    """
    Per target: CV score of the regression on all features vs on the selected features,
    with the number of selected features
    """
    summary = summary.iloc[::-1]
    labels = [f'{target.replace("claude_", "").replace("__", " | ")}  ({n} feat.)'
              for target, n in zip(summary['target'], summary['n_selected'])]
    positions = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(summary) + 1.6))
    ax.barh(positions + 0.18, summary['score_all'], height=0.34, color=LIGHT_BAR_COLOR,
            label=f'all features ({summary["n_all"].iloc[0]})')
    ax.barh(positions - 0.18, summary['score_selected'], height=0.34, color=BAR_COLOR,
            label='lasso-selected features')
    ax.scatter(summary['chance'], positions, marker='|', s=200, color=MUTED_COLOR, label='chance', zorder=3)
    for position, value in zip(positions, summary['score_selected']):
        ax.text(value + 0.01, position - 0.18, f'{value:.2f}', va='center', fontsize=7, color=TEXT_COLOR)
    for position, value in zip(positions, summary['score_all']):
        ax.text(value + 0.01, position + 0.18, f'{value:.2f}', va='center', fontsize=7, color=MUTED_COLOR)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=8, color=TEXT_COLOR)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('balanced accuracy, L2 logistic regression (image-grouped CV)', color=MUTED_COLOR, fontsize=9)
    style_axis(ax)
    ax.grid(axis='x', color='#eeeeee', linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.set_title('final regression on the lasso-selected features vs all features', fontsize=10,
                 color=TEXT_COLOR, loc='left')
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


#################################################################
# main pipeline
def run_target(matrix: pd.DataFrame,
               classes: pd.Series,
               groups: pd.Series,
               target: str,
               threshold: float,
               output_folder: str
               ) -> dict:
    """
    Path, stability selection, final regression and plots of one target
    """
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    register_classes()
    features = list(matrix.columns)
    values = matrix.to_numpy()
    labels = classes.astype(str).to_numpy()
    group_values = groups.to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
                 .split(values, labels, group_values))
    chance = 1 / len(np.unique(labels))
    source, name = target.split('__')
    folder = join(output_folder, source, name)
    os.makedirs(folder, exist_ok=True)

    # 1. lasso path
    path = []
    for C in C_GRID:
        scores = cv_scores(get_lasso(C), values, labels, folds)
        n_features = int(nonzero_features(get_lasso(C).fit(values, labels)).sum())
        path.append({'C': C, 'mean': scores.mean(), 'se': scores.std(ddof=1) / np.sqrt(len(scores)),
                     'n_features': n_features})
    path = pd.DataFrame(path)
    best = path.loc[path['mean'].idxmax()]
    C_1se = path.loc[path['mean'] >= best['mean'] - best['se'], 'C'].min()
    title = f'{source} | {name} ({len(labels)} cells, {len(features)} features)'
    plot_path(path, C_1se, chance, title, join(folder, 'path'))

    # 2. stability selection
    rng = np.random.default_rng(RANDOM_STATE)
    counts = np.zeros(len(features))
    for _ in range(N_SUBSAMPLES):
        rows = image_halves(group_values, rng)
        if len(np.unique(labels[rows])) < len(np.unique(labels)):
            rows = image_halves(group_values, rng)
        counts += nonzero_features(get_lasso(C_1se).fit(values[rows], labels[rows]))
    frequency = pd.Series(counts / N_SUBSAMPLES, index=features)
    selected = list(frequency[frequency >= threshold].sort_values(ascending=False).index)
    if len(selected) == 0:
        selected = list(frequency.nlargest(1).index)
    plot_stability(frequency, threshold, title, join(folder, 'stability'))

    # 3. final regression on the selected features
    selected_values = matrix[selected].to_numpy()
    score_selected = cv_score(get_final(), selected_values, labels, folds)
    score_all = cv_score(get_final(0.1), values, labels, folds)
    final = get_final().fit(selected_values, labels)
    coefficients = get_coefficient_table(final, selected)
    boots = []
    for _ in range(N_BOOTSTRAPS):
        rows = image_bootstrap(group_values, rng)
        if len(np.unique(labels[rows])) < len(np.unique(labels)):
            continue
        boots.append(get_coefficient_table(get_final().fit(selected_values[rows], labels[rows]), selected)
                     .reindex(columns=coefficients.columns).to_numpy())
    boots = np.array(boots)
    long = (coefficients.stack().rename('coefficient').rename_axis(['feature', 'class']).reset_index()
            .assign(low=np.nanpercentile(boots, 2.5, axis=0).ravel(),
                    high=np.nanpercentile(boots, 97.5, axis=0).ravel(),
                    frequency=lambda table: table['feature'].map(frequency), target=target))
    final_title = (f'{title}\nfinal regression on {len(selected)} lasso-selected features, '
                   f'CV balanced accuracy {score_selected:.2f} (all features {score_all:.2f}, chance {chance:.2f})')
    if coefficients.shape[1] == 1:
        plot_binary_coefficients(long, final_title, join(folder, 'coefficients'))
    else:
        order = [name for name in pcf.GROUP_NAMES.values() if name in coefficients.columns]
        plot_multiclass_coefficients(long, order, final_title, join(folder, 'coefficients'))

    return {'summary': {'target': target, 'n_cells': len(labels), 'n_all': len(features), 'chance': chance,
                        'C_best': best['C'], 'C_1se': C_1se, 'score_lasso_best': best['mean'],
                        'n_selected': len(selected), 'score_all': score_all, 'score_selected': score_selected,
                        'selected': ', '.join(selected)},
            'stability': frequency.rename('frequency').rename_axis('feature').reset_index().assign(target=target),
            'coefficients': long,
            'path': path.assign(target=target)}


def run(input_df_path: str,
        label_paths: list,
        source_map_path: str,
        output_folder: str,
        drop_types: list,
        threshold: float,
        workers: int
        ) -> None:
    """
    Runs every target in parallel and summarizes
    """
    os.makedirs(output_folder, exist_ok=True)
    df, targets = load_data(input_df_path, label_paths, source_map_path, markers=True)
    feature_types = get_feature_types(df)
    features = [feature for feature in feature_types['all'] if get_feature_type(feature) not in drop_types]
    matrix = preprocess(df, features)
    print(f'{len(df)} cytoplasms, {len(features)} features (dropped types: {drop_types or "none"}), '
          f'{len(targets)} targets')

    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_target, matrix, df[target], df['cyto_image_name'], target, threshold,
                                   output_folder) for target in targets]
        for index, future in enumerate(futures, 1):
            results.append(future.result())
            print(f'\r{index}/{len(targets)} targets', end='', flush=True)
    print()

    summary = pd.DataFrame([result['summary'] for result in results])
    summary.to_csv(join(output_folder, 'summary.csv'), index=False)
    plot_summary(summary, join(output_folder, 'summary'))
    stability = pd.concat([result['stability'] for result in results], ignore_index=True)
    stability.to_csv(join(output_folder, 'stability.csv'), index=False)
    plot_stability_heatmap(stability, threshold, join(output_folder, 'stability_heatmap'))
    pd.concat([result['coefficients'] for result in results]).to_csv(join(output_folder, 'coefficients.csv'),
                                                                     index=False)
    pd.concat([result['path'] for result in results]).to_csv(join(output_folder, 'path.csv'), index=False)
    print(summary.drop(columns='selected').round(3).to_string(index=False))
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='lasso stability selection and final logistic regression coefficients')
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
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')
    parser.add_argument('-d', '--drop-types',
                        dest='drop_types',
                        required=False,
                        nargs='*',
                        default=[],
                        help='defines feature types to leave out (e.g. cyto_morpho cyto_blue_intensity)')
    parser.add_argument('-t', '--threshold',
                        dest='threshold',
                        required=False,
                        type=float,
                        default=0.7,
                        help='defines selection frequency needed to keep a feature')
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
        output_folder=args_dict['output_folder'],
        drop_types=args_dict['drop_types'],
        threshold=args_dict['threshold'],
        workers=args_dict['workers'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
