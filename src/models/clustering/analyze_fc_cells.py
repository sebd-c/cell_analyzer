# This module is the cell level companion of analyze_fc_groups: instead of asking whether
# the sorting (FC) groups differ on average (image as replicate), it describes how the
# CELLS of each group are spread, i.e. the heterogeneity within each group.
# Cells of one image are not independent, so no cell level p-values are given: effect
# sizes are computed on cells, and their confidence intervals come from resampling IMAGES.
#   1. cell effects: per feature, Cliff's delta of the cells (+ vs -) for f and c, inside
#      each experiment x dose (x other factor) stratum, averaged; 95% CI by bootstrapping
#      images. Also the fraction of + cells that fall inside the interquartile range of
#      the - cells ("look like -")
#   2. distributions: violins of the cells per fc group for the top features
#   3. variance partition: per group and feature, share of the cell variance that lies
#      BETWEEN images (ICC) vs WITHIN images. A small between-image share means the
#      heterogeneity is in the cells, not in the wells / fields
#   4. bimodality: per group and feature, BIC of a 2 vs 1 component gaussian mixture on the
#      cells (features with a point mass, e.g. zero counts, and clipped values are skipped);
#      features where a group splits into two subpopulations
#   5. cell classifier: out of fold (image grouped CV) probability of each fc group for each
#      cell, per experiment and feature set. Shows how many cells of a group look like
#      their own group, and which group the others resemble
#   6. cluster composition: fraction of each group's cells in each cluster (of any
#      clusters.csv given), per group and per image, with the normalized entropy
#      (0 = all cells in one cluster, 1 = evenly spread)
#   7. embedding density of each group on the 2D map
# Outputs: cell_effects_f.csv, cell_effects_c.csv, cell_distributions_*.png,
# variance_partition.csv/png, bimodality.csv, cell_predictions.csv, own_group_probability.png,
# cell_confusion_*.png, cluster_composition*.csv/png, embedding_per_group.png, report.md
##################################################################
# imports
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.models.clustering.interpret_clusters import cliffs_delta
from src.models.clustering.interpret_clusters import as_text
from src.models.clustering.analyze_fc_groups import DEFAULT_PATTERN
from src.models.clustering.analyze_fc_groups import DEFAULT_FEATURE_SETS
from src.models.clustering.analyze_fc_groups import CLUSTER_SUFFIX
from src.models.clustering.analyze_fc_groups import load_inputs
from src.models.clustering.analyze_fc_groups import get_feature_sets

#################################################################
# globals
RANDOM_STATE = 42
N_TOP = 6
MIN_CELLS = 20
CLIP_EDGE = 4.999  # prepare_features clips scaled values at +-5


#################################################################
# 1. cell effects
def stratified_cell_delta(df: pd.DataFrame,
                          feature: str,
                          factor: str,
                          strata: list
                          ) -> tuple:
    """
    Cliff's delta of the cells (+ vs -) per stratum, averaged weighted by cells, and the
    fraction of + cells inside the - interquartile range
    """
    deltas, weights, inside = [], [], []
    for _, part in df.groupby(strata):
        plus = part.loc[part[factor].str.endswith('+'), feature].to_numpy(dtype=float)
        minus = part.loc[part[factor].str.endswith('-'), feature].to_numpy(dtype=float)
        if len(plus) < 3 or len(minus) < 3:
            continue
        deltas.append(cliffs_delta(plus, minus))
        weights.append(len(plus) + len(minus))
        low, high = np.nanpercentile(minus, [25, 75])
        inside.append(np.mean((plus >= low) & (plus <= high)))
    if not deltas:
        return np.nan, np.nan

    return float(np.average(deltas, weights=weights)), float(np.average(inside, weights=weights))


def bootstrap_images(df: pd.DataFrame,
                     strata: list,
                     rng: np.random.Generator
                     ) -> pd.DataFrame:
    """
    Resamples images with replacement inside each stratum x group, keeping their cells
    """
    parts = []
    for _, part in df.groupby(strata + ['fc_group']):
        images = part['image_name'].unique()
        for image in rng.choice(images, len(images), replace=True):
            parts.append(part[part['image_name'] == image])

    return pd.concat(parts, ignore_index=True)


def cell_effects(raw: pd.DataFrame,
                 features: list,
                 factor: str,
                 n_bootstrap: int
                 ) -> pd.DataFrame:
    """
    Cell level effect of f or c on each feature with image-bootstrap 95% CI
    """
    other = 'c' if factor == 'f' else 'f'
    strata = ['experiment', 'dose', other]
    rng = np.random.default_rng(RANDOM_STATE)
    samples = [bootstrap_images(raw, strata, rng) for _ in range(n_bootstrap)]
    rows = []
    for feature in features:
        delta, inside = stratified_cell_delta(raw, feature, factor, strata)
        boot = np.array([stratified_cell_delta(sample, feature, factor, strata)[0] for sample in samples])
        low, high = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({'feature': feature, 'cell_delta': delta, 'ci_low': low, 'ci_high': high,
                     'ci_excludes_0': bool(low > 0 or high < 0),
                     f'frac_{factor}+_inside_{factor}-_iqr': inside,
                     f'median_{factor}+': raw.loc[raw[factor].str.endswith('+'), feature].median(),
                     f'median_{factor}-': raw.loc[raw[factor].str.endswith('-'), feature].median()})
    effects = pd.DataFrame(rows)

    return effects.reindex(effects['cell_delta'].abs().sort_values(ascending=False).index).reset_index(drop=True)


#################################################################
# 2. distributions
def plot_cell_distributions(raw: pd.DataFrame,
                            features: list,
                            title: str,
                            output_path: str
                            ) -> None:
    """
    Violins of the cells per fc group and dose, one row per feature, one column per experiment
    """
    experiments = sorted(raw['experiment'].unique())
    order = sorted(raw['fc_group'].unique())
    fig, axes = plt.subplots(len(features), len(experiments),
                             figsize=(3.8 * len(experiments), 2.4 * len(features)), squeeze=False)
    for row, feature in enumerate(features):
        values = raw[feature].astype(float)
        low, high = values.quantile([0.005, 0.995])
        for column, experiment in enumerate(experiments):
            ax = axes[row, column]
            part = raw[raw['experiment'] == experiment].assign(**{feature: values.clip(low, high)})
            sns.violinplot(data=part, x='fc_group', y=feature, hue='dose', order=order, ax=ax,
                           split=False, inner=None, cut=0, density_norm='width', linewidth=0.5,
                           legend=(row == 0 and column == len(experiments) - 1))
            sns.stripplot(data=part, x='fc_group', y=feature, hue='dose', order=order, ax=ax,
                          dodge=True, size=1.5, color='k', alpha=0.35, legend=False)
            ax.set_xlabel('')
            ax.set_ylabel(feature if column == 0 else '', fontsize=8)
            if row == 0:
                ax.set_title(experiment)
    fig.suptitle(title + ' (each dot a cell, clipped to the 0.5-99.5% range)', y=1.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


#################################################################
# 3. variance partition and 4. bimodality
def variance_partition(df: pd.DataFrame,
                       features: list
                       ) -> pd.DataFrame:
    """
    ICC(1) of each feature inside each experiment x dose x fc group: share of the cell
    variance that is between images
    """
    rows = []
    for (experiment, dose, group), part in df.groupby(['experiment', 'dose', 'fc_group']):
        sizes = part.groupby('image_name').size()
        if part['image_name'].nunique() < 2 or len(part) < MIN_CELLS:
            continue
        n_images, n_cells = len(sizes), len(part)
        n_0 = (n_cells - (sizes ** 2).sum() / n_cells) / (n_images - 1)
        for feature in features:
            values = part[feature].astype(float)
            image_means = values.groupby(part['image_name']).transform('mean')
            ms_between = ((image_means - values.mean()) ** 2).sum() / (n_images - 1)
            ms_within = ((values - image_means) ** 2).sum() / (n_cells - n_images)
            between = max((ms_between - ms_within) / n_0, 0)
            total = between + ms_within
            rows.append({'experiment': experiment, 'dose': dose, 'fc_group': group, 'feature': feature,
                         'n_images': n_images, 'n_cells': n_cells,
                         'between_image_share': between / total if total > 0 else np.nan})

    return pd.DataFrame(rows)


def bimodality(df: pd.DataFrame,
               features: list
               ) -> pd.DataFrame:
    """
    Per experiment x fc group and feature: BIC(1 component) - BIC(2 components) of the cells
    (> 10 = strong evidence of two subpopulations) and the minor component share
    """
    rows = []
    for (experiment, group), part in df.groupby(['experiment', 'fc_group']):
        if len(part) < MIN_CELLS:
            continue
        for feature in features:
            values = part[feature].to_numpy(dtype=float)
            values = values[~np.isnan(values)]
            # a point mass (many cells at the same value: zero counts, the scaling clip)
            # fits a second gaussian on its own, so it isn't evidence of a subpopulation
            _, counts = np.unique(values, return_counts=True)
            if counts.max() > 0.1 * len(values):
                continue
            values = values[np.abs(values) < CLIP_EDGE].reshape(-1, 1)
            if len(values) < MIN_CELLS or np.ptp(values) == 0:
                continue
            one = GaussianMixture(1, random_state=RANDOM_STATE).fit(values)
            two = GaussianMixture(2, n_init=3, random_state=RANDOM_STATE).fit(values)
            weights = np.sort(two.weights_)
            rows.append({'experiment': experiment, 'fc_group': group, 'feature': feature,
                         'n_cells': len(values), 'delta_bic': one.bic(values) - two.bic(values),
                         'minor_share': weights[0],
                         'means': ' / '.join(f'{m:.2f}' for m in np.sort(two.means_.ravel()))})
    result = pd.DataFrame(rows)

    return result.sort_values('delta_bic', ascending=False).reset_index(drop=True)


def plot_variance_partition(partition: pd.DataFrame,
                            output_path: str
                            ) -> None:
    """
    Median between-image share per feature (rows) and group (columns)
    """
    table = (partition.assign(group=partition['fc_group'] + ' ' + partition['dose'])
             .pivot_table(index='feature', columns='group', values='between_image_share', aggfunc='median'))
    table = table.loc[table.median(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(1.5 + 0.7 * table.shape[1], 1 + 0.22 * table.shape[0]))
    sns.heatmap(table, cmap='viridis', vmin=0, vmax=1, ax=ax, annot=table.shape[0] <= 40, fmt='.2f',
                annot_kws={'fontsize': 6}, cbar_kws={'label': 'between-image share of variance'})
    ax.set_title('0 = all variation is between cells of the same image', fontsize=9)
    ax.set_ylabel('')
    ax.set_xlabel('')
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# 5. cell classifier
def cell_probabilities(df: pd.DataFrame,
                       feature_sets: dict
                       ) -> pd.DataFrame:
    """
    Out of fold probability of each fc group for every cell (folds by image), per
    experiment and feature set
    """
    rows = []
    for experiment, part in df.groupby('experiment'):
        groups = part['image_name'].to_numpy()
        target = part['fc_group'].to_numpy()
        n_splits = int(min(5, part.drop_duplicates('image_name')['fc_group'].value_counts().min()))
        if n_splits < 2:
            continue
        classes = np.unique(target)
        for set_name, columns in feature_sets.items():
            matrix = part[columns].to_numpy(dtype=float)
            probabilities = np.zeros((len(part), len(classes)))
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000))
            folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            for train, test in folds.split(matrix, target, groups):
                model.fit(matrix[train], target[train])
                columns_order = np.searchsorted(classes, model.classes_)
                probabilities[np.ix_(test, columns_order)] = model.predict_proba(matrix[test])
            result = pd.DataFrame(probabilities, columns=[f'p_{name}' for name in classes])
            result.insert(0, 'cell_id', part['cell_id'].to_numpy())
            result.insert(1, 'experiment', experiment)
            result.insert(2, 'features', set_name)
            result.insert(3, 'fc_group', target)
            result.insert(4, 'dose', part['dose'].to_numpy())
            result['predicted'] = classes[probabilities.argmax(axis=1)]
            result['p_own'] = probabilities[np.arange(len(part)), np.searchsorted(classes, target)]
            rows.append(result)

    return pd.concat(rows, ignore_index=True)


def summarize_probabilities(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Per experiment, feature set and group: share of cells predicted as their own group,
    share with a confident own-group call (p_own > 0.6) and the most common other call
    """
    rows = []
    for (experiment, set_name, group), part in predictions.groupby(['experiment', 'features', 'fc_group']):
        others = part.loc[part['predicted'] != group, 'predicted']
        rows.append({'experiment': experiment, 'features': set_name, 'fc_group': group, 'n_cells': len(part),
                     'frac_own': np.mean(part['predicted'] == group),
                     'frac_confident_own': np.mean(part['p_own'] > 0.6),
                     'median_p_own': part['p_own'].median(),
                     'most_common_other': others.mode().iloc[0] if len(others) else ''})

    return pd.DataFrame(rows)


def plot_own_probability(predictions: pd.DataFrame,
                         output_path: str
                         ) -> None:
    """
    Distribution of p(own group) of the cells, per experiment (columns) and feature set (rows)
    """
    sets = list(dict.fromkeys(predictions['features']))
    experiments = sorted(predictions['experiment'].unique())
    fig, axes = plt.subplots(len(sets), len(experiments), figsize=(3.8 * len(experiments), 2.4 * len(sets)),
                             squeeze=False, sharex=True)
    order = sorted(predictions['fc_group'].unique())
    for row, set_name in enumerate(sets):
        for column, experiment in enumerate(experiments):
            ax = axes[row, column]
            part = predictions[(predictions['features'] == set_name) & (predictions['experiment'] == experiment)]
            sns.violinplot(data=part, x='p_own', y='fc_group', order=order, ax=ax, cut=0, inner='quart',
                           density_norm='width', linewidth=0.5, color='#9ecae1')
            ax.axvline(1 / part['fc_group'].nunique(), color='#E24B4A', linewidth=1, linestyle='--')
            ax.set_xlim(0, 1)
            ax.set_ylabel(set_name if column == 0 else '')
            ax.set_xlabel('p(own group), held-out images' if row == len(sets) - 1 else '')
            if row == 0:
                ax.set_title(experiment)
    fig.suptitle('how much each cell looks like its own group (dashed = chance)', y=1.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_cell_confusion(predictions: pd.DataFrame,
                        set_name: str,
                        output_path: str
                        ) -> None:
    """
    Row normalized confusion (true group x predicted group) of the cells, per experiment
    """
    experiments = sorted(predictions['experiment'].unique())
    fig, axes = plt.subplots(1, len(experiments), figsize=(3.6 * len(experiments), 3.2), squeeze=False)
    for ax, experiment in zip(axes[0], experiments):
        part = predictions[(predictions['features'] == set_name) & (predictions['experiment'] == experiment)]
        classes = sorted(part['fc_group'].unique())
        matrix = confusion_matrix(part['fc_group'], part['predicted'], labels=classes, normalize='true')
        sns.heatmap(matrix, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=classes, yticklabels=classes, annot_kws={'fontsize': 8})
        ax.set_title(experiment)
        ax.set_xlabel('predicted')
        ax.set_ylabel('true')
    fig.suptitle(f'{set_name} features: fraction of each group\'s cells assigned to each group', y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


#################################################################
# 6. cluster composition and 7. embedding
def normalized_entropy(fractions: np.ndarray) -> float:
    """
    Shannon entropy of the fractions divided by its maximum (0 = one cluster, 1 = even)
    """
    fractions = fractions[fractions > 0]
    if len(fractions) < 2:
        return 0.0

    return float(-(fractions * np.log(fractions)).sum() / np.log(len(fractions)))


def cluster_composition(df: pd.DataFrame,
                        cluster_column: str,
                        output_folder: str
                        ) -> pd.DataFrame:
    """
    Fraction of each group's cells (and each image's cells) per cluster, plotted as stacked bars
    """
    data = df[df[cluster_column].notna()].copy()
    data['cluster'] = data[cluster_column].astype(int).astype(str)
    data['group'] = data['fc_group'] + ' ' + data['dose']
    n_clusters = data['cluster'].nunique()
    table = pd.crosstab([data['experiment'], data['group']], data['cluster'], normalize='index')
    rows = table.reset_index()
    rows['entropy'] = [normalized_entropy(values) for values in table.to_numpy()]
    name = cluster_column.replace(CLUSTER_SUFFIX, '')

    experiments = sorted(data['experiment'].unique())
    palette = sns.color_palette('tab20', n_clusters)
    fig, axes = plt.subplots(len(experiments), 1, figsize=(10, 2.8 * len(experiments)), squeeze=False)
    for ax, experiment in zip(axes[:, 0], experiments):
        part = data[data['experiment'] == experiment].sort_values(['group', 'image_name'])
        per_image = pd.crosstab(part['image_name'], part['cluster'], normalize='index')
        image_groups = part.drop_duplicates('image_name').set_index('image_name')['group']
        per_image = per_image.loc[image_groups.sort_values().index]
        bottom = np.zeros(len(per_image))
        for index, cluster in enumerate(sorted(per_image.columns, key=int)):
            ax.bar(range(len(per_image)), per_image[cluster], bottom=bottom, color=palette[index % 20],
                   width=0.9, label=cluster)
            bottom += per_image[cluster].to_numpy()
        labels = image_groups.loc[per_image.index].to_numpy()
        starts = [0] + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
        for start in starts:
            ax.axvline(start - 0.5, color='k', linewidth=1)
            ax.text(start, 1.02, labels[start], fontsize=7, transform=ax.get_xaxis_transform())
        ax.set_xticks([])
        ax.set_ylabel(experiment)
        ax.set_xlim(-0.5, len(per_image) - 0.5)
    if n_clusters <= 20:
        axes[0, 0].legend(fontsize=6, ncol=2, title='cluster', title_fontsize=7,
                          loc='center left', bbox_to_anchor=(1, -0.2))
    fig.suptitle(f'{name}: cluster mix of every image, grouped by fc group (one bar per image)', y=1.0)
    fig.tight_layout()
    fig.savefig(join(output_folder, f'cluster_composition_{name}.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    return rows.assign(clustering=name)


def plot_embedding_per_group(df: pd.DataFrame,
                             output_path: str
                             ) -> None:
    """
    One panel per fc group x dose: all cells in grey, the group's cells as a density
    """
    groups = sorted((df['fc_group'] + ' ' + df['dose']).unique())
    n_columns = 4
    n_rows = int(np.ceil(len(groups) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(3.5 * n_columns, 3.5 * n_rows),
                             sharex=True, sharey=True, squeeze=False)
    group_labels = df['fc_group'] + ' ' + df['dose']
    for ax, group in zip(axes.ravel(), groups):
        part = df[group_labels == group]
        ax.scatter(df['x_2d'], df['y_2d'], s=2, color='#dddddd')
        if len(part) >= 10:
            sns.kdeplot(x=part['x_2d'], y=part['y_2d'], ax=ax, fill=True, cmap='Reds', alpha=0.6,
                        levels=8, thresh=0.1)
        ax.scatter(part['x_2d'], part['y_2d'], s=3, color='#a50f15')
        ax.set_title(f'{group} (n={len(part)})', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
    for ax in axes.ravel()[len(groups):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


#################################################################
# main pipeline
def analyze_fc_cells(df_path: str,
                     features_path: str | None,
                     raw_path: str | None,
                     clusters_path: str | None,
                     image_clusters_path: str | None,
                     pattern: str,
                     feature_set_definitions: list,
                     n_bootstrap: int,
                     output_folder: str
                     ) -> None:
    """
    Runs the cell level analysis and writes the report
    """
    makedirs(output_folder, exist_ok=True)
    df, raw, features, cluster_columns = load_inputs(df_path, features_path, raw_path, clusters_path, pattern)
    df = df.reset_index(drop=True)
    if image_clusters_path:
        image_clusters = pd.read_csv(image_clusters_path)
        image_columns = [column for column in image_clusters.columns if column.endswith(CLUSTER_SUFFIX)]
        renamed = {column: 'image_' + column for column in image_columns}
        df = df.merge(image_clusters[['cell_id'] + image_columns].rename(columns=renamed), on='cell_id', how='left')
        cluster_columns += list(renamed.values())
    feature_sets = get_feature_sets(df, features, feature_set_definitions)
    print('feature sets: ' + ', '.join(f'{name} ({len(columns)})' for name, columns in feature_sets.items()))
    all_features = list(dict.fromkeys(column for columns in feature_sets.values() for column in columns))
    raw_features = [column for column in all_features if column in raw.columns]
    report = ['# FC groups at the cell level (heterogeneity within groups)', '',
              'Cells of one image are not independent: no cell level p-values, effect sizes have '
              'confidence intervals from resampling images.', '']

    effect_tables = {}
    for factor in ('f', 'c'):
        print(f'cell effects of {factor} ({n_bootstrap} image bootstraps)...')
        effects = cell_effects(raw, raw_features, factor, n_bootstrap)
        effects['feature_set'] = effects['feature'].map(
            lambda feature: ', '.join(name for name, columns in feature_sets.items() if feature in columns))
        effects.to_csv(join(output_folder, f'cell_effects_{factor}.csv'), index=False)
        effect_tables[factor] = effects
        plot_cell_distributions(raw, effects['feature'].head(N_TOP).tolist(), f'top cell level features for {factor}',
                                join(output_folder, f'cell_distributions_{factor}.png'))
        report += [f'## cell level effect of {factor} (+ vs -, stratified by experiment x dose x other factor)',
                   f'cell_delta: Cliff\'s delta of the cells; frac_{factor}+_inside_{factor}-_iqr: share of '
                   f'{factor}+ cells inside the middle half of the {factor}- cells (0.5 = no shift)',
                   as_text(effects.head(15).drop(columns=[f'median_{factor}+', f'median_{factor}-']), '%.3g'), '']
    for set_name, columns in feature_sets.items():
        if set_name == 'selected':
            continue
        columns = [column for column in columns if column in raw.columns]
        ranked = effect_tables['c'][effect_tables['c']['feature'].isin(columns)]['feature'].head(N_TOP).tolist()
        if ranked:
            plot_cell_distributions(raw, ranked, f'{set_name}: top features for c',
                                    join(output_folder, f'cell_distributions_c_{set_name}.png'))
            ranked = effect_tables['f'][effect_tables['f']['feature'].isin(columns)]['feature'].head(N_TOP).tolist()
            plot_cell_distributions(raw, ranked, f'{set_name}: top features for f',
                                    join(output_folder, f'cell_distributions_f_{set_name}.png'))

    print('variance partition...')
    partition = variance_partition(df, features)
    partition.to_csv(join(output_folder, 'variance_partition.csv'), index=False)
    plot_variance_partition(partition, join(output_folder, 'variance_partition.png'))
    summary = partition.groupby('feature')['between_image_share'].median().sort_values()
    report += ['## how much of the variation is between images vs between cells of the same image',
               f'median between-image share over groups and features: {summary.median():.2f} '
               '(the rest is cell to cell variation inside an image)',
               as_text(summary.rename('median_between_image_share').reset_index(), '%.2f'), '']

    print('bimodality...')
    modes = bimodality(df, features)
    modes.to_csv(join(output_folder, 'bimodality.csv'), index=False)
    strong = modes[(modes['delta_bic'] > 10) & (modes['minor_share'] > 0.1)]
    report += ['## groups that split into two subpopulations on one feature',
               'delta_bic > 10 and minor component > 10% of the cells (values are scaled units)',
               as_text(strong.head(20), '%.2f') if len(strong) else 'none', '']

    print('cell classifier...')
    predictions = cell_probabilities(df, feature_sets)
    predictions.to_csv(join(output_folder, 'cell_predictions.csv'), index=False)
    probability_summary = summarize_probabilities(predictions)
    probability_summary.to_csv(join(output_folder, 'cell_prediction_summary.csv'), index=False)
    plot_own_probability(predictions, join(output_folder, 'own_group_probability.png'))
    for set_name in feature_sets:
        plot_cell_confusion(predictions, set_name, join(output_folder, f'cell_confusion_{set_name}.png'))
    report += ['## how many cells of each group look like their group (held-out images)',
               'frac_own: share of the cells whose most likely group is their own (chance 0.25); '
               'frac_confident_own: p(own) > 0.6',
               as_text(probability_summary[probability_summary['features'] == 'selected'], '%.2f'), '']

    compositions = [cluster_composition(df, column, output_folder) for column in cluster_columns]
    if compositions:
        composition = pd.concat(compositions, ignore_index=True)
        composition.to_csv(join(output_folder, 'cluster_composition.csv'), index=False)
        report += ['## how spread is each group over the clusters',
                   'entropy: 0 = all cells of the group in one cluster, 1 = evenly spread',
                   as_text(composition.pivot_table(index=['experiment', 'group'], columns='clustering',
                                                   values='entropy').reset_index(), '%.2f'), '']

    if {'x_2d', 'y_2d'}.issubset(df.columns):
        plot_embedding_per_group(df, join(output_folder, 'embedding_per_group.png'))

    with open(join(output_folder, 'report.md'), 'w') as file:
        file.write('\n'.join(report))
    print('\n'.join(report))
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'describes the cell to cell heterogeneity within the sorting (fc) groups'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-df', dest='input_df', required=True,
                        help='prepared_features.pickle (of prepare_features)')
    parser.add_argument('-f', '--features', dest='features', default=None,
                        help='csv with a "feature" column (default: selected_features.csv next to the input)')
    parser.add_argument('-r', '--raw-df', dest='raw_df', default=None,
                        help='raw_features.pickle (default: next to the input)')
    parser.add_argument('-k', '--clusters', dest='clusters', default=None,
                        help='clusters.csv of run_density_graph on the features (optional)')
    parser.add_argument('-m', '--image-clusters', dest='image_clusters', default=None,
                        help='clusters.csv of run_density_graph on the image embeddings (optional)')
    parser.add_argument('-p', '--pattern', dest='pattern', default=DEFAULT_PATTERN,
                        help='regex with named groups f, c and dose, applied to the image name')
    parser.add_argument('-s', '--feature-sets', dest='feature_sets', nargs='*', default=DEFAULT_FEATURE_SETS,
                        help='name=regex definitions of extra feature sets (on the prepared columns)')
    parser.add_argument('--n-bootstrap', dest='n_bootstrap', type=int, default=200,
                        help='image bootstraps for the effect size confidence intervals')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain the analysis')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    analyze_fc_cells(df_path=args_dict['input_df'],
                     features_path=args_dict['features'],
                     raw_path=args_dict['raw_df'],
                     clusters_path=args_dict['clusters'],
                     image_clusters_path=args_dict['image_clusters'],
                     pattern=args_dict['pattern'],
                     feature_set_definitions=args_dict['feature_sets'],
                     n_bootstrap=args_dict['n_bootstrap'],
                     output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
