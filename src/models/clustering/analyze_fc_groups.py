# This module analyses the cells by the sorting (FC) group written in the image name,
# e.g. 01_f+c-_t50.tif -> f = f+, c = c-, fc_group = f+c-, dose = 50.
# Each image holds a single sorted group, so the IMAGE (not the cell) is the replicate:
# cell level p-values would count the same well many times. Every test below therefore
# keeps images whole (group cross validation by image, labels permuted between images).
#   1. counts: cells and images per experiment x fc group x dose
#   2. embedding: the 2D map of run_density_graph (or a new UMAP) coloured by fc group
#   3. basic clustering: kmeans and ward (k = number of fc groups) on the PCA of the
#      prepared features, per experiment and pooled; ARI / AMI / Cramer's V of these AND
#      of the run_density_graph clusters against fc_group, f, c, dose and experiment.
#      This asks: does unsupervised structure follow the sorting groups?
#   4. separability: logistic regression predicting fc_group, f and c inside each
#      experiment, cross validated by image, balanced accuracy vs a null where the group
#      labels are shuffled BETWEEN images (within dose). Run on the selected features and
#      on each --feature-set (name=regex on the prepared columns, by default: shape,
#      cytoplasm texture, brightfield texture, brightfield intensity). Intensity of the
#      sorting marker can trivially follow the gate, shape and brightfield texture can't
#   5. feature effects of f and c: per feature, Cliff's delta of the IMAGE medians (+ vs -)
#      inside each experiment x dose x other factor stratum, averaged over strata;
#      p-value by permuting the factor between images inside the strata; BH FDR
#   6. plots of the top features: image medians per fc group, per experiment
# Outputs: group_counts.csv, embedding_by_group.png, clustering_vs_groups.csv,
# crosstab_*.png, separability.csv, confusion_*.png, effects_f.csv, effects_c.csv,
# top_features_*.png, image_medians.csv and report.md
##################################################################
# imports
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from os import makedirs
from os.path import join
from os.path import dirname
from os.path import exists
from argparse import ArgumentParser
from scipy.stats import false_discovery_control
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.models.clustering.run_density_graph import DEFAULT_PARAMS
from src.models.clustering.run_density_graph import load_prepared
from src.models.clustering.run_density_graph import pca_embed
from src.models.clustering.run_density_graph import umap_embed
from src.models.clustering.interpret_clusters import cliffs_delta
from src.models.clustering.interpret_clusters import cramers_v
from src.models.clustering.interpret_clusters import as_text

#################################################################
# globals
DEFAULT_PATTERN = r'_(?P<f>f[+-])(?P<c>c[+-])_t(?P<dose>\d+)'
DEFAULT_FEATURE_SETS = ['shape=^(area|area_box|radius_ratio|aspect|eccentricity|roundness|ii)$',
                        'cyto_texture=^grayscale_(lbp|glcm|local|spot)',
                        'bf_texture=^(red|green|blue)_(lbp|glcm|local|spot)',
                        'bf_intensity=^(red|green|blue)_(mean|median|min|max|sum|int_density)$']
METADATA_COLUMNS = ['cell_id', 'experiment', 'image_name', 'index', 'cx_coords', 'cy_coords',
                    'f', 'c', 'fc_group', 'dose', 'x_2d', 'y_2d']
CLUSTER_SUFFIX = '_cluster'
TARGETS = ('fc_group', 'f', 'c')
RANDOM_STATE = 42
N_TOP = 6


#################################################################
# loading
def add_groups(df: pd.DataFrame,
               pattern: str
               ) -> pd.DataFrame:
    """
    Parses f, c and dose from the image name, adding f, c, fc_group and dose columns
    """
    parsed = df['image_name'].str.extract(pattern)
    missing = parsed.isna().any(axis=1)
    if missing.any():
        print(f'warning: {missing.sum()} cells with no group in the image name are dropped '
              f'(e.g. {df.loc[missing, "image_name"].iloc[0]})')
    df = pd.concat([df, parsed], axis=1)[~missing].copy()
    df['fc_group'] = df['f'] + df['c']
    df['dose'] = 't' + df['dose']

    return df


def load_inputs(df_path: str,
                features_path: str | None,
                raw_path: str | None,
                clusters_path: str | None,
                pattern: str
                ) -> tuple:
    """
    Prepared (scaled) features, raw features (original units) and optional clusters,
    aligned on cell_id. Returns (prepared df, raw df, selected features, cluster columns)
    """
    prepared, features = load_prepared(df_path, features_path)
    raw = pd.read_pickle(raw_path or join(dirname(df_path), 'raw_features.pickle'))
    prepared = add_groups(prepared, pattern)
    raw = raw.set_index('cell_id').loc[prepared['cell_id']].reset_index()
    for column in ('f', 'c', 'fc_group', 'dose'):
        raw[column] = prepared[column].to_numpy()
    cluster_columns = []
    if clusters_path:
        clusters = pd.read_csv(clusters_path)
        cluster_columns = [column for column in clusters.columns if column.endswith(CLUSTER_SUFFIX)]
        keep = ['cell_id'] + cluster_columns + [column for column in ('x_2d', 'y_2d') if column in clusters]
        prepared = prepared.merge(clusters[keep], on='cell_id', how='left')

    return prepared, raw, features, cluster_columns


def get_feature_sets(df: pd.DataFrame,
                     selected: list,
                     definitions: list
                     ) -> dict:
    """
    {'selected': selected features, name: numeric columns matching regex, ...}
    from 'name=regex' definitions. Empty sets are skipped
    """
    candidates = [column for column in df.select_dtypes('number').columns
                  if column not in METADATA_COLUMNS and not column.endswith(CLUSTER_SUFFIX)
                  and column != 'gmm_probability' and df[column].isna().mean() <= 0.2]
    feature_sets = {'selected': selected}
    for definition in definitions:
        name, regex = definition.split('=', 1)
        columns = [column for column in candidates if re.search(regex, column)]
        if columns:
            feature_sets[name] = columns
        else:
            print(f'warning: feature set {name} ({regex}) matches no column, skipped')

    return feature_sets


#################################################################
# 1. counts and 2. embedding
def group_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cells and images per experiment x fc group x dose
    """
    return (df.groupby(['experiment', 'dose', 'fc_group'])
            .agg(n_cells=('cell_id', 'size'), n_images=('image_name', 'nunique'))
            .reset_index())


def plot_embedding_by_group(df: pd.DataFrame,
                            coords: np.ndarray,
                            output_path: str
                            ) -> None:
    """
    2D map, one panel per experiment, coloured by fc group, marker by dose
    """
    experiments = sorted(df['experiment'].unique())
    groups = sorted(df['fc_group'].unique())
    palette = dict(zip(groups, sns.color_palette('tab10', len(groups))))
    markers = dict(zip(sorted(df['dose'].unique()), ('o', '^', 's', 'D')))
    fig, axes = plt.subplots(1, len(experiments) + 1, figsize=(4.5 * (len(experiments) + 1), 4.5),
                             sharex=True, sharey=True)
    for ax, experiment in zip(axes, experiments + ['all']):
        ax.scatter(coords[:, 0], coords[:, 1], s=4, color='#dddddd')
        subset = df['experiment'] == experiment if experiment != 'all' else np.ones(len(df), bool)
        for (group, dose), part in df[subset].groupby(['fc_group', 'dose']):
            ax.scatter(coords[part.index, 0], coords[part.index, 1], s=9, alpha=0.8,
                       color=palette[group], marker=markers[dose], label=f'{group} {dose}')
        ax.set_title(experiment)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[-1].legend(fontsize=7, markerscale=1.5, loc='center left', bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# 3. basic clustering vs groups
def basic_clusterings(matrix: np.ndarray,
                      n_clusters: int
                      ) -> dict:
    """
    kmeans and ward labels on the PCA of the matrix
    """
    pca = pca_embed(matrix, DEFAULT_PARAMS, RANDOM_STATE)

    return {'kmeans': KMeans(n_clusters, n_init=20, random_state=RANDOM_STATE).fit_predict(pca),
            'ward': AgglomerativeClustering(n_clusters).fit_predict(pca)}


def score_against_groups(labels: pd.Series,
                         df: pd.DataFrame
                         ) -> list:
    """
    ARI / AMI / Cramer's V of the labels against each grouping variable
    """
    rows = []
    for variable in ('fc_group', 'f', 'c', 'dose', 'experiment', 'image_name'):
        if df[variable].nunique() < 2:
            continue
        v, p_value = cramers_v(labels, df[variable])
        rows.append({'variable': variable,
                     'ari': adjusted_rand_score(df[variable], labels),
                     'ami': adjusted_mutual_info_score(df[variable], labels),
                     'cramers_v': v, 'chi2_p_cells': p_value})

    return rows


def plot_crosstab(labels: pd.Series,
                  groups: pd.Series,
                  title: str,
                  output_path: str
                  ) -> None:
    """
    Fraction of each fc group (rows) in each cluster (columns)
    """
    table = pd.crosstab(groups, labels, normalize='index')
    fig, ax = plt.subplots(figsize=(1 + 0.6 * table.shape[1], 1 + 0.45 * table.shape[0]))
    sns.heatmap(table, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=False, ax=ax,
                annot_kws={'fontsize': 7})
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('cluster')
    ax.set_ylabel('')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def clustering_vs_groups(df: pd.DataFrame,
                         features: list,
                         cluster_columns: list,
                         output_folder: str
                         ) -> pd.DataFrame:
    """
    Basic clusterings (per experiment and pooled) and the run_density_graph clusters,
    scored against the groups
    """
    rows = []
    n_groups = df['fc_group'].nunique()
    for scope in ['all'] + sorted(df['experiment'].unique()):
        part = df if scope == 'all' else df[df['experiment'] == scope]
        k = part['fc_group'].nunique()
        labelings = basic_clusterings(part[features].to_numpy(dtype=float), k)
        if scope == 'all':
            for column in cluster_columns:
                labelings[column.replace(CLUSTER_SUFFIX, '')] = part[column].to_numpy()
        for name, labels in labelings.items():
            labels = pd.Series(labels, index=part.index, name='cluster')
            for row in score_against_groups(labels, part):
                rows.append({'scope': scope, 'method': name,
                             'n_clusters': labels[labels >= 0].nunique(), **row})
            if name in ('kmeans', 'ward') or scope == 'all':
                plot_crosstab(labels, part['fc_group'] + ' ' + part['dose'],
                              f'{name} ({scope}), rows sum to 1',
                              join(output_folder, f'crosstab_{name}_{scope}.png'))
    print(f'basic clustering used k = number of fc groups ({n_groups} pooled)')

    return pd.DataFrame(rows)


#################################################################
# 4. separability
def image_level_shuffle(df: pd.DataFrame,
                        target: str,
                        rng: np.random.Generator
                        ) -> np.ndarray:
    """
    Target labels shuffled between images of the same dose (cells keep their image's label)
    """
    images = df[['image_name', 'dose', target]].drop_duplicates('image_name')
    shuffled = images.copy()
    for _, part in images.groupby('dose'):
        shuffled.loc[part.index, target] = rng.permutation(part[target].to_numpy())

    return df['image_name'].map(shuffled.set_index('image_name')[target]).to_numpy()


def cv_balanced_accuracy(matrix: np.ndarray,
                         target: np.ndarray,
                         groups: np.ndarray,
                         n_splits: int
                         ) -> tuple:
    """
    Out of fold predictions of a logistic regression, folds split by image.
    Returns (balanced accuracy, predictions)
    """
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000))
    predictions = np.empty_like(target)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for train, test in folds.split(matrix, target, groups):
        predictions[test] = model.fit(matrix[train], target[train]).predict(matrix[test])

    return balanced_accuracy_score(target, predictions), predictions


def plot_confusion(target: np.ndarray,
                   predictions: np.ndarray,
                   title: str,
                   output_path: str
                   ) -> None:
    """
    Row normalised confusion matrix
    """
    classes = sorted(np.unique(target))
    matrix = confusion_matrix(target, predictions, labels=classes, normalize='true')
    fig, ax = plt.subplots(figsize=(1.5 + 0.7 * len(classes), 1 + 0.6 * len(classes)))
    sns.heatmap(matrix, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def separability(df: pd.DataFrame,
                 feature_sets: dict,
                 n_permutations: int,
                 output_folder: str
                 ) -> pd.DataFrame:
    """
    Image-grouped CV balanced accuracy of fc_group, f and c per experiment and feature set,
    with an image-level label shuffling null
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for experiment, part in df.groupby('experiment'):
        part = part.reset_index(drop=True)
        groups = part['image_name'].to_numpy()
        for set_name, columns in feature_sets.items():
            matrix = part[columns].to_numpy(dtype=float)
            for target in TARGETS:
                labels = part[target].to_numpy()
                n_images_min = part.drop_duplicates('image_name')[target].value_counts().min()
                if part[target].nunique() < 2 or n_images_min < 2:
                    continue
                n_splits = int(min(5, n_images_min))
                score, predictions = cv_balanced_accuracy(matrix, labels, groups, n_splits)
                null = np.array([cv_balanced_accuracy(matrix, image_level_shuffle(part, target, rng),
                                                      groups, n_splits)[0]
                                 for _ in range(n_permutations)])
                rows.append({'experiment': experiment, 'features': set_name, 'target': target,
                             'n_classes': part[target].nunique(), 'n_images': len(np.unique(groups)),
                             'balanced_accuracy': score, 'chance': 1 / part[target].nunique(),
                             'null_mean': null.mean(), 'null_95': np.quantile(null, 0.95),
                             'p_value': (1 + np.sum(null >= score)) / (1 + n_permutations)})
                if target == 'fc_group':
                    plot_confusion(labels, predictions, f'{experiment}, {set_name} features: '
                                   f'balanced acc {score:.2f}',
                                   join(output_folder, f'confusion_{experiment}_{set_name}.png'))
                print(f'  {experiment:8s} {set_name:9s} {target:8s} balanced acc {score:.2f} '
                      f'(null {null.mean():.2f})')

    return pd.DataFrame(rows)


#################################################################
# 5. feature effects
def stratified_image_delta(medians: pd.DataFrame,
                           feature: str,
                           factor: str,
                           strata: list
                           ) -> float:
    """
    Cliff's delta (+ vs -) of image medians in each stratum, averaged weighted by images
    """
    deltas, weights = [], []
    for _, part in medians.groupby(strata):
        plus = part.loc[part[factor].str.endswith('+'), feature].to_numpy(dtype=float)
        minus = part.loc[part[factor].str.endswith('-'), feature].to_numpy(dtype=float)
        if len(plus) and len(minus):
            deltas.append(cliffs_delta(plus, minus))
            weights.append(len(plus) + len(minus))
    if not deltas:
        return np.nan

    return float(np.average(deltas, weights=weights))


def factor_effects(raw: pd.DataFrame,
                   features: list,
                   factor: str,
                   n_permutations: int
                   ) -> pd.DataFrame:
    """
    Effect of one factor (f or c) on each feature: stratified Cliff's delta of image
    medians, p-value by permuting the factor between images inside the strata
    """
    other = 'c' if factor == 'f' else 'f'
    strata = ['experiment', 'dose', other]
    medians = raw.groupby(['image_name', 'experiment', 'dose', 'f', 'c'])[features].median().reset_index()
    rng = np.random.default_rng(RANDOM_STATE)
    permuted_factors = []
    for _ in range(n_permutations):
        shuffled = medians[factor].copy()
        for _, indexes in medians.groupby(strata).groups.items():
            shuffled.loc[indexes] = rng.permutation(medians.loc[indexes, factor].to_numpy())
        permuted_factors.append(shuffled)

    rows = []
    for feature in features:
        observed = stratified_image_delta(medians, feature, factor, strata)
        null = []
        for shuffled in permuted_factors:
            null.append(stratified_image_delta(medians.assign(**{factor: shuffled}), feature, factor, strata))
        null = np.abs(np.array(null))
        plus = raw[raw[factor].str.endswith('+')][feature]
        minus = raw[raw[factor].str.endswith('-')][feature]
        rows.append({'feature': feature, 'image_delta': observed,
                     'cell_delta_pooled': cliffs_delta(plus.to_numpy(float), minus.to_numpy(float)),
                     f'median_{factor}+': plus.median(), f'median_{factor}-': minus.median(),
                     'p_value': (1 + np.sum(null >= abs(observed) - 1e-12)) / (1 + n_permutations)})
    effects = pd.DataFrame(rows)
    effects['q_value'] = false_discovery_control(effects['p_value'].fillna(1))

    return effects.sort_values('p_value').reset_index(drop=True)


def plot_top_features(raw: pd.DataFrame,
                      effects: pd.DataFrame,
                      factor: str,
                      output_path: str
                      ) -> None:
    """
    Image medians of the top features per fc group, one row per feature, one column per experiment
    """
    top = effects['feature'].head(N_TOP).tolist()
    medians = raw.groupby(['image_name', 'experiment', 'dose', 'fc_group'])[top].median().reset_index()
    experiments = sorted(medians['experiment'].unique())
    order = sorted(medians['fc_group'].unique())
    fig, axes = plt.subplots(len(top), len(experiments), figsize=(3.6 * len(experiments), 2.4 * len(top)),
                             squeeze=False)
    for row, feature in enumerate(top):
        for column, experiment in enumerate(experiments):
            ax = axes[row, column]
            part = medians[medians['experiment'] == experiment]
            sns.boxplot(data=part, x='fc_group', y=feature, hue='dose', order=order, ax=ax,
                        showfliers=False, boxprops={'alpha': 0.35}, legend=False)
            sns.stripplot(data=part, x='fc_group', y=feature, hue='dose', order=order, ax=ax,
                          dodge=True, size=4, legend=(row == 0 and column == len(experiments) - 1))
            ax.set_xlabel('')
            ax.set_ylabel(feature if column == 0 else '', fontsize=8)
            if row == 0:
                ax.set_title(experiment)
    fig.suptitle(f'top features for {factor} (dots = image medians)', y=1.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


#################################################################
# main pipeline
def analyze_fc_groups(df_path: str,
                      features_path: str | None,
                      raw_path: str | None,
                      clusters_path: str | None,
                      pattern: str,
                      feature_set_definitions: list,
                      n_permutations: int,
                      output_folder: str
                      ) -> None:
    """
    Runs the group analysis and writes the report
    """
    makedirs(output_folder, exist_ok=True)
    df, raw, features, cluster_columns = load_inputs(df_path, features_path, raw_path, clusters_path, pattern)
    df = df.reset_index(drop=True)
    report = ['# FC group analysis', '',
              'The image is the replicate: every test keeps the cells of an image together.', '']

    counts = group_counts(df)
    counts.to_csv(join(output_folder, 'group_counts.csv'), index=False)
    report += ['## counts', as_text(counts.pivot_table(index=['dose', 'fc_group'], columns='experiment',
                                                        values='n_images').reset_index(), '%.0f'),
               '(images per group)', '']
    print(f'{len(df)} cells, {df["image_name"].nunique()} images, groups: {sorted(df["fc_group"].unique())}')

    print('embedding...')
    if {'x_2d', 'y_2d'}.issubset(df.columns) and df['x_2d'].notna().all():
        coords = df[['x_2d', 'y_2d']].to_numpy()
    else:
        matrix = pca_embed(df[features].to_numpy(dtype=float), DEFAULT_PARAMS, RANDOM_STATE)
        coords = umap_embed(matrix, 2, DEFAULT_PARAMS, RANDOM_STATE)[:, :2]
    plot_embedding_by_group(df, coords, join(output_folder, 'embedding_by_group.png'))

    print('basic clustering vs groups...')
    scores = clustering_vs_groups(df, features, cluster_columns, output_folder)
    scores.to_csv(join(output_folder, 'clustering_vs_groups.csv'), index=False)
    report += ['## does unsupervised clustering follow the groups?',
               'ARI/AMI ~0 = clusters unrelated to the variable, 1 = identical. Compare fc_group with '
               'image_name and experiment: clusters that follow images more than groups are batch',
               as_text(scores[scores['variable'].isin(['fc_group', 'f', 'c', 'experiment', 'image_name'])]
                       .pivot_table(index=['scope', 'method'], columns='variable', values='ami').reset_index(),
                       '%.3f'), '(AMI)', '']

    print('separability (image grouped CV)...')
    feature_sets = get_feature_sets(df, features, feature_set_definitions)
    print('feature sets: ' + ', '.join(f'{name} ({len(columns)})' for name, columns in feature_sets.items()))
    separation = separability(df, feature_sets, n_permutations // 10, output_folder)
    separation.to_csv(join(output_folder, 'separability.csv'), index=False)
    report += ['## can the groups be told apart from the cells? (supervised, new images)',
               'null = same model with group labels shuffled between images; p < 0.05 means the '
               'groups differ more than random sets of images do',
               as_text(separation.drop(columns=['n_classes']), '%.3f'), '']

    for factor in ('f', 'c'):
        print(f'feature effects of {factor}...')
        effect_features = [column for columns in feature_sets.values() for column in columns
                           if column in raw.columns]
        effect_features = list(dict.fromkeys(effect_features))
        effects = factor_effects(raw, effect_features, factor, n_permutations)
        plot_top_features(raw, effects, factor, join(output_folder, f'top_features_{factor}.png'))
        report += [f'## features that differ between {factor}+ and {factor}- (image medians, '
                   f'stratified by experiment x dose x {"c" if factor == "f" else "f"})',
                   'image_delta: Cliff\'s delta of image medians, + vs - (positive = higher in +)',
                   as_text(effects.head(12), '%.3g'), '']
        effects['feature_set'] = effects['feature'].map(
            lambda feature: ', '.join(name for name, columns in feature_sets.items() if feature in columns))
        effects.to_csv(join(output_folder, f'effects_{factor}.csv'), index=False)

    medians = raw.groupby(['experiment', 'dose', 'fc_group', 'image_name'])[features].median().reset_index()
    medians.to_csv(join(output_folder, 'image_medians.csv'), index=False)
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
    description = 'analyses cells by the sorting (fc) group written in the image name'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-df', dest='input_df', required=True,
                        help='prepared_features.pickle (of prepare_features)')
    parser.add_argument('-f', '--features', dest='features', default=None,
                        help='csv with a "feature" column (default: selected_features.csv next to the input)')
    parser.add_argument('-r', '--raw-df', dest='raw_df', default=None,
                        help='raw_features.pickle (default: next to the input)')
    parser.add_argument('-k', '--clusters', dest='clusters', default=None,
                        help='clusters.csv of run_density_graph (optional, compared with the groups)')
    parser.add_argument('-p', '--pattern', dest='pattern', default=DEFAULT_PATTERN,
                        help='regex with named groups f, c and dose, applied to the image name')
    parser.add_argument('-s', '--feature-sets', dest='feature_sets', nargs='*', default=DEFAULT_FEATURE_SETS,
                        help='name=regex definitions of extra feature sets (on the prepared columns) '
                             'for the separability and the feature effects')
    parser.add_argument('--n-permutations', dest='n_permutations', type=int, default=1000,
                        help='permutations of the feature tests (separability uses a tenth)')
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
    analyze_fc_groups(df_path=args_dict['input_df'],
                      features_path=args_dict['features'],
                      raw_path=args_dict['raw_df'],
                      clusters_path=args_dict['clusters'],
                      pattern=args_dict['pattern'],
                      feature_set_definitions=args_dict['feature_sets'],
                      n_permutations=args_dict['n_permutations'],
                      output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
