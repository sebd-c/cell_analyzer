# This module interprets clusters (from run_density_graph or stability, on handcrafted
# features OR on image embeddings) in terms of measurable cell properties, and tests
# whether they correspond to something real rather than to the algorithm or to artifacts.
# Clusters are joined by cell_id to raw_features.pickle (prepare_features), so every
# number is reported in original units.
#   1. description: per cluster vs the rest, median of each feature, fold change and
#      Cliff's delta (effect size, -1..1); features are marked 'used' (seen by the
#      clustering) or 'held_out'
#   2. surrogate rules: per cluster, a shallow decision tree (one vs rest) gives
#      human readable rules; its balanced accuracy on held out IMAGES (group cross
#      validation) says how faithfully the rules describe the cluster. A random forest
#      over all clusters gives the same fidelity measure and the permutation importance
#      of each feature
#   3. external validation: association of the clusters with variables the clustering
#      never saw (held out features, e.g. the x-gal brightfield channels, the experiment /
#      time point, the human label when available). Numeric variables are tested with the
#      eta2 of ranks and p-values from permuting cluster labels WITHIN each image, so
#      differences between images can't create the association
#   4. nuisance check: association with variables that should NOT define a phenotype
#      (image of origin, distance to the image border, any --nuisance column).
#      A cluster that is mostly one image, or mostly border cells, is likely an artifact
# Outputs: cluster_feature_effects.csv, top_effects.png, surrogate_rules.txt,
# surrogate_fidelity.csv, feature_importance.csv, external_validation.csv,
# label_enrichment.csv (if labels), nuisance.csv and report.md with the digest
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
from argparse import ArgumentParser
from scipy.stats import chi2_contingency
from scipy.stats import hypergeom
from scipy.stats import rankdata
from scipy.stats import false_discovery_control
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_text
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters

#################################################################
# globals
DEFAULT_HOLDOUT_REGEX = r'^(red|green|blue)_'
RANDOM_STATE = 42
N_TOP = 10


#################################################################
# loading
def load_inputs(clusters_path: str,
                cluster_column: str,
                raw_path: str,
                used_path: str | None,
                manifest_path: str | None
                ) -> tuple:
    """
    Joins cluster labels, raw features and (optionally) the crops manifest by cell_id.
    Returns (df, numeric feature columns, used feature names)
    """
    clusters = pd.read_csv(clusters_path)
    raw = pd.read_pickle(raw_path)
    metadata = ['cell_id', 'experiment', 'image_name', 'cx_coords', 'cy_coords']
    features = [column for column in raw.columns if column not in metadata]
    keep = [column for column in clusters.columns if column not in raw.columns or column == 'cell_id']
    df = raw.merge(clusters[keep], on='cell_id', how='inner')
    if manifest_path:
        manifest = pd.read_csv(manifest_path)
        df = df.merge(manifest[['cell_id', 'border_distance', 'touches_border']], on='cell_id', how='left')
    df = df[df[cluster_column].notna()].reset_index(drop=True)
    df[cluster_column] = df[cluster_column].astype(int)
    print(f'{len(df)} cells joined, {df[cluster_column].nunique()} clusters (noise = -1 included)')

    used = pd.read_csv(used_path)['feature'].tolist() if used_path else []

    return df, features, used


#################################################################
# 1. description
def cliffs_delta(inside: np.ndarray,
                 outside: np.ndarray
                 ) -> float:
    """
    P(inside > outside) - P(inside < outside), from ranks
    """
    inside, outside = inside[~np.isnan(inside)], outside[~np.isnan(outside)]
    if not len(inside) or not len(outside):
        return np.nan
    ranks = rankdata(np.concatenate([inside, outside]))
    u = ranks[:len(inside)].sum() - len(inside) * (len(inside) + 1) / 2

    return 2 * u / (len(inside) * len(outside)) - 1


def describe_clusters(df: pd.DataFrame,
                      cluster_column: str,
                      features: list,
                      used: list,
                      holdout_regex: str
                      ) -> pd.DataFrame:
    """
    Median, fold change and cliff's delta of every feature, per cluster vs rest
    """
    rows = []
    labels = df[cluster_column].to_numpy()
    for cluster in np.unique(labels):
        inside = labels == cluster
        for feature in features:
            values = df[feature].to_numpy(dtype=float)
            median_in, median_out = np.nanmedian(values[inside]), np.nanmedian(values[~inside])
            rows.append({'cluster': cluster,
                         'n_cells': int(inside.sum()),
                         'feature': feature,
                         'role': 'used' if feature in used
                         else 'held_out' if holdout_regex and re.search(holdout_regex, feature)
                         else 'not_used',
                         'median_cluster': median_in,
                         'median_rest': median_out,
                         'fold_change': median_in / median_out
                         if np.isfinite(median_out) and median_out != 0 else np.nan,
                         'cliffs_delta': cliffs_delta(values[inside], values[~inside])})

    return pd.DataFrame(rows)


def plot_top_effects(effects: pd.DataFrame,
                     output_path: str
                     ) -> None:
    """
    Heatmap of cliff's delta for the features with the largest effects in any cluster
    """
    table = effects.pivot(index='feature', columns='cluster', values='cliffs_delta')
    top = table.abs().max(axis=1).sort_values(ascending=False).index[:30]
    table = table.loc[top]
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * table.shape[1] + 4), 0.3 * len(top) + 2))
    sns.heatmap(table, cmap='RdBu_r', vmin=-1, vmax=1, center=0, ax=ax,
                annot=table.shape[1] <= 8, fmt='.2f', annot_kws={'size': 7})
    ax.set_title("cliff's delta, cluster vs rest (top 30 features)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# 2. surrogate rules
def group_cv_predictions(model,
                         matrix: np.ndarray,
                         target: np.ndarray,
                         groups: np.ndarray,
                         n_splits: int
                         ) -> np.ndarray:
    """
    Out of fold predictions, folds split by group (image), so no image is in train and test
    """
    predictions = np.empty_like(target)
    n_splits = min(n_splits, len(np.unique(groups)))
    for train, test in GroupKFold(n_splits=n_splits).split(matrix, target, groups):
        predictions[test] = model.fit(matrix[train], target[train]).predict(matrix[test])

    return predictions


def surrogate_rules(df: pd.DataFrame,
                    cluster_column: str,
                    features: list,
                    groups: np.ndarray,
                    max_depth: int,
                    output_folder: str
                    ) -> tuple:
    """
    One vs rest shallow trees (rules + group cv fidelity) and a random forest
    (multiclass fidelity + permutation importance). Noise cells are left out.
    Returns (fidelity df, importance df)
    """
    clustered = (df[cluster_column] >= 0).to_numpy()
    matrix = df.loc[clustered, features].to_numpy(dtype=float)
    matrix = np.where(np.isnan(matrix), np.nanmedian(matrix, axis=0), matrix)
    labels = df.loc[clustered, cluster_column].to_numpy()
    groups = groups[clustered]

    rows, texts = [], []
    for cluster in np.unique(labels):
        target = (labels == cluster).astype(int)
        tree = DecisionTreeClassifier(max_depth=max_depth, class_weight='balanced',
                                      min_samples_leaf=5, random_state=RANDOM_STATE)
        predicted = group_cv_predictions(tree, matrix, target, groups, 5)
        fidelity = balanced_accuracy_score(target, predicted)
        tree.fit(matrix, target)
        rows.append({'cluster': cluster, 'model': f'tree depth {max_depth}', 'balanced_accuracy': fidelity})
        texts.append(f'### cluster {cluster} ({target.sum()} cells), '
                     f'group cv balanced accuracy {fidelity:.2f}\n'
                     + export_text(tree, feature_names=features, class_names=['rest', f'cluster {cluster}'],
                                   decimals=3))

    forest = RandomForestClassifier(n_estimators=300, class_weight='balanced', min_samples_leaf=3,
                                    random_state=RANDOM_STATE, n_jobs=-1)
    predicted = group_cv_predictions(forest, matrix, labels, groups, 5)
    rows.append({'cluster': 'all', 'model': 'random forest', 'balanced_accuracy':
                 balanced_accuracy_score(labels, predicted)})
    forest.fit(matrix, labels)
    importance = permutation_importance(forest, matrix, labels, n_repeats=5, random_state=RANDOM_STATE,
                                        scoring='balanced_accuracy', n_jobs=-1)
    importance_df = pd.DataFrame({'feature': features,
                                  'importance_mean': importance.importances_mean,
                                  'importance_std': importance.importances_std}
                                 ).sort_values('importance_mean', ascending=False)

    with open(join(output_folder, 'surrogate_rules.txt'), 'w') as rules_file:
        rules_file.write('\n\n'.join(texts))

    return pd.DataFrame(rows), importance_df


#################################################################
# 3. external validation and 4. nuisance
def get_permuted_labels(labels: np.ndarray,
                        groups: np.ndarray,
                        n_permutations: int,
                        rng: np.random.Generator
                        ) -> np.ndarray:
    """
    (n_permutations + 1, n_cells) matrix of cluster codes (0..k-1) shuffled inside
    each group, the first row being the observed codes. Shared by every variable tested
    """
    codes = np.unique(labels, return_inverse=True)[1]
    permuted = np.empty((n_permutations + 1, len(codes)), dtype=np.int64)
    permuted[0] = codes
    group_indexes = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    for permutation in range(1, n_permutations + 1):
        for indexes in group_indexes:
            permuted[permutation, indexes] = rng.permutation(codes[indexes])

    return permuted


def permutation_eta2(values: np.ndarray,
                     permuted: np.ndarray
                     ) -> tuple:
    """
    Fraction of the rank variance explained by the clusters (kruskal-wallis effect size),
    observed and p-value over the permuted label rows. NaN cells are left out
    """
    valid = ~np.isnan(values)
    ranks = rankdata(values[valid])
    total = ((ranks - ranks.mean()) ** 2).sum()
    if total == 0:
        return np.nan, np.nan
    n_codes = permuted.max() + 1
    eta2 = np.empty(len(permuted))
    for row_index, row in enumerate(permuted[:, valid]):
        sums = np.bincount(row, weights=ranks, minlength=n_codes)
        counts = np.bincount(row, minlength=n_codes)
        nonzero = counts > 0
        eta2[row_index] = ((sums[nonzero] ** 2 / counts[nonzero]).sum() - len(ranks) * ranks.mean() ** 2) / total
    observed = eta2[0]

    return observed, (1 + np.sum(eta2[1:] >= observed - 1e-12)) / len(eta2)


def cramers_v(first: pd.Series,
              second: pd.Series
              ) -> tuple:
    """
    Cramer's V and chi2 p-value of two categorical variables
    """
    table = pd.crosstab(first, second)
    if min(table.shape) < 2:
        return np.nan, np.nan
    chi2, p_value, _, _ = chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))

    return v, p_value


def external_validation(df: pd.DataFrame,
                        cluster_column: str,
                        holdout_features: list,
                        groups: np.ndarray,
                        n_permutations: int
                        ) -> pd.DataFrame:
    """
    Association of the clusters with held out numeric features (within image permutations)
    and with the experiment
    """
    rng = np.random.default_rng(RANDOM_STATE)
    permuted = get_permuted_labels(df[cluster_column].to_numpy(), groups, n_permutations, rng)
    rows = []
    for feature in holdout_features:
        eta2, p_value = permutation_eta2(df[feature].to_numpy(dtype=float), permuted)
        rows.append({'variable': feature, 'kind': 'held_out feature', 'effect': 'rank eta2',
                     'value': eta2, 'p_value': p_value})
    if df['experiment'].nunique() > 1:
        v, p_value = cramers_v(df[cluster_column], df['experiment'])
        rows.append({'variable': 'experiment', 'kind': 'condition', 'effect': "cramer's V",
                     'value': v, 'p_value': p_value})

    result = pd.DataFrame(rows)
    if len(result):
        result['p_fdr'] = false_discovery_control(result['p_value'].fillna(1))

    return result


def label_enrichment(df: pd.DataFrame,
                     cluster_column: str,
                     label_column: str
                     ) -> tuple:
    """
    Per cluster and label value: fraction, overall fraction, fold enrichment and
    hypergeometric p-value; plus ARI and AMI between clusters and labels
    """
    labelled = df[df[label_column].notna()]
    rows = []
    n_total = len(labelled)
    for label_value in labelled[label_column].unique():
        n_label = int((labelled[label_column] == label_value).sum())
        for cluster in sorted(labelled[cluster_column].unique()):
            in_cluster = labelled[cluster_column] == cluster
            n_cluster = int(in_cluster.sum())
            hits = int((in_cluster & (labelled[label_column] == label_value)).sum())
            rows.append({'cluster': cluster, 'label': label_value, 'n_cluster': n_cluster,
                         'fraction_in_cluster': hits / n_cluster,
                         'fraction_overall': n_label / n_total,
                         'enrichment': (hits / n_cluster) / (n_label / n_total),
                         'p_value': hypergeom.sf(hits - 1, n_total, n_label, n_cluster)})
    scores = {'ari': adjusted_rand_score(labelled[label_column], labelled[cluster_column]),
              'ami': adjusted_mutual_info_score(labelled[label_column], labelled[cluster_column])}

    return pd.DataFrame(rows), scores


def nuisance_check(df: pd.DataFrame,
                   cluster_column: str,
                   nuisance_columns: list,
                   groups: np.ndarray,
                   n_permutations: int
                   ) -> tuple:
    """
    Association with image of origin (per experiment) and numeric nuisance columns.
    Returns (association df, per cluster artifact flags df)
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for experiment, experiment_df in df.groupby('experiment'):
        v, p_value = cramers_v(experiment_df[cluster_column], experiment_df['image_name'])
        rows.append({'variable': f'image ({experiment})', 'effect': "cramer's V", 'value': v, 'p_value': p_value})
    # permutation within experiment (within image would remove image level nuisances)
    permuted = get_permuted_labels(df[cluster_column].to_numpy(), df['experiment'].to_numpy(),
                                   n_permutations, rng)
    for column in nuisance_columns:
        if column not in df.columns:
            continue
        eta2, p_value = permutation_eta2(df[column].to_numpy(dtype=float), permuted)
        rows.append({'variable': column, 'effect': 'rank eta2', 'value': eta2, 'p_value': p_value})

    flags = []
    for cluster, cluster_df in df.groupby(cluster_column):
        image_share = cluster_df['cell_id'].str.rsplit('|', n=1).str[0].value_counts(normalize=True).iloc[0]
        row = {'cluster': cluster, 'n_cells': len(cluster_df),
               'n_images': cluster_df['cell_id'].str.rsplit('|', n=1).str[0].nunique(),
               'max_single_image_share': image_share}
        if 'touches_border' in cluster_df.columns:
            row['border_fraction'] = cluster_df['touches_border'].mean()
            row['border_fraction_overall'] = df['touches_border'].mean()
        flags.append(row)

    return pd.DataFrame(rows), pd.DataFrame(flags)


#################################################################
# main pipeline
def as_text(table: pd.DataFrame,
            float_format: str
            ) -> str:
    """
    Fixed width table inside a markdown code block
    """
    return '```\n' + table.to_string(index=False, float_format=float_format) + '\n```'


def interpret_clusters(clusters_path: str,
                       cluster_column: str,
                       raw_path: str,
                       used_path: str | None,
                       manifest_path: str | None,
                       holdout_regex: str,
                       rule_features: str,
                       label_column: str,
                       nuisance_columns: list,
                       max_depth: int,
                       n_permutations: int,
                       output_folder: str
                       ) -> None:
    """
    Runs the four analyses and writes the report
    """
    makedirs(output_folder, exist_ok=True)
    df, features, used = load_inputs(clusters_path, cluster_column, raw_path, used_path, manifest_path)
    features = [feature for feature in features if df[feature].notna().mean() > 0.8
                and df[feature].nunique() > 1]
    groups = (df['experiment'] + '|' + df['image_name']).to_numpy()
    holdout = [feature for feature in features if holdout_regex and re.search(holdout_regex, feature)]

    # rules use the features the clustering saw (handcrafted clusters) or all non held out
    # features (image clusters: which human-measurable properties describe them)
    if rule_features == 'used' and used:
        rule_columns = [feature for feature in used if feature in features]
    else:
        rule_columns = [feature for feature in features if feature not in holdout]

    print('1. describing clusters...')
    effects = describe_clusters(df, cluster_column, features, used, holdout_regex)
    effects.to_csv(join(output_folder, 'cluster_feature_effects.csv'), index=False)
    plot_top_effects(effects[effects['role'] != 'held_out'], join(output_folder, 'top_effects.png'))

    print('2. fitting surrogate rules...')
    fidelity, importance = surrogate_rules(df, cluster_column, rule_columns, groups, max_depth, output_folder)
    fidelity.to_csv(join(output_folder, 'surrogate_fidelity.csv'), index=False)
    importance.to_csv(join(output_folder, 'feature_importance.csv'), index=False)

    print('3. external validation...')
    external = external_validation(df, cluster_column, holdout, groups, n_permutations)
    external.to_csv(join(output_folder, 'external_validation.csv'), index=False)
    label_scores = None
    if label_column in df.columns and df[label_column].notna().any():
        enrichment, label_scores = label_enrichment(df, cluster_column, label_column)
        enrichment.to_csv(join(output_folder, 'label_enrichment.csv'), index=False)

    print('4. nuisance check...')
    nuisance, flags = nuisance_check(df, cluster_column, nuisance_columns, groups, n_permutations)
    nuisance.to_csv(join(output_folder, 'nuisance.csv'), index=False)
    flags.to_csv(join(output_folder, 'cluster_artifact_flags.csv'), index=False)

    # report
    lines = [f'# interpretation of {cluster_column}', '',
             f'{len(df)} cells, {df[cluster_column].nunique()} clusters', '',
             '## what defines each cluster (largest |cliff delta|, features not held out)']
    for cluster, cluster_effects in effects[effects['role'] != 'held_out'].groupby('cluster'):
        top = cluster_effects.reindex(cluster_effects['cliffs_delta'].abs().sort_values(ascending=False).index)
        described = ', '.join(f"{row.feature} {'↑' if row.cliffs_delta > 0 else '↓'} "
                              f'(δ={row.cliffs_delta:.2f}, x{row.fold_change:.2f})'
                              for row in top.head(5).itertuples())
        lines.append(f'- cluster {cluster} (n={top["n_cells"].iloc[0]}): {described}')
    lines += ['', '## surrogate fidelity (group cv by image, balanced accuracy; chance = 0.5 per tree)',
              as_text(fidelity, '%.3f'), '',
              '## external validation (variables never seen by the clustering)',
              as_text(external, '%.4f') if len(external) else 'none', '']
    if label_scores:
        lines += [f'labels: ARI {label_scores["ari"]:.3f}, AMI {label_scores["ami"]:.3f}', '']
    lines += ['## nuisance (should be weak)', as_text(nuisance, '%.4f'), '',
              as_text(flags, '%.3f'), '',
              '## reading guide',
              '- a real phenotype: stable (stability.py), described by rules with high fidelity on unseen images,',
              '  associated with held out biology (x-gal, time point, labels) and NOT with image/border',
              '- strong image or border association: likely acquisition/segmentation artifact',
              '- low fidelity for image clusters: the network sees something handcrafted features '
              "don't capture: check montages before believing it"]
    with open(join(output_folder, 'report.md'), 'w') as report_file:
        report_file.write('\n'.join(lines))

    print('\n' + '\n'.join(lines))
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'describes clusters in real units and tests them against held out biology and artifacts'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--clusters',
                        dest='clusters',
                        required=True,
                        help='csv with cell_id and a cluster column (clusters.csv of run_density_graph)')
    parser.add_argument('-k', '--cluster-column',
                        dest='cluster_column',
                        required=True,
                        help='cluster column to interpret (e.g. hdbscan_cluster)')
    parser.add_argument('-r', '--raw-features',
                        dest='raw_features',
                        required=True,
                        help='raw_features.pickle of prepare_features')
    parser.add_argument('-u', '--used-features',
                        dest='used_features',
                        default=None,
                        help='selected_features.csv of the clustered data (omit for image clusters)')
    parser.add_argument('--manifest',
                        dest='manifest',
                        default=None,
                        help='crops_manifest.csv (or a concatenation), adds border nuisance')
    parser.add_argument('--holdout-regex',
                        dest='holdout_regex',
                        default=DEFAULT_HOLDOUT_REGEX,
                        help='features used as external validation (default: brightfield rgb / x-gal)')
    parser.add_argument('--rule-features',
                        dest='rule_features',
                        default='used',
                        choices=['used', 'all'],
                        help='features given to the surrogate rules')
    parser.add_argument('-l', '--label-column',
                        dest='label_column',
                        default='label',
                        help='human label column, if present in the clusters csv')
    parser.add_argument('--nuisance',
                        dest='nuisance',
                        nargs='*',
                        default=['border_distance'],
                        help='numeric columns that should not define a phenotype')
    parser.add_argument('--max-depth',
                        dest='max_depth',
                        type=int,
                        default=3,
                        help='depth of the surrogate trees')
    parser.add_argument('--n-permutations',
                        dest='n_permutations',
                        type=int,
                        default=1000,
                        help='permutations of the within image tests')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain the interpretation')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    interpret_clusters(clusters_path=args_dict['clusters'],
                       cluster_column=args_dict['cluster_column'],
                       raw_path=args_dict['raw_features'],
                       used_path=args_dict['used_features'],
                       manifest_path=args_dict['manifest'],
                       holdout_regex=args_dict['holdout_regex'],
                       rule_features=args_dict['rule_features'],
                       label_column=args_dict['label_column'],
                       nuisance_columns=args_dict['nuisance'],
                       max_depth=args_dict['max_depth'],
                       n_permutations=args_dict['n_permutations'],
                       output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
