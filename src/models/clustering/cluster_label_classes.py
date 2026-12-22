# This module checks how the classes made from the manual labels (plot_label_classes: 4class
# and 8class, one set per label source) show up in the cytnuc features:
#   - unsupervised: k-means, ward, average linkage (k = number of classes of the scheme) and
#     hdbscan on the PCA of the features; agreement of the clusters with each source x scheme
#     (and with the treatment, as reference) by adjusted rand index (ARI) and adjusted mutual
#     information (AMI): 0 = chance, 1 = identical
#   - separability: silhouette of the classes on the PCA (-1..1, >0 = classes are compact
#     and apart) and balanced accuracy of a cross-validated logistic regression predicting the
#     class from the features (chance = 1 / number of classes). Folds are split by image, so
#     cells of the same image are never both in training and testing
# Feature sets:
#   - all: every numeric feature of cytoplasm and nucleus
#   - no_cyto_morpho: without the cytoplasm's morphological features, from which size and
#     starriness are judged (so the classes can't be "found" just by re-measuring the labels)
#   - cyto_morpho: only the cytoplasm's morphological features
#   - morpho_gray_texture: morphological and grayscale texture features of cytoplasm and
#     nucleus (lda_logreg_by_feature_type's types cyto_morpho, nuc_morpho,
#     cyto_grayscale_texture, nuc_grayscale_texture), without any colour channel
#   (-f chooses which sets run; default: all of them)
# Features are prepared as in cluster_fc_simple (robust scaled, clipped, PCA with 90% of the
# variance). One row per cytoplasm (first nucleus), rows with a -1 label are dropped.
# Input: the cytnuc df and the label csvs (as in plot_label_classes)
# Outputs (in -o), per feature set: maps.png (t-SNE coloured by every class set, by
# treatment and by each clustering method), crosstabs_<source>_<scheme>.png (share of each
# class in each cluster); scores.csv (all agreement / separability scores) and scores.png
##################################################################
# imports
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from sklearn.cluster import HDBSCAN
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import silhouette_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf
from src.plotters.plot_label_classes import SCHEMES
from src.plotters.plot_label_classes import register_classes
from src.plotters.plot_label_classes import get_source_name
from src.plotters.plot_label_classes import read_labels
from src.plotters.plot_label_classes import get_classes
from src.plotters.plot_label_classes import get_treatment
from src.models.df_based.lda_logreg_by_feature_type import get_feature_type

#################################################################
# globals
NOT_FEATURES = ('_index', '_cx_coords', '_cy_coords')
CYTO_MORPHO = [f'cyto_{feature}' for feature in pcf.MORPHO_FEATURES]
MORPHO_GRAY_TEXTURE_TYPES = ('cyto_morpho', 'nuc_morpho', 'cyto_grayscale_texture', 'nuc_grayscale_texture')
FEATURE_SETS = ('all', 'no_cyto_morpho', 'cyto_morpho', 'morpho_gray_texture')
TREATMENT_COLORS = {'ctr': '#7f7f7f', 'tmz50': '#17becf', 'tmz100': '#1f3a93'}
RANDOM_STATE = 42


#################################################################
# data
def load_data(input_df_path: str,
              label_paths: list
              ) -> tuple:
    """
    One row per cytoplasm with a class in every source x scheme;
    returns (df, [class columns])
    """
    df = pd.read_pickle(input_df_path).reset_index(drop=True)
    class_columns = []
    for label_path in label_paths:
        source = get_source_name(label_path)
        labels_df = get_classes(read_labels(label_path))
        for scheme in SCHEMES:
            column = f'{source}__{scheme}'
            df[column] = labels_df[scheme]
            class_columns.append(column)
    df = df.dropna(subset=class_columns)
    df = df.drop_duplicates(subset=pcf.CYTO_KEYS).reset_index(drop=True)
    df['treatment'] = get_treatment(df['cyto_image_name'])

    return df, class_columns


def get_feature_sets(df: pd.DataFrame) -> dict:
    """
    {feature set name: [columns]}
    """
    features = [column for column in df.select_dtypes('number').columns
                if column.startswith(('cyto_', 'nuc_')) and not column.endswith(NOT_FEATURES)
                and df[column].isna().mean() <= 0.2 and df[column].nunique() > 1]

    return {'all': features,
            'no_cyto_morpho': [feature for feature in features if feature not in CYTO_MORPHO],
            'cyto_morpho': [feature for feature in features if feature in CYTO_MORPHO],
            'morpho_gray_texture': [feature for feature in features
                                    if get_feature_type(feature) in MORPHO_GRAY_TEXTURE_TYPES]}


def get_matrix(df: pd.DataFrame,
               features: list
               ) -> np.ndarray:
    """
    Robust scaled, clipped features reduced by PCA (90% of the variance, at most 30 components)
    """
    values = df[features].fillna(df[features].median())
    iqr = (values.quantile(0.75) - values.quantile(0.25)).replace(0, 1)
    scaled = ((values - values.median()) / iqr).clip(-5, 5).to_numpy()
    pca = PCA(n_components=min(30, *scaled.shape), random_state=RANDOM_STATE).fit(scaled)
    keep = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1)
    print(f'  {len(features)} features -> {keep} principal components')

    return pca.transform(scaled)[:, :keep]


#################################################################
# clustering and scores
def cluster(matrix: np.ndarray,
            k: int
            ) -> dict:
    """
    {method: labels}
    """
    return {f'kmeans_k{k}': KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(matrix),
            f'ward_k{k}': AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(matrix),
            f'average_k{k}': AgglomerativeClustering(n_clusters=k, linkage='average').fit_predict(matrix)}


def get_separability(matrix: np.ndarray,
                     classes: pd.Series,
                     groups: pd.Series
                     ) -> dict:
    """
    Silhouette of the classes and image-grouped cross-validated balanced accuracy
    """
    min_class = classes.value_counts().min()
    n_splits = int(min(5, max(2, min_class)))
    model = LogisticRegression(max_iter=3000, class_weight='balanced', C=0.1)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    predicted = cross_val_predict(model, matrix, classes, groups=groups, cv=cv)

    return {'silhouette': silhouette_score(matrix, classes),
            'balanced_accuracy': balanced_accuracy_score(classes, predicted),
            'chance': 1 / classes.nunique()}


#################################################################
# plots
def scatter_categories(ax: plt.Axes,
                       coords: np.ndarray,
                       values: pd.Series,
                       palette: dict,
                       title: str
                       ) -> None:
    """
    Map coloured by a categorical column, with counts in the legend
    """
    for name, color in palette.items():
        mask = (values == name).to_numpy()
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1], s=5, color=color, label=f'{name} ({mask.sum()})')
    ax.legend(fontsize=6, markerscale=2, frameon=False, loc='best')
    ax.set_title(title, fontsize=9)


def plot_maps(coords: np.ndarray,
              df: pd.DataFrame,
              class_columns: list,
              labels: dict,
              title: str,
              output_path: str
              ) -> None:
    """
    t-SNE coloured by every class set, by treatment and by each clustering
    """
    panels = len(class_columns) + 1 + len(labels)
    cols = 4
    rows = int(np.ceil(panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes = axes.ravel()
    for ax, column in zip(axes, class_columns):
        order = pcf.get_group_order(df, column)
        scatter_categories(ax, coords, df[column], pcf.get_group_palette(order), column.replace('__', ' | '))
    scatter_categories(axes[len(class_columns)], coords, df['treatment'], TREATMENT_COLORS, 'treatment')
    for ax, (method, method_labels) in zip(axes[len(class_columns) + 1:], labels.items()):
        clusters = sorted(set(method_labels) - {-1})
        palette = dict(zip(clusters, sns.color_palette('tab20', len(clusters))))
        palette[-1] = '#cccccc'
        ax.scatter(coords[:, 0], coords[:, 1], s=5, c=[palette[label] for label in method_labels])
        ax.set_title(f'{method} ({len(clusters)} clusters)', fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[panels:]:
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_crosstabs(classes: pd.Series,
                   labels: dict,
                   title: str,
                   output_path: str
                   ) -> None:
    """
    Share of each class's cells in each cluster (rows sum to 1), one panel per method
    """
    order = pcf.get_group_order(classes.to_frame('class'), 'class')
    fig, axes = plt.subplots(1, len(labels), figsize=(5.5 * len(labels), 0.45 * len(order) + 2))
    for ax, (method, method_labels) in zip(axes, labels.items()):
        table = pd.crosstab(classes.to_numpy(), method_labels, normalize='index').reindex(order)
        sns.heatmap(table, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=False, ax=ax,
                    annot_kws={'size': 7})
        ax.set_title(method)
        ax.set_xlabel('cluster')
        ax.set_ylabel('')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def plot_scores(scores: pd.DataFrame,
                output_path: str
                ) -> None:
    """
    Best clustering AMI, silhouette and balanced accuracy (over chance) per class set and feature set
    """
    best_ami = (scores[scores['method'] != 'separability'].groupby(['feature_set', 'target'])['AMI'].max()
                .rename('best clustering AMI'))
    separability = scores[scores['method'] == 'separability'].set_index(['feature_set', 'target'])
    table = pd.concat([best_ami,
                       separability['silhouette'],
                       (separability['balanced_accuracy'] - separability['chance']).rename('bal. accuracy - chance')],
                      axis=1).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for ax, metric in zip(axes, table.columns[2:]):
        sns.barplot(data=table, x='target', y=metric, hue='feature_set', ax=ax)
        ax.tick_params(axis='x', rotation=35)
        for label in ax.get_xticklabels():
            label.set_ha('right')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title(metric)
        ax.set_xlabel('')
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close(fig)


#################################################################
# main pipeline
def run_clustering(input_df_path: str,
                   label_paths: list,
                   output_folder: str,
                   min_cluster_size: int,
                   feature_sets: list = FEATURE_SETS
                   ) -> None:
    """
    Clusters every chosen feature set and scores the clusters / separability against every class set
    """
    register_classes()
    makedirs(output_folder, exist_ok=True)
    df, class_columns = load_data(input_df_path, label_paths)
    targets = class_columns + ['treatment']
    print(f'{len(df)} cytoplasms')

    scores, all_labels = [], df[pcf.CYTO_KEYS + targets].copy()
    available = get_feature_sets(df)
    unknown = [name for name in feature_sets if name not in available]
    if unknown:
        raise ValueError(f'unknown feature sets {unknown}; available: {list(available)}')
    for set_name, features in ((name, available[name]) for name in feature_sets):
        print(f'{set_name}:')
        set_folder = join(output_folder, set_name)
        makedirs(set_folder, exist_ok=True)
        matrix = get_matrix(df, features)

        labels = {}
        for k in sorted({df[column].nunique() for column in class_columns}):
            labels.update(cluster(matrix, k))
        labels['hdbscan'] = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(matrix)
        coords = TSNE(perplexity=30, init='pca', random_state=RANDOM_STATE).fit_transform(matrix)

        plot_maps(coords, df, class_columns, labels, f'{set_name} ({len(features)} features, {len(df)} cells)',
                  join(set_folder, 'maps.png'))
        for column in class_columns:
            k = df[column].nunique()
            matching = {method: method_labels for method, method_labels in labels.items()
                        if method.endswith(f'_k{k}') or method == 'hdbscan'}
            plot_crosstabs(df[column], matching, f'{set_name} | {column.replace("__", " | ")}: '
                                                 f'share of each class in each cluster',
                           join(set_folder, f'crosstabs_{column.replace("__", "_")}.png'))

        for target in targets:
            for method, method_labels in labels.items():
                scores.append({'feature_set': set_name, 'target': target, 'method': method,
                               'n_clusters': len(set(method_labels) - {-1}),
                               'ARI': adjusted_rand_score(df[target], method_labels),
                               'AMI': adjusted_mutual_info_score(df[target], method_labels)})
            scores.append({'feature_set': set_name, 'target': target, 'method': 'separability',
                           **get_separability(matrix, df[target], df['cyto_image_name'])})
        all_labels = all_labels.join(pd.DataFrame(labels).add_prefix(f'{set_name}__'))

    scores = pd.DataFrame(scores)
    scores.to_csv(join(output_folder, 'scores.csv'), index=False)
    all_labels.to_csv(join(output_folder, 'clusters.csv'), index=False)
    plot_scores(scores, join(output_folder, 'scores.png'))

    summary = scores[scores['method'] == 'separability'][['feature_set', 'target', 'silhouette',
                                                           'balanced_accuracy', 'chance']]
    summary = summary.merge(scores[scores['method'] != 'separability'].groupby(['feature_set', 'target'])
                            [['ARI', 'AMI']].max().add_prefix('best_').reset_index())
    print(summary.to_string(index=False, float_format='%.3f'))
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='clusters the cytnuc features and scores them against label classes')
    parser.add_argument('-i', '--input-dataframe',
                        dest='input_dataframe',
                        required=True,
                        help='defines path to input cytnuc pickle (contours_cytnuc.pickle)')
    parser.add_argument('-l', '--label-csvs',
                        dest='label_csvs',
                        required=True,
                        nargs='+',
                        help='defines paths to label csvs (to_label_contours_<source>.csv), one per label source')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')
    parser.add_argument('-m', '--min-cluster-size',
                        dest='min_cluster_size',
                        required=False,
                        type=int,
                        default=20,
                        help='defines hdbscan\'s minimum cluster size')
    parser.add_argument('-f', '--feature-sets',
                        dest='feature_sets',
                        required=False,
                        nargs='+',
                        default=list(FEATURE_SETS),
                        choices=FEATURE_SETS,
                        help='defines which feature sets to cluster (default: all)')

    return vars(parser.parse_args())


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    run_clustering(input_df_path=args_dict['input_dataframe'],
                   label_paths=args_dict['label_csvs'],
                   output_folder=args_dict['output_folder'],
                   min_cluster_size=args_dict['min_cluster_size'],
                   feature_sets=args_dict['feature_sets'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
