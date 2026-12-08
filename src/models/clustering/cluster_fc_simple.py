# This module clusters the cells of each experiment with 4 methods and plots them next
# to the sorting (FC) groups, to see whether clusters match the groups:
#   - hdbscan: density based, finds the number of clusters itself, -1 = noise. Runs on a
#     10D UMAP of the PCA: in 15-30 PCA dimensions densities are too flat and every cell
#     ends up as noise
#   - average linkage: hierarchical, merges by the mean distance between clusters
#   - k-means: k round clusters around centroids
#   - ward: hierarchical, merges what least increases the within cluster variance
# k (average, k-means, ward) is 4 by default, the number of FC groups.
# Features: numeric columns (no ids / positions), at most 20% missing (filled with the
# median), robust scaled (median / IQR) and clipped to +-5, then PCA keeping 90% of the
# variance (at most 30 components). average, k-means and ward run on the PCA; plots use a
# 2D UMAP of it (first two PCs if umap is not installed).
# Input: one or more feature dfs (contours_df.pickle, cell_table.pickle...), one per experiment
# Outputs per experiment: <experiment>_clusters.png (map coloured by FC group and by each
# method), <experiment>_crosstabs.png (cells of each FC group in each cluster);
# clusters.csv (labels of every cell) and scores.csv (agreement of each method with the
# FC groups: adjusted rand index and adjusted mutual information, 0 = chance, 1 = identical)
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
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import adjusted_mutual_info_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters.plot_cytnuc_features import GROUP_NAMES
from src.plotters.plot_cytnuc_features import GROUP_COLORS
try:
    from umap import UMAP
except ImportError:
    UMAP = None

#################################################################
# globals
GROUP_PATTERN = r'_(f[+-]c[+-])_t\d+'
NOT_FEATURES = ('index', 'cx_coords', 'cy_coords')
METHODS = ('hdbscan', 'average', 'kmeans', 'ward')
RANDOM_STATE = 42


#################################################################
# features
def get_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Robust scaled, clipped features reduced by PCA (90% of the variance, at most 30 components)
    """
    features = [column for column in df.select_dtypes('number').columns
                if not column.endswith(NOT_FEATURES) and df[column].isna().mean() <= 0.2
                and df[column].nunique() > 1]
    values = df[features].fillna(df[features].median())
    iqr = (values.quantile(0.75) - values.quantile(0.25)).replace(0, 1)
    scaled = ((values - values.median()) / iqr).clip(-5, 5).to_numpy()
    n_components = min(30, *scaled.shape)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(scaled)
    keep = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1)
    print(f'  {len(features)} features -> {keep} principal components')

    return pca.transform(scaled)[:, :keep]


#################################################################
# clustering
def cluster(matrix: np.ndarray,
            k: int,
            min_cluster_size: int
            ) -> dict:
    """
    {method: labels}
    """
    dense = matrix if UMAP is None else UMAP(n_components=10, n_neighbors=30, min_dist=0.0,
                                             random_state=RANDOM_STATE).fit_transform(matrix)

    return {'hdbscan': HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(dense),
            'average': AgglomerativeClustering(n_clusters=k, linkage='average').fit_predict(matrix),
            'kmeans': KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(matrix),
            'ward': AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(matrix)}


def get_coords(matrix: np.ndarray) -> np.ndarray:
    """
    2D map for the plots
    """
    if UMAP is None:
        return matrix[:, :2]

    return UMAP(n_neighbors=min(30, len(matrix) - 1), min_dist=0.3, random_state=RANDOM_STATE).fit_transform(matrix)


#################################################################
# plots
def plot_clusters(coords: np.ndarray,
                  groups: pd.Series,
                  labels: dict,
                  title: str,
                  output_path: str
                  ) -> None:
    """
    Map coloured by FC group (first panel) and by the clusters of each method
    """
    fig, axes = plt.subplots(1, 1 + len(labels), figsize=(4.5 * (1 + len(labels)), 4.5))
    for name, color in GROUP_COLORS.items():
        mask = (groups == name).to_numpy()
        axes[0].scatter(coords[mask, 0], coords[mask, 1], s=6, color=color, label=f'{name} ({mask.sum()})')
    axes[0].legend(fontsize=7, markerscale=2, frameon=False)
    axes[0].set_title('FC group')
    for ax, (method, method_labels) in zip(axes[1:], labels.items()):
        clusters = sorted(set(method_labels))
        palette = dict(zip([c for c in clusters if c != -1], sns.color_palette('tab20', len(clusters))))
        palette[-1] = '#cccccc'
        ax.scatter(coords[:, 0], coords[:, 1], s=6, c=[palette[label] for label in method_labels])
        n_clusters = len([c for c in clusters if c != -1])
        noise = f', {np.mean(method_labels == -1):.0%} noise' if -1 in clusters else ''
        ax.set_title(f'{method} ({n_clusters} clusters{noise})')
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_crosstabs(groups: pd.Series,
                   labels: dict,
                   title: str,
                   output_path: str
                   ) -> None:
    """
    Share of each FC group's cells in each cluster (rows sum to 1), one panel per method
    """
    order = [name for name in GROUP_COLORS if name in set(groups)]
    fig, axes = plt.subplots(1, len(labels), figsize=(5 * len(labels), 3))
    for ax, (method, method_labels) in zip(axes, labels.items()):
        table = pd.crosstab(groups, method_labels, normalize='index').reindex(order)
        sns.heatmap(table, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=False, ax=ax,
                    annot_kws={'size': 7})
        ax.set_title(method)
        ax.set_xlabel('cluster')
        ax.set_ylabel('')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


#################################################################
# main pipeline
def run_clustering(paths: list,
                   names: list,
                   k: int,
                   min_cluster_size: int,
                   output_folder: str
                   ) -> None:
    """
    Clusters each experiment with every method, plots and scores against the FC groups
    """
    makedirs(output_folder, exist_ok=True)
    all_labels, scores = [], []
    for path, name in zip(paths, names):
        print(f'{name}:')
        df = pd.read_pickle(path)
        df['fc_group'] = df['image_name'].str.extract(GROUP_PATTERN)[0]
        df = df.dropna(subset=['fc_group']).reset_index(drop=True)
        groups = df['fc_group'].map(GROUP_NAMES)
        matrix = get_matrix(df)
        labels = cluster(matrix, k, min_cluster_size)
        coords = get_coords(matrix)
        plot_clusters(coords, groups, labels, f'{name} ({len(df)} cells)', join(output_folder, f'{name}_clusters.png'))
        plot_crosstabs(groups, labels, f'{name}: share of each FC group in each cluster',
                       join(output_folder, f'{name}_crosstabs.png'))
        for method, method_labels in labels.items():
            scores.append({'experiment': name, 'method': method, 'n_clusters': len(set(method_labels) - {-1}),
                           'ARI': adjusted_rand_score(df['fc_group'], method_labels),
                           'AMI': adjusted_mutual_info_score(df['fc_group'], method_labels)})
        all_labels.append(pd.DataFrame({'experiment': name, 'image_name': df['image_name'], 'index': df['index'],
                                        'fc_group': df['fc_group'], **labels}))

    pd.concat(all_labels).to_csv(join(output_folder, 'clusters.csv'), index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(join(output_folder, 'scores.csv'), index=False)
    print('\nagreement with the FC groups (0 = chance, 1 = identical)')
    print(scores.to_string(index=False, float_format='%.3f'))
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'hdbscan, average linkage, k-means and ward clustering coloured by FC group'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-dfs', dest='input_dfs', nargs='+', required=True,
                        help='feature dfs (pickle) with an image_name column, one per experiment')
    parser.add_argument('-n', '--names', dest='names', nargs='+', required=True,
                        help='experiment names, in the order of the input dfs')
    parser.add_argument('-k', '--n-clusters', dest='n_clusters', type=int, default=4,
                        help='clusters of average linkage, k-means and ward (default: 4 FC groups)')
    parser.add_argument('--min-cluster-size', dest='min_cluster_size', type=int, default=15,
                        help='smallest hdbscan cluster')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain the plots and tables')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    run_clustering(paths=args_dict['input_dfs'],
                   names=args_dict['names'],
                   k=args_dict['n_clusters'],
                   min_cluster_size=args_dict['min_cluster_size'],
                   output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
