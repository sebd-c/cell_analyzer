# This module clusters cells with three methods that don't assume k round, equal sized
# clusters (unlike kmeans), on a shared embedding of the prepared features
# (output of prepare_features):
#   - hdbscan: density based, finds the number of clusters itself and leaves cells
#     that belong to no dense group as noise (-1), where rare phenotypes may hide
#   - graph: community detection (leiden if leidenalg/igraph are installed, louvain
#     from networkx otherwise) on a k nearest neighbour graph weighted by shared
#     neighbours (phenograph style); --resolution sets coarse/fine partitions
#   - gmm: gaussian mixture, number of components by BIC; gives each cell a
#     membership probability, so cells between states show up as uncertain
# Embedding: PCA keeping --pca-variance of the variance; if umap-learn is installed
# hdbscan and graph run on a --umap-dims umap of that PCA (gmm always on PCA)
# Outputs: clusters.csv (metadata + labels of each method + 2d coords + gmm probability),
# metrics.csv, gmm_bic.png, 2d embedding plots per method, crosstabs of clusters vs
# experiment / image (clusters made of one image are likely artifacts) and vs the
# label column if present, and the per cluster median of every feature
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
from os.path import dirname
from argparse import ArgumentParser
from scipy import sparse
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters

try:
    from umap import UMAP
except ImportError:
    UMAP = None

try:
    import igraph
    import leidenalg
except ImportError:
    igraph = None
    leidenalg = None

#################################################################
# globals
RANDOM_STATE = 42
METHODS = ('hdbscan', 'graph', 'gmm')

DEFAULT_PARAMS = {'pca_variance': 0.9,
                  'max_pca': 30,
                  'umap_dims': 10,
                  'umap_neighbors': 30,
                  'min_cluster_size': 15,
                  'min_samples': None,
                  'graph_k': 20,
                  'resolution': 1.0,
                  'gmm_k': 'auto',
                  'gmm_k_min': 2,
                  'gmm_k_max': 10}


#################################################################
# loading
def load_prepared(df_path: str,
                  features_path: str | None
                  ) -> tuple:
    """
    Reads the prepared df and the list of features to use.
    Returns (df, feature columns)
    """
    df = pd.read_pickle(df_path)
    features_path = features_path or join(dirname(df_path), 'selected_features.csv')
    features = pd.read_csv(features_path)['feature'].tolist()

    return df, features


#################################################################
# embedding
def pca_embed(matrix: np.ndarray,
              params: dict,
              seed: int
              ) -> np.ndarray:
    """
    PCA keeping params['pca_variance'] of the variance, at most params['max_pca'] components
    """
    n_max = min(params['max_pca'], matrix.shape[0] - 1, matrix.shape[1])
    pca = PCA(n_components=n_max, random_state=seed).fit(matrix)
    n_keep = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), params['pca_variance']) + 1)
    n_keep = max(2, min(n_keep, n_max))

    return pca.transform(matrix)[:, :n_keep]


def umap_embed(matrix: np.ndarray,
               n_components: int,
               params: dict,
               seed: int
               ) -> np.ndarray:
    """
    UMAP of the matrix (returned unchanged if umap-learn is not installed)
    """
    if UMAP is None:
        return matrix

    return UMAP(n_components=n_components,
                n_neighbors=min(params['umap_neighbors'], matrix.shape[0] - 1),
                min_dist=0.0,
                random_state=seed).fit_transform(matrix)


#################################################################
# clustering methods
def run_hdbscan(embedding: np.ndarray,
                params: dict
                ) -> np.ndarray:
    """
    HDBSCAN labels, -1 is noise
    """
    return HDBSCAN(min_cluster_size=params['min_cluster_size'],
                   min_samples=params['min_samples']).fit_predict(embedding)


def shared_neighbour_graph(embedding: np.ndarray,
                           k: int
                           ) -> sparse.csr_matrix:
    """
    kNN graph whose edges are weighted by the jaccard index of the two
    cells' neighbourhoods (as in phenograph)
    """
    k = min(k, embedding.shape[0] - 1)
    knn = kneighbors_graph(embedding, n_neighbors=k, include_self=False)
    shared = (knn @ knn.T).tocsr()
    edges = ((knn + knn.T) > 0).astype(float).tocsr()
    weights = edges.multiply(shared)
    weights.data = weights.data / (2 * k - weights.data)
    weights.eliminate_zeros()

    return sparse.triu(weights, k=1).tocoo()


def run_graph(embedding: np.ndarray,
              params: dict,
              seed: int
              ) -> np.ndarray:
    """
    Leiden (or louvain) communities of the shared neighbour graph
    """
    graph = shared_neighbour_graph(embedding, params['graph_k'])
    n_cells = embedding.shape[0]

    if leidenalg is not None:
        ig = igraph.Graph(n=n_cells, edges=list(zip(graph.row, graph.col)))
        partition = leidenalg.find_partition(ig,
                                             leidenalg.RBConfigurationVertexPartition,
                                             weights=graph.data.tolist(),
                                             resolution_parameter=params['resolution'],
                                             seed=seed)
        return np.array(partition.membership)

    import networkx as nx
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(n_cells))
    nx_graph.add_weighted_edges_from(zip(graph.row, graph.col, graph.data))
    communities = nx.community.louvain_communities(nx_graph,
                                                   resolution=params['resolution'],
                                                   seed=seed)
    labels = np.empty(n_cells, dtype=int)
    for index, community in enumerate(sorted(communities, key=len, reverse=True)):
        labels[list(community)] = index

    return labels


def gmm_bic_curve(embedding: np.ndarray,
                  params: dict,
                  seed: int
                  ) -> pd.DataFrame:
    """
    BIC of a full covariance GMM for each k in the configured range
    """
    rows = []
    for k in range(params['gmm_k_min'], params['gmm_k_max'] + 1):
        gmm = GaussianMixture(n_components=k, covariance_type='full',
                              n_init=3, random_state=seed).fit(embedding)
        rows.append({'k': k, 'bic': gmm.bic(embedding)})

    return pd.DataFrame(rows)


def run_gmm(embedding: np.ndarray,
            params: dict,
            seed: int
            ) -> tuple:
    """
    GMM labels and max membership probability; k fixed or chosen by BIC.
    Returns (labels, max probability, chosen k, bic df or None)
    """
    bic = None
    k = params['gmm_k']
    if k == 'auto':
        bic = gmm_bic_curve(embedding, params, seed)
        k = int(bic.loc[bic['bic'].idxmin(), 'k'])
    gmm = GaussianMixture(n_components=int(k), covariance_type='full',
                          n_init=3, random_state=seed).fit(embedding)
    probabilities = gmm.predict_proba(embedding)

    return probabilities.argmax(axis=1), probabilities.max(axis=1), int(k), bic


def cluster_matrix(matrix: np.ndarray,
                   method: str,
                   params: dict,
                   seed: int = RANDOM_STATE
                   ) -> np.ndarray:
    """
    Full pipeline (embedding + clustering) for one method, returns labels.
    Used by the stability module to re-run the exact same procedure
    """
    pca = pca_embed(matrix, params, seed)
    if method == 'gmm':
        return run_gmm(pca, params, seed)[0]

    embedding = umap_embed(pca, params['umap_dims'], params, seed)
    if method == 'hdbscan':
        return run_hdbscan(embedding, params)

    return run_graph(embedding, params, seed)


#################################################################
# evaluation and plots
def get_metrics(embedding: np.ndarray,
                labels: np.ndarray,
                method: str
                ) -> dict:
    """
    Number of clusters, noise fraction, silhouette and davies-bouldin (noise excluded)
    """
    clustered = labels >= 0
    n_clusters = len(np.unique(labels[clustered]))
    row = {'method': method,
           'n_clusters': n_clusters,
           'noise_fraction': round(1 - clustered.mean(), 4),
           'silhouette': np.nan,
           'davies_bouldin': np.nan}
    if 1 < n_clusters < clustered.sum():
        row['silhouette'] = round(silhouette_score(embedding[clustered], labels[clustered]), 4)
        row['davies_bouldin'] = round(davies_bouldin_score(embedding[clustered], labels[clustered]), 4)

    return row


def plot_embedding(coords: np.ndarray,
                   labels: np.ndarray,
                   title: str,
                   output_path: str
                   ) -> None:
    """
    2d scatter colored by cluster, noise in light grey
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    noise = labels < 0
    ax.scatter(coords[noise, 0], coords[noise, 1], s=4, c='#cccccc', label='noise')
    clusters = np.unique(labels[~noise])
    palette = sns.color_palette('tab20', max(len(clusters), 1))
    for color, cluster in zip(palette, clusters):
        selected = labels == cluster
        ax.scatter(coords[selected, 0], coords[selected, 1], s=6, color=color, label=str(cluster))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    if len(clusters) <= 20:
        ax.legend(fontsize=7, markerscale=2, loc='best')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_crosstab(labels: pd.Series,
                  groups: pd.Series,
                  title: str,
                  output_path: str
                  ) -> pd.DataFrame:
    """
    Heatmap of the fraction of each cluster (rows) coming from each group (columns)
    """
    table = pd.crosstab(labels, groups, normalize='index')
    fig, ax = plt.subplots(figsize=(max(6, 0.4 * table.shape[1] + 3), max(4, 0.4 * table.shape[0] + 2)))
    sns.heatmap(table, cmap='viridis', vmin=0, vmax=1, annot=table.shape[1] <= 10, fmt='.2f', ax=ax)
    ax.set_title(title)
    ax.set_ylabel('cluster')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return table


def plot_bic(bic: pd.DataFrame,
             output_path: str
             ) -> None:
    """
    BIC curve of the gmm
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(bic['k'], bic['bic'], marker='o')
    ax.set_xlabel('number of components k')
    ax.set_ylabel('BIC (lower is better)')
    ax.set_title('gmm BIC')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# main pipeline
def run_clustering(df_path: str,
                   features_path: str | None,
                   methods: list,
                   params: dict,
                   label_column: str,
                   output_folder: str
                   ) -> None:
    """
    Runs the chosen methods on the shared embedding, saving labels, metrics and plots
    """
    makedirs(output_folder, exist_ok=True)
    df, features = load_prepared(df_path, features_path)
    matrix = df[features].to_numpy(dtype=float)
    print(f'{len(df)} cells, {len(features)} features')
    if UMAP is None:
        print('umap-learn not installed: hdbscan and graph run on PCA')
    if 'graph' in methods and leidenalg is None:
        print('leidenalg/igraph not installed: graph uses louvain (networkx)')

    pca = pca_embed(matrix, params, RANDOM_STATE)
    print(f'PCA: {pca.shape[1]} components kept')
    embedding = umap_embed(pca, params['umap_dims'], params, RANDOM_STATE)
    coords = umap_embed(pca, 2, params, RANDOM_STATE)[:, :2]

    result = df[[column for column in df.columns if column not in features]].copy()
    result['x_2d'], result['y_2d'] = coords[:, 0], coords[:, 1]
    metrics = []
    for method in methods:
        print(f'running {method}...')
        if method == 'gmm':
            labels, probability, k, bic = run_gmm(pca, params, RANDOM_STATE)
            result['gmm_probability'] = probability
            if bic is not None:
                plot_bic(bic, join(output_folder, 'gmm_bic.png'))
                bic.to_csv(join(output_folder, 'gmm_bic.csv'), index=False)
            space = pca
        elif method == 'hdbscan':
            labels = run_hdbscan(embedding, params)
            space = embedding
        else:
            labels = run_graph(embedding, params, RANDOM_STATE)
            space = embedding

        result[f'{method}_cluster'] = labels
        metrics.append(get_metrics(space, labels, method))
        plot_embedding(coords, labels, method, join(output_folder, f'{method}_embedding.png'))
        plot_crosstab(result[f'{method}_cluster'], result['experiment'], f'{method}: experiment per cluster',
                      join(output_folder, f'{method}_vs_experiment.png'))

        # image purity: largest share of a cluster coming from a single image
        image_share = pd.crosstab(result[f'{method}_cluster'], result['cell_id'].str.rsplit('|', n=1).str[0],
                                  normalize='index').max(axis=1)
        metrics[-1]['max_single_image_share'] = round(image_share[image_share.index >= 0].max(), 4)

        if label_column in result.columns and result[label_column].notna().any():
            plot_crosstab(result[f'{method}_cluster'], result[label_column], f'{method}: {label_column} per cluster',
                          join(output_folder, f'{method}_vs_{label_column}.png'))

        # per cluster feature medians (scaled units)
        profile = df[features].groupby(labels).median()
        profile.index.name = f'{method}_cluster'
        profile.to_csv(join(output_folder, f'{method}_cluster_profiles.csv'))

    result.to_csv(join(output_folder, 'clusters.csv'), index=False)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(join(output_folder, 'metrics.csv'), index=False)

    print('\n' + metrics_df.to_string(index=False))
    print('\nmax_single_image_share close to 1 means a cluster comes mostly from one image (likely artifact)')
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def add_params_args(parser: ArgumentParser) -> None:
    """
    Adds embedding/clustering parameters to a parser (shared with the stability module)
    """
    parser.add_argument('--pca-variance', dest='pca_variance', type=float, default=DEFAULT_PARAMS['pca_variance'],
                        help='fraction of variance kept by the PCA')
    parser.add_argument('--max-pca', dest='max_pca', type=int, default=DEFAULT_PARAMS['max_pca'],
                        help='maximum number of PCA components')
    parser.add_argument('--umap-dims', dest='umap_dims', type=int, default=DEFAULT_PARAMS['umap_dims'],
                        help='umap dimensions used for clustering (if umap-learn is installed)')
    parser.add_argument('--umap-neighbors', dest='umap_neighbors', type=int,
                        default=DEFAULT_PARAMS['umap_neighbors'], help='umap n_neighbors')
    parser.add_argument('--min-cluster-size', dest='min_cluster_size', type=int,
                        default=DEFAULT_PARAMS['min_cluster_size'], help='hdbscan min_cluster_size')
    parser.add_argument('--min-samples', dest='min_samples', type=int, default=DEFAULT_PARAMS['min_samples'],
                        help='hdbscan min_samples (default: min_cluster_size)')
    parser.add_argument('--graph-k', dest='graph_k', type=int, default=DEFAULT_PARAMS['graph_k'],
                        help='neighbours of the graph')
    parser.add_argument('--resolution', dest='resolution', type=float, default=DEFAULT_PARAMS['resolution'],
                        help='leiden/louvain resolution (higher = more clusters)')
    parser.add_argument('--gmm-k', dest='gmm_k', default=DEFAULT_PARAMS['gmm_k'],
                        help='gmm components, or "auto" to choose by BIC')
    parser.add_argument('--gmm-k-min', dest='gmm_k_min', type=int, default=DEFAULT_PARAMS['gmm_k_min'],
                        help='smallest k tried by BIC')
    parser.add_argument('--gmm-k-max', dest='gmm_k_max', type=int, default=DEFAULT_PARAMS['gmm_k_max'],
                        help='largest k tried by BIC')


def get_params(args_dict: dict) -> dict:
    """
    Embedding/clustering parameters from the parsed args
    """
    params = {key: args_dict[key] for key in DEFAULT_PARAMS}
    if params['gmm_k'] != 'auto':
        params['gmm_k'] = int(params['gmm_k'])

    return params


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'clusters cells with hdbscan, graph communities and gmm on prepared features'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-df',
                        dest='input_df',
                        required=True,
                        help='path to prepared_features.pickle (output of prepare_features)')
    parser.add_argument('-f', '--features',
                        dest='features',
                        required=False,
                        default=None,
                        help='csv with a "feature" column (default: selected_features.csv next to the input)')
    parser.add_argument('-m', '--methods',
                        dest='methods',
                        nargs='+',
                        default=list(METHODS),
                        choices=METHODS,
                        help='methods to run')
    parser.add_argument('-l', '--label-column',
                        dest='label_column',
                        default='label',
                        help='label column used only to describe clusters, if present')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain cluster labels, metrics and plots')
    add_params_args(parser)
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    run_clustering(df_path=args_dict['input_df'],
                   features_path=args_dict['features'],
                   methods=args_dict['methods'],
                   params=get_params(args_dict),
                   label_column=args_dict['label_column'],
                   output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
