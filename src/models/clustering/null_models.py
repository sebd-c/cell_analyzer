# This module asks: would the clustering method find these clusters even if there were
# no phenotypes? Every algorithm returns clusters, so the real data is compared with
# null datasets that keep some properties of the real one but have no groups:
#   - permuted: each feature shuffled independently (same marginal distributions,
#     no correlation between features, so no multi-feature phenotypes)
#   - gaussian: one multivariate normal blob with the real mean and covariance
#     (same correlations, but a single continuous population)
# The same pipeline (cluster_matrix of run_density_graph, same parameters) is run on
# the real data and on --n-null datasets of each kind, recording:
#   - n_clusters and noise fraction
#   - silhouette in the PCA space (noise excluded)
#   - stability: mean ARI between the full run and --n-subsample subsample runs
# Real clusters should be clearly more separated AND more stable than the null ones.
# The empirical p-value is the fraction of null datasets at least as good as the real data.
# If the gaussian null looks as good as the real data, the population is better described
# as a continuum (consider trajectories, e.g. PHATE / pseudotime) than as discrete types
# Outputs: null_runs.csv, null_summary.csv, null_comparison.png
##################################################################
# imports
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import silhouette_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.models.clustering.run_density_graph import METHODS
from src.models.clustering.run_density_graph import RANDOM_STATE
from src.models.clustering.run_density_graph import load_prepared
from src.models.clustering.run_density_graph import pca_embed
from src.models.clustering.run_density_graph import cluster_matrix
from src.models.clustering.run_density_graph import add_params_args
from src.models.clustering.run_density_graph import get_params

#################################################################
# globals
METRICS = ('n_clusters', 'noise_fraction', 'silhouette', 'stability_ari')


#################################################################
# null datasets
def make_null(matrix: np.ndarray,
              kind: str,
              rng: np.random.Generator
              ) -> np.ndarray:
    """
    Permuted (columns shuffled independently) or gaussian (same mean/covariance) null
    """
    if kind == 'permuted':
        return np.column_stack([rng.permutation(column) for column in matrix.T])

    return rng.multivariate_normal(matrix.mean(axis=0), np.cov(matrix, rowvar=False),
                                   size=matrix.shape[0], method='eigh')


#################################################################
# scoring
def score_dataset(matrix: np.ndarray,
                  method: str,
                  params: dict,
                  n_subsample: int,
                  subsample_fraction: float,
                  rng: np.random.Generator,
                  seed: int
                  ) -> dict:
    """
    Clusters a dataset and returns its number of clusters, noise fraction,
    silhouette (PCA space) and subsample stability
    """
    labels = cluster_matrix(matrix, method, params, seed)
    clustered = labels >= 0
    n_clusters = len(np.unique(labels[clustered]))
    silhouette = np.nan
    if 1 < n_clusters < clustered.sum():
        pca = pca_embed(matrix, params, seed)
        silhouette = silhouette_score(pca[clustered], labels[clustered])

    aris = []
    size = int(round(subsample_fraction * len(matrix)))
    for run in range(n_subsample):
        cells = np.sort(rng.choice(len(matrix), size, replace=False))
        aris.append(adjusted_rand_score(labels[cells], cluster_matrix(matrix[cells], method, params, seed + run + 1)))

    return {'n_clusters': n_clusters,
            'noise_fraction': 1 - clustered.mean(),
            'silhouette': silhouette,
            'stability_ari': float(np.mean(aris)) if aris else np.nan}


def plot_comparison(runs: pd.DataFrame,
                    output_path: str
                    ) -> None:
    """
    Distribution of each metric in the null datasets, real value as a vertical line
    """
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.5))
    real = runs[runs['dataset'] == 'real'].iloc[0]
    for ax, metric in zip(axes, METRICS):
        for kind, color in (('permuted', '#888888'), ('gaussian', '#185FA5')):
            values = runs.loc[runs['dataset'] == kind, metric].dropna()
            if len(values):
                ax.hist(values, bins=15, alpha=0.6, color=color, label=kind)
        if pd.notna(real[metric]):
            ax.axvline(real[metric], color='#E24B4A', linewidth=2, label='real')
        ax.set_title(metric)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# main pipeline
def run_null_models(df_path: str,
                    features_path: str | None,
                    method: str,
                    params: dict,
                    n_null: int,
                    n_subsample: int,
                    subsample_fraction: float,
                    output_folder: str
                    ) -> None:
    """
    Scores the real data and the null datasets, saving the comparison
    """
    makedirs(output_folder, exist_ok=True)
    df, features = load_prepared(df_path, features_path)
    matrix = df[features].to_numpy(dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)

    print(f'scoring real data ({len(matrix)} cells, {len(features)} features)...')
    rows = [{'dataset': 'real', 'run': 0,
             **score_dataset(matrix, method, params, n_subsample, subsample_fraction, rng, RANDOM_STATE)}]
    total = 2 * n_null
    for kind in ('permuted', 'gaussian'):
        for run in range(n_null):
            print_progress_message(base_string='scoring null dataset #INDEX# of #TOTAL#',
                                   index=len(rows), total=total)
            null = make_null(matrix, kind, rng)
            rows.append({'dataset': kind, 'run': run,
                         **score_dataset(null, method, params, n_subsample, subsample_fraction, rng,
                                         RANDOM_STATE + 100 * (run + 1))})

    runs = pd.DataFrame(rows)
    runs.to_csv(join(output_folder, 'null_runs.csv'), index=False)

    real = runs[runs['dataset'] == 'real'].iloc[0]
    summary_rows = []
    for kind in ('permuted', 'gaussian'):
        null_runs = runs[runs['dataset'] == kind]
        for metric in ('silhouette', 'stability_ari'):
            values = null_runs[metric].dropna()
            summary_rows.append({'null': kind, 'metric': metric, 'real': real[metric],
                                 'null_mean': values.mean() if len(values) else np.nan,
                                 'null_max': values.max() if len(values) else np.nan,
                                 # nulls with no clusters count as worse than real
                                 'p_value': (1 + (values >= real[metric]).sum()) / (1 + len(null_runs))
                                 if pd.notna(real[metric]) else np.nan})
        summary_rows.append({'null': kind, 'metric': 'n_clusters', 'real': real['n_clusters'],
                             'null_mean': null_runs['n_clusters'].mean(),
                             'null_max': null_runs['n_clusters'].max(), 'p_value': np.nan})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(join(output_folder, 'null_summary.csv'), index=False)
    plot_comparison(runs, join(output_folder, 'null_comparison.png'))

    print('\n' + summary.to_string(index=False, float_format='%.3f'))
    print('\nreal clusters are supported if silhouette AND stability are above the nulls (small p). '
          'if only the permuted null is beaten, the structure may be a correlated continuum, not types')
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'compares clustering of the real data with structureless null datasets'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-df',
                        dest='input_df',
                        required=True,
                        help='prepared_features.pickle (of prepare_features or embed_crops)')
    parser.add_argument('-f', '--features',
                        dest='features',
                        default=None,
                        help='csv with a "feature" column (default: selected_features.csv next to the input)')
    parser.add_argument('-m', '--method',
                        dest='method',
                        required=True,
                        choices=METHODS,
                        help='clustering method (same parameters as in run_density_graph)')
    parser.add_argument('--n-null', dest='n_null', type=int, default=20,
                        help='null datasets of each kind')
    parser.add_argument('--n-subsample', dest='n_subsample', type=int, default=5,
                        help='subsample runs per dataset for the stability score')
    parser.add_argument('--subsample-fraction', dest='subsample_fraction', type=float, default=0.8,
                        help='fraction of cells in each subsample run')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain the comparison')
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
    run_null_models(df_path=args_dict['input_df'],
                    features_path=args_dict['features'],
                    method=args_dict['method'],
                    params=get_params(args_dict),
                    n_null=args_dict['n_null'],
                    n_subsample=args_dict['n_subsample'],
                    subsample_fraction=args_dict['subsample_fraction'],
                    output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
