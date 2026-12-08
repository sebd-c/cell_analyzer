# This module tests whether clusters found by run_density_graph are reproducible,
# re-running the exact same pipeline (embedding + clustering) under perturbations:
#   - subsample: random --subsample-fraction of the cells (bootstrap without replacement)
#   - seed: same cells, other random seeds (umap / gmm / louvain initializations)
#   - features: random --feature-fraction of the features
#   - experiment: each experiment clustered on its own (do the same groups appear
#     in every experiment, or does a cluster exist only because of one of them?)
# For each perturbed run, compared with the reference run on the shared cells:
#   - ARI (adjusted rand index): global agreement of the two partitions
#   - per reference cluster, the best jaccard with any perturbed cluster (as in
#     Hennig's clusterboot): mean jaccard > 0.75 = stable, 0.5-0.75 = pattern but
#     unsure membership, < 0.5 = the cluster dissolves under perturbation
# Subsample runs also fill a consensus (co-clustering) matrix: fraction of runs
# in which two cells, both sampled, landed in the same cluster
# HDBSCAN noise (-1) is treated as one more group for the ARI and has no jaccard
# Outputs: reference_labels.csv, runs.csv (ARI per run), stability_summary.csv,
# cluster_jaccard.csv, cluster_jaccard.png and consensus_matrix.png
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
from sklearn.metrics import adjusted_rand_score
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.models.clustering.run_density_graph import METHODS
from src.models.clustering.run_density_graph import RANDOM_STATE
from src.models.clustering.run_density_graph import load_prepared
from src.models.clustering.run_density_graph import cluster_matrix
from src.models.clustering.run_density_graph import add_params_args
from src.models.clustering.run_density_graph import get_params

#################################################################
# globals
# cells used in the consensus matrix plot (it is n x n)
MAX_CONSENSUS_CELLS = 2000


#################################################################
# comparison helpers
def best_jaccards(reference: np.ndarray,
                  perturbed: np.ndarray
                  ) -> dict:
    """
    For each reference cluster (noise excluded), the highest jaccard index
    with any perturbed cluster (noise excluded), on the same cells
    """
    result = {}
    perturbed_sets = {label: set(np.flatnonzero(perturbed == label))
                      for label in np.unique(perturbed) if label >= 0}
    for label in np.unique(reference):
        if label < 0:
            continue
        reference_set = set(np.flatnonzero(reference == label))
        result[label] = max((len(reference_set & other) / len(reference_set | other)
                             for other in perturbed_sets.values()), default=0.0)

    return result


def compare(reference: np.ndarray,
            perturbed: np.ndarray,
            perturbation: str,
            run: int
            ) -> tuple:
    """
    ARI row and jaccard rows of one perturbed run against the reference
    """
    ari_row = {'perturbation': perturbation, 'run': run,
               'n_cells': len(reference),
               'n_clusters': len(np.unique(perturbed[perturbed >= 0])),
               'ari': adjusted_rand_score(reference, perturbed)}
    jaccard_rows = [{'perturbation': perturbation, 'run': run, 'cluster': label, 'jaccard': value}
                    for label, value in best_jaccards(reference, perturbed).items()]

    return ari_row, jaccard_rows


#################################################################
# plots
def plot_jaccard(jaccard_df: pd.DataFrame,
                 output_path: str
                 ) -> None:
    """
    Boxplot of best jaccard per reference cluster and perturbation
    """
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * jaccard_df['cluster'].nunique() + 3), 5))
    sns.boxplot(data=jaccard_df, x='cluster', y='jaccard', hue='perturbation', ax=ax, fliersize=2)
    ax.axhline(0.75, color='#0F6E56', linestyle='--', linewidth=1)
    ax.axhline(0.5, color='#E24B4A', linestyle='--', linewidth=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('reference cluster')
    ax.set_ylabel('best jaccard with a perturbed cluster')
    ax.set_title('cluster stability (> 0.75 stable, < 0.5 dissolved)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_consensus(together: np.ndarray,
                   sampled: np.ndarray,
                   reference: np.ndarray,
                   output_path: str
                   ) -> None:
    """
    Consensus matrix (fraction of co-clustering when co-sampled), cells sorted by reference cluster
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        consensus = np.where(sampled > 0, together / sampled, np.nan)
    order = np.argsort(reference, kind='stable')
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(consensus[np.ix_(order, order)], cmap='magma', vmin=0, vmax=1, interpolation='nearest')
    boundaries = np.flatnonzero(np.diff(reference[order])) + 0.5
    for boundary in boundaries:
        ax.axhline(boundary, color='cyan', linewidth=0.5)
        ax.axvline(boundary, color='cyan', linewidth=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('consensus matrix (sorted by reference cluster)')
    fig.colorbar(image, ax=ax, label='fraction co-clustered')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# main pipeline
def run_stability(df_path: str,
                  features_path: str | None,
                  method: str,
                  params: dict,
                  n_subsample: int,
                  subsample_fraction: float,
                  n_seed: int,
                  n_features: int,
                  feature_fraction: float,
                  per_experiment: bool,
                  output_folder: str
                  ) -> None:
    """
    Runs the reference clustering and all perturbations, saving the reports
    """
    makedirs(output_folder, exist_ok=True)
    df, features = load_prepared(df_path, features_path)
    matrix = df[features].to_numpy(dtype=float)
    n_cells = len(df)
    rng = np.random.default_rng(RANDOM_STATE)

    # reference run, with gmm k fixed to the one chosen, so perturbations test the partition
    print(f'reference {method} run on {n_cells} cells, {len(features)} features...')
    reference = cluster_matrix(matrix, method, params, RANDOM_STATE)
    if method == 'gmm':
        params = {**params, 'gmm_k': len(np.unique(reference))}
    print(f'reference: {len(np.unique(reference[reference >= 0]))} clusters, '
          f'{(reference < 0).mean():.1%} noise')
    reference_df = df[['cell_id', 'experiment', 'image_name']].copy()
    reference_df[f'{method}_cluster'] = reference
    reference_df.to_csv(join(output_folder, 'reference_labels.csv'), index=False)

    # consensus accumulators on a fixed subset of cells
    consensus_cells = np.sort(rng.choice(n_cells, min(n_cells, MAX_CONSENSUS_CELLS), replace=False))
    position = np.full(n_cells, -1)
    position[consensus_cells] = np.arange(len(consensus_cells))
    together = np.zeros((len(consensus_cells), len(consensus_cells)))
    sampled = np.zeros_like(together)

    ari_rows, jaccard_rows = [], []
    subsample_size = int(round(subsample_fraction * n_cells))

    # subsample
    for run in range(n_subsample):
        print_progress_message(base_string='subsample run #INDEX# of #TOTAL#', index=run + 1, total=n_subsample)
        cells = np.sort(rng.choice(n_cells, subsample_size, replace=False))
        labels = cluster_matrix(matrix[cells], method, params, RANDOM_STATE + run + 1)
        ari_row, rows = compare(reference[cells], labels, 'subsample', run)
        ari_rows.append(ari_row)
        jaccard_rows += rows

        in_consensus = position[cells] >= 0
        indexes = position[cells][in_consensus]
        run_labels = labels[in_consensus]
        sampled[np.ix_(indexes, indexes)] += 1
        same = (run_labels[:, None] == run_labels[None, :]) & (run_labels[:, None] >= 0)
        together[np.ix_(indexes, indexes)] += same

    # seed
    for run in range(n_seed):
        print_progress_message(base_string='seed run #INDEX# of #TOTAL#', index=run + 1, total=n_seed)
        labels = cluster_matrix(matrix, method, params, RANDOM_STATE + 1000 + run)
        ari_row, rows = compare(reference, labels, 'seed', run)
        ari_rows.append(ari_row)
        jaccard_rows += rows

    # feature subsets
    n_kept = max(2, int(round(feature_fraction * len(features))))
    for run in range(n_features):
        print_progress_message(base_string='feature subset run #INDEX# of #TOTAL#', index=run + 1, total=n_features)
        columns = rng.choice(len(features), n_kept, replace=False)
        labels = cluster_matrix(matrix[:, columns], method, params, RANDOM_STATE)
        ari_row, rows = compare(reference, labels, 'features', run)
        ari_rows.append(ari_row)
        jaccard_rows += rows

    # per experiment
    if per_experiment and df['experiment'].nunique() > 1:
        for run, experiment in enumerate(df['experiment'].unique()):
            cells = np.flatnonzero((df['experiment'] == experiment).to_numpy())
            if len(cells) < 3 * params['min_cluster_size']:
                print(f'\n{experiment}: too few cells ({len(cells)}), skipped')
                continue
            labels = cluster_matrix(matrix[cells], method, params, RANDOM_STATE)
            ari_row, rows = compare(reference[cells], labels, 'experiment', run)
            ari_row['experiment'] = experiment
            for row in rows:
                row['experiment'] = experiment
            ari_rows.append(ari_row)
            jaccard_rows += rows

    # reports
    runs_df = pd.DataFrame(ari_rows)
    jaccard_df = pd.DataFrame(jaccard_rows)
    runs_df.to_csv(join(output_folder, 'runs.csv'), index=False)

    summary = runs_df.groupby('perturbation', sort=False)['ari'].agg(['count', 'mean', 'std', 'min']).reset_index()
    summary.to_csv(join(output_folder, 'stability_summary.csv'), index=False)

    if jaccard_df.empty:
        print('\nreference has no clusters (all noise), no jaccard computed')
    else:
        cluster_summary = jaccard_df.pivot_table(index='cluster', columns='perturbation',
                                                 values='jaccard', aggfunc='mean')
        sizes = pd.Series(reference[reference >= 0]).value_counts().rename('n_cells')
        cluster_summary = cluster_summary.join(sizes)
        cluster_summary['overall_mean'] = jaccard_df.groupby('cluster')['jaccard'].mean()
        cluster_summary['verdict'] = pd.cut(cluster_summary['overall_mean'], [-0.01, 0.5, 0.75, 1.01],
                                            labels=['dissolved', 'unsure', 'stable'])
        cluster_summary.to_csv(join(output_folder, 'cluster_jaccard.csv'))
        plot_jaccard(jaccard_df, join(output_folder, 'cluster_jaccard.png'))
        print('\nper cluster mean jaccard:')
        print(cluster_summary.to_string(float_format='%.2f'))

    if n_subsample:
        plot_consensus(together, sampled, reference[consensus_cells], join(output_folder, 'consensus_matrix.png'))

    print('\nARI per perturbation:')
    print(summary.to_string(index=False, float_format='%.3f'))
    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'tests cluster stability under subsampling, seeds, feature subsets and per experiment'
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
    parser.add_argument('-m', '--method',
                        dest='method',
                        required=True,
                        choices=METHODS,
                        help='clustering method to test (same parameters as in run_density_graph)')
    parser.add_argument('--n-subsample', dest='n_subsample', type=int, default=50,
                        help='number of subsample runs')
    parser.add_argument('--subsample-fraction', dest='subsample_fraction', type=float, default=0.8,
                        help='fraction of cells in each subsample run')
    parser.add_argument('--n-seed', dest='n_seed', type=int, default=20,
                        help='number of seed runs')
    parser.add_argument('--n-features', dest='n_features', type=int, default=20,
                        help='number of feature subset runs')
    parser.add_argument('--feature-fraction', dest='feature_fraction', type=float, default=0.8,
                        help='fraction of features in each feature subset run')
    parser.add_argument('--no-per-experiment', dest='no_per_experiment', action='store_true',
                        help='skips clustering each experiment on its own')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain the stability reports')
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
    run_stability(df_path=args_dict['input_df'],
                  features_path=args_dict['features'],
                  method=args_dict['method'],
                  params=get_params(args_dict),
                  n_subsample=args_dict['n_subsample'],
                  subsample_fraction=args_dict['subsample_fraction'],
                  n_seed=args_dict['n_seed'],
                  n_features=args_dict['n_features'],
                  feature_fraction=args_dict['feature_fraction'],
                  per_experiment=not args_dict['no_per_experiment'],
                  output_folder=args_dict['output_folder'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
