# This module makes the overview plots of ONE experiment from the contours_df of ONE
# compartment (generate_segmentation_df output; --compartment cyto or nuc):
#   1. the distribution plots of plot_cytnuc_features (count kde, density kde and violin
#      per feature, by group), for all doses together and for each dose (t50, t100...)
#   2. spearman correlation of the morphological features and clustered correlation of
#      all features, plus the 2d scatters of plot_cytnuc_features that need no nucleus
#   3. embeddings, for each feature set: PCA (scree, loadings, PC1xPC2 and PC2xPC3),
#      UMAP and t-SNE coloured by group, by dose, one panel per group, and by key features
#      (continuous colour). Feature sets:
#        - all: every feature kept by prepare_features
#        - no_<compartment>_intensity: without the intensity of the compartment's marker
#          (CFSE for cyto, which was used for sorting, so groups can't separate on the gate
#          itself; Hoechst for nuc, whose intensity mostly follows DNA content)
# Groups come from the image name (01_f+c+_t50.tif -> f+c+ -> 'Fully Senescent') with
# the names and colours of plot_cytnuc_features; dose is the last element (t50)
# Features for the embeddings are taken from prepare_features' output (log1p of skewed
# features, robust scaling by experiment), restricted to this experiment
# Outputs (in -o): all/, t50/, t100/... (kde, kde_density, violin, correlation, scatter)
# and embeddings/<feature set>/
##################################################################
# imports
import re
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from os.path import join
from argparse import ArgumentParser
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters.plot_cytnuc_features import MORPHO_FEATURES
from src.plotters.plot_cytnuc_features import add_group_column
from src.plotters.plot_cytnuc_features import get_group_order
from src.plotters.plot_cytnuc_features import get_group_palette
from src.plotters.plot_cytnuc_features import get_features
from src.plotters.plot_cytnuc_features import plot_distributions
from src.plotters.plot_cytnuc_features import plot_scatters
from src.plotters.plot_cytnuc_features import save_fig
try:
    from umap import UMAP
except ImportError:
    UMAP = None

#################################################################
# globals
GROUP_COLUMN = 'group'
RANDOM_STATE = 42
POSITION_COLUMNS = ('index', 'cx_coords', 'cy_coords')
SCATTER_FEATURE_PAIRS = [('area', 'eccentricity'),
                         ('area', 'ii'),
                         ('area', 'grayscale_median'),
                         ('area', 'red_median'),
                         ('grayscale_median', 'red_median')]
COMPARTMENT_NAMES = {'cyto': 'Cytoplasmic', 'nuc': 'Nuclear'}
INTENSITY_REGEX = r'^grayscale_(mean|median|max|min|sum|int_density)$'
COLOR_FEATURES = ['area', 'eccentricity', 'ii', 'grayscale_median', 'red_median', 'blue_median']
DOSE_MARKERS = ('o', '^', 's', 'D', 'v')


#################################################################
# data
def to_cytnuc_like(contours_df: pd.DataFrame,
                   compartment: str = 'cyto'
                   ) -> pd.DataFrame:
    """
    One compartment df with the column names plot_cytnuc_features expects
    (<compartment>_ prefix; cyto_image_name, which it reads the group from), plus group and dose
    """
    df = contours_df.add_prefix(f'{compartment}_')
    df['cyto_image_name'] = contours_df['image_name'].to_numpy()
    df = add_group_column(df, GROUP_COLUMN)
    df['dose'] = df['cyto_image_name'].str.extract(r'_(t\d+)')[0].fillna('no dose')

    return df


def get_embedding_sets(prepared: pd.DataFrame,
                       compartment: str = 'cyto'
                       ) -> dict:
    """
    {set name: feature columns} of the prepared df
    """
    numeric = [column for column in prepared.select_dtypes('number').columns
               if column not in POSITION_COLUMNS and prepared[column].isna().mean() <= 0.2
               and prepared[column].nunique() > 1]

    return {'all': numeric,
            f'no_{compartment}_intensity': [column for column in numeric if not re.search(INTENSITY_REGEX, column)]}


#################################################################
# correlation (one compartment)
def plot_cyto_correlations(df: pd.DataFrame,
                           features: list,
                           folder: str,
                           file_format: str,
                           min_abs_correlation: float = 0.8,
                           compartment: str = 'cyto'
                           ) -> None:
    """
    Morphological correlation matrix, clustered correlation of all features and
    the list of strongly correlated pairs (spearman)
    """
    morpho = [f'{compartment}_{feature}' for feature in MORPHO_FEATURES if f'{compartment}_{feature}' in features]
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(df[morpho].corr(method='spearman'), vmin=-1, vmax=1, cmap='vlag', annot=True, fmt='.2f',
                annot_kws={'size': 8}, square=True, ax=ax)
    ax.set_title('Morphological features correlation (Spearman)')
    save_fig(fig, folder, 'morpho_correlation', file_format)

    corr = df[features].corr(method='spearman')
    size = max(10, 0.12 * len(features))
    grid = sns.clustermap(corr.fillna(0), vmin=-1, vmax=1, cmap='vlag', figsize=(size, size),
                          xticklabels=True, yticklabels=True, dendrogram_ratio=0.08)
    grid.ax_heatmap.tick_params(labelsize=4)
    grid.figure.suptitle(f'{COMPARTMENT_NAMES[compartment]} features correlation (Spearman, clustered)', y=1.01)
    save_fig(grid.figure, folder, f'{compartment}_all_correlation_clustered', file_format)

    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().reset_index()
    pairs.columns = ['feature_1', 'feature_2', 'spearman_r']
    pairs = pairs[pairs['spearman_r'].abs() >= min_abs_correlation]
    pairs.reindex(pairs['spearman_r'].abs().sort_values(ascending=False).index).to_csv(
        join(folder, 'correlated_pairs.csv'), index=False)


def plot_feature_overview(df: pd.DataFrame,
                          output_folder: str,
                          file_format: str,
                          compartment: str = 'cyto'
                          ) -> None:
    """
    Distribution, correlation and scatter plots of plot_cytnuc_features for one subset
    """
    folders = {name: join(output_folder, name) for name in ('kde', 'kde_density', 'violin', 'correlation', 'scatter')}
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)
    features = get_features(df, f'{compartment}_')
    print(f'{len(df)} cells, {len(features)} features, groups: {get_group_order(df, GROUP_COLUMN)}')
    plot_distributions(cytnuc_df=df, features=features, group_column=GROUP_COLUMN, kde_folder=folders['kde'],
                       kde_density_folder=folders['kde_density'], violin_folder=folders['violin'],
                       file_format=file_format)
    plot_cyto_correlations(df, features, folders['correlation'], file_format, compartment=compartment)
    # one row per object already, so no de-duplication (third element False)
    pairs = [(f'{compartment}_{x}', f'{compartment}_{y}', False) for x, y in SCATTER_FEATURE_PAIRS
             if f'{compartment}_{x}' in df.columns and f'{compartment}_{y}' in df.columns]
    plot_scatters(cytnuc_df=df, group_column=GROUP_COLUMN, scatter_folder=folders['scatter'],
                  file_format=file_format, scatter_pairs=pairs)


#################################################################
# embeddings
def scatter_by_group(ax: plt.Axes,
                     coords: np.ndarray,
                     df: pd.DataFrame,
                     group_order: list,
                     palette: dict,
                     doses: list
                     ) -> None:
    """
    Cells coloured by group, marker by dose, with each group's median as a large marker
    """
    for group in group_order:
        for dose, marker in zip(doses, DOSE_MARKERS):
            mask = ((df[GROUP_COLUMN] == group) & (df['dose'] == dose)).to_numpy()
            if mask.any():
                ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.65, color=palette[group],
                           marker=marker, linewidths=0, label=f'{group} {dose}')
        mask = (df[GROUP_COLUMN] == group).to_numpy()
        if mask.any():
            center = np.median(coords[mask], axis=0)
            ax.scatter(*center, s=160, color=palette[group], edgecolor='black', linewidth=1.2, zorder=5)


def plot_embedding_panels(coords: np.ndarray,
                          df: pd.DataFrame,
                          raw: pd.DataFrame,
                          name: str,
                          axis_labels: tuple,
                          title: str,
                          folder: str,
                          file_format: str
                          ) -> None:
    """
    Saves, for one 2D embedding: by group (+dose markers), one panel per group,
    and coloured by key features
    """
    group_order = get_group_order(df, GROUP_COLUMN)
    palette = get_group_palette(group_order)
    doses = sorted(df['dose'].unique())

    fig, ax = plt.subplots(figsize=(7.5, 6))
    scatter_by_group(ax, coords, df, group_order, palette, doses)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(f'{title} (large dots = group medians)')
    ax.legend(fontsize=7, markerscale=1.5, loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
    save_fig(fig, folder, f'{name}_by_group', file_format)

    fig, axes = plt.subplots(1, len(group_order), figsize=(3.6 * len(group_order), 3.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, group in zip(axes[0], group_order):
        mask = (df[GROUP_COLUMN] == group).to_numpy()
        ax.scatter(coords[:, 0], coords[:, 1], s=3, color='#dddddd')
        if mask.sum() >= 10:
            sns.kdeplot(x=coords[mask, 0], y=coords[mask, 1], ax=ax, fill=True, color=palette[group],
                        alpha=0.35, levels=6, thresh=0.1, warn_singular=False)
        ax.scatter(coords[mask, 0], coords[mask, 1], s=5, color=palette[group])
        ax.set_title(f'{group} (n={mask.sum()})', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, y=1.02)
    save_fig(fig, folder, f'{name}_per_group', file_format)

    color_features = [feature for feature in COLOR_FEATURES if feature in raw.columns]
    if color_features:
        n_columns = 3
        n_rows = int(np.ceil(len(color_features) / n_columns))
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(4.2 * n_columns, 3.8 * n_rows), squeeze=False)
        for ax, feature in zip(axes.ravel(), color_features):
            values = raw[feature].to_numpy(dtype=float)
            low, high = np.nanpercentile(values, [2, 98])
            points = ax.scatter(coords[:, 0], coords[:, 1], s=5, c=np.clip(values, low, high), cmap='viridis')
            fig.colorbar(points, ax=ax, shrink=0.8)
            ax.set_title(feature, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.ravel()[len(color_features):]:
            ax.axis('off')
        fig.suptitle(f'{title}, coloured by feature (2-98% range)', y=1.01)
        save_fig(fig, folder, f'{name}_by_feature', file_format)


def plot_pca(matrix: np.ndarray,
             features: list,
             df: pd.DataFrame,
             raw: pd.DataFrame,
             folder: str,
             file_format: str
             ) -> None:
    """
    Scree, top loadings of PC1-PC3 and PC1xPC2 / PC2xPC3 scatters
    """
    pca = PCA(n_components=min(20, matrix.shape[1], matrix.shape[0] - 1), random_state=RANDOM_STATE)
    scores = pca.fit_transform(matrix)
    ratio = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, len(ratio) + 1), ratio, color='#185FA5')
    ax.plot(range(1, len(ratio) + 1), np.cumsum(ratio), color='#E24B4A', marker='o', markersize=3,
            label='cumulative')
    ax.set_xlabel('principal component')
    ax.set_ylabel('explained variance ratio')
    ax.legend()
    save_fig(fig, folder, 'pca_scree', file_format)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for component, ax in enumerate(axes):
        loadings = pd.Series(pca.components_[component], index=features)
        top = loadings.reindex(loadings.abs().sort_values(ascending=False).index[:12])[::-1]
        ax.barh(top.index, top.values, color=np.where(top.values > 0, '#E24B4A', '#185FA5'))
        ax.set_title(f'PC{component + 1} ({ratio[component]:.0%}) top loadings')
        ax.tick_params(axis='y', labelsize=7)
    fig.tight_layout()
    save_fig(fig, folder, 'pca_loadings', file_format)
    pd.DataFrame(pca.components_[:5].T, index=features,
                 columns=[f'PC{index + 1}' for index in range(min(5, len(ratio)))]).to_csv(
        join(folder, 'pca_loadings.csv'))

    for first, second in ((0, 1), (1, 2)):
        plot_embedding_panels(scores[:, [first, second]], df, raw, f'pca_{first + 1}_{second + 1}',
                              (f'PC{first + 1} ({ratio[first]:.0%})', f'PC{second + 1} ({ratio[second]:.0%})'),
                              f'PCA, PC{first + 1} x PC{second + 1}', folder, file_format)


def plot_embeddings(df: pd.DataFrame,
                    prepared: pd.DataFrame,
                    raw: pd.DataFrame,
                    output_folder: str,
                    file_format: str,
                    compartment: str = 'cyto'
                    ) -> None:
    """
    PCA, UMAP and t-SNE for each feature set
    """
    for set_name, features in get_embedding_sets(prepared, compartment).items():
        folder = join(output_folder, set_name)
        os.makedirs(folder, exist_ok=True)
        print(f'embeddings of {set_name} ({len(features)} features)...')
        matrix = prepared[features].to_numpy(dtype=float)
        matrix = np.where(np.isnan(matrix), np.nanmedian(matrix, axis=0), matrix)
        pd.Series(features, name='feature').to_csv(join(folder, 'features_used.csv'), index=False)
        plot_pca(matrix, features, df, raw, folder, file_format)

        reduced = PCA(n_components=min(30, matrix.shape[1]), random_state=RANDOM_STATE).fit_transform(matrix)
        if UMAP is not None:
            coords = UMAP(n_neighbors=min(30, len(matrix) - 1), min_dist=0.3,
                          random_state=RANDOM_STATE).fit_transform(reduced)
            plot_embedding_panels(coords, df, raw, 'umap', ('UMAP 1', 'UMAP 2'), 'UMAP', folder, file_format)
        coords = TSNE(perplexity=min(30, (len(matrix) - 1) / 3), init='pca',
                      random_state=RANDOM_STATE).fit_transform(reduced)
        plot_embedding_panels(coords, df, raw, 'tsne', ('t-SNE 1', 't-SNE 2'), 't-SNE', folder, file_format)


#################################################################
# main pipeline
def plot_experiment_overview(input_df_path: str,
                             prepared_path: str,
                             experiment: str,
                             output_folder: str,
                             file_format: str,
                             no_distributions: bool,
                             compartment: str = 'cyto'
                             ) -> None:
    """
    Feature overview plots (all doses and per dose) and embeddings of one experiment
    """
    contours_df = pd.read_pickle(input_df_path)
    df = to_cytnuc_like(contours_df, compartment)

    if not no_distributions:
        subsets = [('all', df)] + [(dose, part) for dose, part in df.groupby('dose')]
        for subset_name, subset in subsets:
            print(f'\n#### feature plots: {subset_name}')
            plot_feature_overview(subset.reset_index(drop=True), join(output_folder, subset_name), file_format,
                                  compartment)

    prepared = pd.read_pickle(prepared_path)
    prepared = prepared[prepared['experiment'] == experiment].reset_index(drop=True)
    if prepared.empty:
        raise ValueError(f'experiment {experiment} not found in {prepared_path} '
                         f'(found: {sorted(pd.read_pickle(prepared_path)["experiment"].unique())})')
    keys = list(zip(contours_df['image_name'], contours_df['index'].astype(int)))
    order = pd.Series(range(len(contours_df)), index=pd.MultiIndex.from_tuples(keys))
    rows = order.loc[list(zip(prepared['image_name'], prepared['index'].astype(int)))].to_numpy()
    plot_embeddings(df.iloc[rows].reset_index(drop=True),
                    prepared.drop(columns=['experiment', 'image_name', 'cell_id'], errors='ignore'),
                    contours_df.iloc[rows].reset_index(drop=True),
                    join(output_folder, 'embeddings'), file_format, compartment)

    print(f'output saved to {output_folder}')
    print('plotting complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'feature plots and PCA/UMAP/t-SNE of one experiment (one compartment)'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-dataframe', dest='input_dataframe', required=True,
                        help='contours_df.pickle of the experiment (generate_segmentation_df output)')
    parser.add_argument('-p', '--prepared-df', dest='prepared_df', required=True,
                        help='prepared_features.pickle of prepare_features (has an experiment column)')
    parser.add_argument('-n', '--experiment-name', dest='experiment_name', required=True,
                        help='name of the experiment in the prepared df (e.g. day-2)')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain the plots')
    parser.add_argument('-f', '--file-format', dest='file_format', default='png',
                        help='plots file format (png, svg, pdf)')
    parser.add_argument('--no-distributions', dest='no_distributions', action='store_true',
                        help='only the embeddings (skips the per feature plots)')
    parser.add_argument('-c', '--compartment', dest='compartment', default='cyto', choices=['cyto', 'nuc'],
                        help='compartment of the contours_df (prefix of the feature names in the plots)')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    plot_experiment_overview(input_df_path=args_dict['input_dataframe'],
                             prepared_path=args_dict['prepared_df'],
                             experiment=args_dict['experiment_name'],
                             output_folder=args_dict['output_folder'],
                             file_format=args_dict['file_format'],
                             no_distributions=args_dict['no_distributions'],
                             compartment=args_dict['compartment'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
