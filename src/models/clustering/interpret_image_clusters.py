# This module interprets clusters through the cell images, answering three questions:
# what do the cells of a cluster look like, can a human see the difference without
# knowing the clusters, and what does the network look at / know.
# Works for image clusters (embed_crops) and for handcrafted feature clusters, as long
# as the cells have crops (make_cell_crops) and the cluster csv has cell_id.
# Tasks (all by default except score):
#   - montage: per cluster, the prototypes (closest to the cluster center in --space),
#     random members and borderline cells (smallest margin to another cluster), plus
#     an overview with the prototypes of every cluster. Random and borderline rows
#     matter: prototypes alone always look convincing
#   - blind: odd-one-out triplets (two cells of one cluster, one of another, shuffled)
#     for a rater who doesn't know the clusters; answer_sheet.csv to fill (1, 2 or 3,
#     and optionally what differed), key.csv kept hidden. Chance is 1/3
#   - score: scores filled answer sheets against the key (binomial test vs 1/3,
#     accuracy per pair of clusters, agreement between raters)
#   - mapping (needs --raw-features and embeddings): cross validated R2 (folds by image)
#     of each handcrafted feature predicted from the embedding (what the network knows
#     in human terms), share of each top embedding PC explained by the handcrafted
#     features (what it knows beyond them), and per cluster how well handcrafted
#     features predict it (low = beyond handcrafted features, or an artifact)
#   - occlusion (needs embeddings and the model): for prototypes of each cluster, the
#     drop of the cluster margin (cosine similarity to its own center minus to the
#     closest other center) when each region of the crop is blanked: heatmaps of the
#     parts of the cell that make it belong to its cluster
##################################################################
# imports
import json
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from os.path import exists
from os.path import basename
from argparse import ArgumentParser
from scipy.stats import binomtest
from scipy.stats import norm
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import cross_val_predict
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters

#################################################################
# globals
TILE_SIZE = 128
N_TILES = 8
RANDOM_STATE = 42
TASKS = ('montage', 'blind', 'mapping', 'occlusion')
HOLDOUT_PREFIXES = ('red_', 'green_', 'blue_')


#################################################################
# loading
def load_clusters(clusters_path: str,
                  cluster_column: str,
                  crop_folders: list
                  ) -> pd.DataFrame:
    """
    Cluster labels joined with the crops manifests by cell_id (noise cells dropped)
    """
    clusters = pd.read_csv(clusters_path)[['cell_id', cluster_column]]
    manifests = []
    for folder in crop_folders:
        manifest = pd.read_csv(join(folder, 'crops_manifest.csv'))
        manifest['crop_folder'] = folder
        manifests.append(manifest)
    df = pd.concat(manifests, ignore_index=True).merge(clusters, on='cell_id', how='inner')
    df = df[df[cluster_column] >= 0].reset_index(drop=True)
    df[cluster_column] = df[cluster_column].astype(int)
    print(f'{len(df)} cells with crops, {df[cluster_column].nunique()} clusters (noise excluded)')

    return df


def load_space(df: pd.DataFrame,
               space_path: str | None
               ) -> np.ndarray | None:
    """
    Matrix of the space where the clusters were found (prepared_features.pickle + its
    selected_features.csv), aligned with df rows
    """
    if not space_path:
        return None
    space = pd.read_pickle(space_path)
    features = pd.read_csv(join(space_path.rsplit('/', 1)[0], 'selected_features.csv'))['feature'].tolist()
    space = space.set_index('cell_id').loc[df['cell_id'], features]

    return space.to_numpy(dtype=float)


#################################################################
# display helpers
def read_display_crop(row: pd.Series,
                      channel: str,
                      cyto_scale: float
                      ) -> np.ndarray:
    """
    Crop as uint8 rgb for display; cyto stretched with one global scale for every cell
    """
    if channel == 'cyto':
        image = cv.imread(join(row['crop_folder'], 'cyto', row['crop_name']), -1).astype(float)
        image = np.clip(image / cyto_scale * 255, 0, 255).astype(np.uint8)
        return cv.cvtColor(image, cv.COLOR_GRAY2RGB)

    return cv.cvtColor(cv.imread(join(row['crop_folder'], 'bf', row['crop_name']), -1), cv.COLOR_BGR2RGB)


def make_tile(row: pd.Series,
              display: str,
              cyto_scale: float
              ) -> np.ndarray:
    """
    Tile of a cell: cyto, bf or both stacked vertically
    """
    channels = ['cyto', 'bf'] if display == 'both' else [display]
    tiles = [cv.resize(read_display_crop(row, channel, cyto_scale), (TILE_SIZE, TILE_SIZE),
                       interpolation=cv.INTER_AREA) for channel in channels]

    return np.vstack(tiles)


def get_cyto_scale(df: pd.DataFrame) -> float:
    """
    99.5th percentile of in-mask cyto pixels over a sample of crops, for display
    """
    rng = np.random.default_rng(RANDOM_STATE)
    values = []
    for row_index in rng.choice(len(df), min(200, len(df)), replace=False):
        row = df.iloc[row_index]
        image = cv.imread(join(row['crop_folder'], 'cyto', row['crop_name']), -1)
        mask = cv.imread(join(row['crop_folder'], 'mask', row['crop_name']), 0) > 0
        values.append(image[mask].ravel())

    return float(np.percentile(np.concatenate(values), 99.5)) or 255.0


#################################################################
# montage
def get_centers_and_margins(space: np.ndarray,
                            labels: np.ndarray
                            ) -> tuple:
    """
    Cluster centers, distance of each cell to its own center and margin
    (distance to the closest other center minus distance to its own)
    """
    clusters = np.unique(labels)
    centers = np.stack([space[labels == cluster].mean(0) for cluster in clusters])
    distances = np.linalg.norm(space[:, None] - centers[None], axis=2)
    own = distances[np.arange(len(labels)), np.searchsorted(clusters, labels)]
    others = np.where(clusters[None] == labels[:, None], np.inf, distances).min(1)

    return clusters, centers, own, others - own


def run_montage(df: pd.DataFrame,
                cluster_column: str,
                space: np.ndarray | None,
                display: str,
                output_folder: str
                ) -> None:
    """
    Per cluster montage (prototypes / random / borderline) and an overview of prototypes
    """
    folder = join(output_folder, 'montages')
    makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    cyto_scale = get_cyto_scale(df)
    labels = df[cluster_column].to_numpy()
    if space is not None:
        _, _, own, margin = get_centers_and_margins(space, labels)
    else:
        own, margin = rng.random(len(df)), rng.random(len(df))

    overview_rows = []
    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)
        n = min(N_TILES, len(members))
        selections = {'prototypes': members[np.argsort(own[members])[:n]],
                      'random': rng.choice(members, n, replace=False),
                      'borderline': members[np.argsort(margin[members])[:n]]}
        rows = []
        for name, chosen in selections.items():
            tiles = [make_tile(df.iloc[index], display, cyto_scale) for index in chosen]
            tiles += [np.zeros_like(tiles[0])] * (N_TILES - len(tiles))
            rows.append(np.hstack(tiles))
        overview_rows.append(rows[0])

        fig, axes = plt.subplots(3, 1, figsize=(N_TILES * 1.3, 3 * 1.3 * (2 if display == 'both' else 1) + 1))
        for ax, (name, row_image) in zip(axes, zip(selections, rows)):
            ax.imshow(row_image)
            ax.set_ylabel(name, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f'cluster {cluster} ({len(members)} cells)' +
                     ('' if space is not None else ' - no space given: prototypes/borderline are random'))
        fig.tight_layout()
        fig.savefig(join(folder, f'cluster_{cluster}.png'), dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(N_TILES * 1.3, len(overview_rows) * 1.3 * (2 if display == 'both' else 1) + 1))
    ax.imshow(np.vstack(overview_rows))
    tile_height = overview_rows[0].shape[0]
    ax.set_yticks([tile_height * (index + 0.5) for index in range(len(overview_rows))])
    ax.set_yticklabels([f'cluster {cluster}' for cluster in np.unique(labels)])
    ax.set_xticks([])
    ax.set_title('prototypes of each cluster')
    fig.tight_layout()
    fig.savefig(join(folder, 'overview.png'), dpi=150)
    plt.close(fig)
    print(f'montages saved to {folder}')


#################################################################
# blind odd-one-out
def run_blind(df: pd.DataFrame,
              cluster_column: str,
              display: str,
              n_triplets: int,
              output_folder: str
              ) -> None:
    """
    Exports odd-one-out triplets, the answer sheet and the hidden key
    """
    folder = join(output_folder, 'blind', 'triplets')
    makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    cyto_scale = get_cyto_scale(df)
    labels = df[cluster_column].to_numpy()
    members = {cluster: np.flatnonzero(labels == cluster) for cluster in np.unique(labels)}
    pair_clusters = [cluster for cluster, indexes in members.items() if len(indexes) >= 2]
    if len(members) < 2 or not pair_clusters:
        print('blind test needs at least 2 clusters, skipped')
        return

    key_rows = []
    for triplet_id in range(1, n_triplets + 1):
        print_progress_message(base_string='exporting triplet #INDEX# of #TOTAL#', index=triplet_id,
                               total=n_triplets)
        cluster_a = rng.choice(pair_clusters)
        cluster_b = rng.choice([cluster for cluster in members if cluster != cluster_a])
        same = rng.choice(members[cluster_a], 2, replace=False)
        odd = rng.choice(members[cluster_b])
        order = rng.permutation(3)
        cells = np.array([same[0], same[1], odd])[order]
        odd_position = int(np.flatnonzero(order == 2)[0]) + 1

        tiles = [make_tile(df.iloc[index], display, cyto_scale) for index in cells]
        separator = np.full((tiles[0].shape[0], 8, 3), 255, dtype=np.uint8)
        image = np.hstack([tiles[0], separator, tiles[1], separator, tiles[2]])
        image = cv.copyMakeBorder(image, 22, 0, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        for position in range(3):
            cv.putText(image, str(position + 1), (position * (TILE_SIZE + 8) + TILE_SIZE // 2 - 6, 17),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv.imwrite(join(folder, f'triplet_{triplet_id:04d}.png'), cv.cvtColor(image, cv.COLOR_RGB2BGR))
        key_rows.append({'triplet_id': triplet_id, 'odd_position': odd_position,
                         'cluster_same': int(cluster_a), 'cluster_odd': int(cluster_b),
                         'cells': ';'.join(df['cell_id'].iloc[cells])})

    pd.DataFrame(key_rows).to_csv(join(output_folder, 'blind', 'key.csv'), index=False)
    pd.DataFrame({'triplet_id': [row['triplet_id'] for row in key_rows],
                  'question': 'which cell (1, 2 or 3) is the odd one out?',
                  'answer': '',
                  'what_differs': ''}).to_csv(join(output_folder, 'blind', 'answer_sheet.csv'), index=False)
    print(f'\n{n_triplets} triplets exported: give only blind/triplets and blind/answer_sheet.csv to the rater')


def score_blind(key_path: str,
                answers_paths: list,
                output_folder: str
                ) -> None:
    """
    Accuracy vs chance (1/3) per rater, per pair of clusters and agreement between raters
    """
    makedirs(output_folder, exist_ok=True)
    key = pd.read_csv(key_path)
    answers = []
    for path in answers_paths:
        sheet = pd.read_csv(path, dtype={'answer': str})
        sheet['answer'] = pd.to_numeric(sheet['answer'].str.strip(), errors='coerce')
        sheet = sheet[sheet['answer'].isin([1, 2, 3])]
        sheet['rater'] = basename(path)
        answers.append(sheet[['triplet_id', 'rater', 'answer']])
    merged = pd.concat(answers).merge(key, on='triplet_id')
    merged['correct'] = merged['answer'] == merged['odd_position']

    rows = []
    for rater, rater_df in list(merged.groupby('rater')) + [('pooled', merged)]:
        hits, n = int(rater_df['correct'].sum()), len(rater_df)
        rows.append({'rater': rater, 'pair': 'all', 'n': n, 'accuracy': hits / n,
                     'p_value': binomtest(hits, n, 1 / 3, alternative='greater').pvalue})
    merged['pair'] = merged[['cluster_same', 'cluster_odd']].min(1).astype(str) + '-' + \
        merged[['cluster_same', 'cluster_odd']].max(1).astype(str)
    for pair, pair_df in merged.groupby('pair'):
        hits, n = int(pair_df['correct'].sum()), len(pair_df)
        rows.append({'rater': 'pooled', 'pair': pair, 'n': n, 'accuracy': hits / n,
                     'p_value': binomtest(hits, n, 1 / 3, alternative='greater').pvalue})
    scores = pd.DataFrame(rows)
    scores.to_csv(join(output_folder, 'blind_scores.csv'), index=False)

    if merged['rater'].nunique() > 1:
        wide = merged.pivot(index='triplet_id', columns='rater', values='answer').dropna()
        raters = list(wide.columns)
        agreement = pd.DataFrame([{'rater_a': a, 'rater_b': b, 'n': len(wide),
                                   'same_answer': (wide[a] == wide[b]).mean()}
                                  for i, a in enumerate(raters) for b in raters[i + 1:]])
        agreement.to_csv(join(output_folder, 'inter_rater_agreement.csv'), index=False)
        print(agreement.to_string(index=False, float_format='%.3f'))

    print(scores.to_string(index=False, float_format='%.3f'))
    print('\naccuracy well above 1/3: the clusters differ in a way humans can see. '
          'Pairs near 1/3: those clusters are not visually distinct (merge them, or the '
          'difference is subvisual - check it is not an artifact)')


#################################################################
# mapping embedding <-> handcrafted
def rank_gauss(values: np.ndarray) -> np.ndarray:
    """
    Rank based normal scores (NaN -> 0)
    """
    result = np.zeros(len(values))
    valid = ~np.isnan(values)
    result[valid] = norm.ppf((rankdata(values[valid]) - 0.5) / valid.sum())

    return result


def cv_r2(features: np.ndarray,
          target: np.ndarray,
          groups: np.ndarray
          ) -> float:
    """
    Cross validated R2 (ridge, folds by image)
    """
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    folds = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    predicted = cross_val_predict(model, features, target, groups=groups, cv=folds)

    return 1 - ((target - predicted) ** 2).sum() / ((target - target.mean()) ** 2).sum()


def run_mapping(df: pd.DataFrame,
                cluster_column: str,
                embedding: np.ndarray,
                raw_path: str,
                include_bf: bool,
                output_folder: str
                ) -> None:
    """
    Handcrafted features from the embedding, embedding PCs from handcrafted features,
    clusters from handcrafted features
    """
    folder = join(output_folder, 'mapping')
    makedirs(folder, exist_ok=True)
    raw = pd.read_pickle(raw_path).set_index('cell_id')
    available = df['cell_id'].isin(raw.index).to_numpy()
    df, embedding = df[available].reset_index(drop=True), embedding[available]
    raw = raw.loc[df['cell_id']]
    columns = [column for column in raw.columns
               if pd.api.types.is_numeric_dtype(raw[column])
               and column not in ('cx_coords', 'cy_coords')
               and (include_bf or not column.startswith(HOLDOUT_PREFIXES))
               and raw[column].notna().mean() > 0.8 and raw[column].nunique() > 1]
    handcrafted = np.column_stack([rank_gauss(raw[column].to_numpy(dtype=float)) for column in columns])
    groups = (df['experiment'] + '|' + df['image_name']).to_numpy()
    print(f'mapping on {len(df)} cells, {len(columns)} handcrafted features')

    # 1. what the network knows, in human terms
    rows = []
    for index, column in enumerate(columns):
        print_progress_message(base_string='predicting handcrafted feature #INDEX# of #TOTAL#',
                               index=index + 1, total=len(columns))
        rows.append({'feature': column, 'r2_from_embedding': cv_r2(embedding, handcrafted[:, index], groups)})
    known = pd.DataFrame(rows).sort_values('r2_from_embedding', ascending=False)
    known.to_csv(join(folder, 'handcrafted_from_embedding.csv'), index=False)

    # 2. what it knows beyond them
    n_pcs = min(10, embedding.shape[1])
    pcs = PCA(n_components=n_pcs, random_state=RANDOM_STATE).fit(embedding)
    scores = pcs.transform(embedding)
    beyond = pd.DataFrame([{'pc': index + 1,
                            'explained_variance': pcs.explained_variance_ratio_[index],
                            'r2_from_handcrafted': cv_r2(handcrafted, scores[:, index], groups)}
                           for index in range(n_pcs)])
    beyond['unexplained_share'] = beyond['explained_variance'] * (1 - beyond['r2_from_handcrafted'].clip(0, 1))
    beyond.to_csv(join(folder, 'embedding_pcs_from_handcrafted.csv'), index=False)

    # 3. clusters from handcrafted features
    labels = df[cluster_column].to_numpy()
    forest = RandomForestClassifier(n_estimators=300, class_weight='balanced', min_samples_leaf=3,
                                    random_state=RANDOM_STATE, n_jobs=-1)
    folds = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    predicted = cross_val_predict(forest, handcrafted, labels, groups=groups, cv=folds)
    cluster_rows = [{'cluster': cluster, 'n_cells': int((labels == cluster).sum()),
                     'recall_from_handcrafted': float((predicted[labels == cluster] == cluster).mean())}
                    for cluster in np.unique(labels)]
    cluster_rows.append({'cluster': 'all', 'n_cells': len(labels),
                         'recall_from_handcrafted': balanced_accuracy_score(labels, predicted)})
    by_cluster = pd.DataFrame(cluster_rows)
    by_cluster.to_csv(join(folder, 'clusters_from_handcrafted.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, 0.22 * min(len(known), 40) + 1)))
    shown = pd.concat([known.head(20), known.tail(20)]).drop_duplicates()
    axes[0].barh(shown['feature'], shown['r2_from_embedding'], color='#185FA5')
    axes[0].invert_yaxis()
    axes[0].tick_params(axis='y', labelsize=6)
    axes[0].set_xlabel('cv R2 from embedding')
    axes[0].set_title('handcrafted features the network encodes (top/bottom 20)')
    axes[1].bar(beyond['pc'], beyond['explained_variance'], color='#cccccc', label='PC variance')
    axes[1].bar(beyond['pc'], beyond['unexplained_share'], color='#E24B4A', label='not explained by handcrafted')
    axes[1].set_xlabel('embedding PC')
    axes[1].set_title('embedding variance beyond handcrafted features')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(join(folder, 'mapping.png'), dpi=150)
    plt.close(fig)

    print('\n\nbest encoded handcrafted features:')
    print(known.head(10).to_string(index=False, float_format='%.3f'))
    print('\nembedding PCs vs handcrafted:')
    print(beyond.to_string(index=False, float_format='%.3f'))
    print('\nclusters predicted from handcrafted features (folds by image):')
    print(by_cluster.to_string(index=False, float_format='%.3f'))


#################################################################
# occlusion
def run_occlusion(df: pd.DataFrame,
                  cluster_column: str,
                  embeddings_folder: str,
                  n_cells: int,
                  output_folder: str
                  ) -> None:
    """
    Occlusion maps of the cluster margin for the prototypes of each cluster
    """
    import torch
    from src.models.clustering.embed_crops import load_model
    from src.models.clustering.embed_crops import load_crops
    from src.models.clustering.embed_crops import embed_images

    folder = join(output_folder, 'occlusion')
    makedirs(folder, exist_ok=True)
    with open(join(embeddings_folder, 'embed_config.json')) as config_file:
        config = json.load(config_file)
    embedded = pd.read_csv(join(embeddings_folder, 'embedded_crops.csv'))
    raw = np.load(join(embeddings_folder, 'raw_embeddings.npy'))
    raw = raw / np.linalg.norm(raw, axis=1, keepdims=True).clip(1e-12)
    position = pd.Series(np.arange(len(embedded)), index=embedded['cell_id'])
    vectors = raw[position.loc[df['cell_id']].to_numpy()]

    labels = df[cluster_column].to_numpy()
    clusters = np.unique(labels)
    centers = np.stack([vectors[labels == cluster].mean(0) for cluster in clusters])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(config['model_name'], device)
    cyto_scale = get_cyto_scale(df)

    def margins(batch_vectors: np.ndarray, cluster_index: int) -> np.ndarray:
        batch_vectors = batch_vectors / np.linalg.norm(batch_vectors, axis=1, keepdims=True).clip(1e-12)
        similarity = batch_vectors @ centers.T
        others = np.delete(similarity, cluster_index, axis=1).max(1) if len(clusters) > 1 else 0
        return similarity[:, cluster_index] - others

    for cluster_index, cluster in enumerate(clusters):
        members = np.flatnonzero(labels == cluster)
        own = 1 - vectors[members] @ centers[cluster_index]
        chosen = members[np.argsort(own)[:n_cells]]
        fig, axes = plt.subplots(2, len(chosen), figsize=(2.4 * len(chosen), 5), squeeze=False)
        for column, index in enumerate(chosen):
            row = df.iloc[index]
            images, masks = load_crops(df.iloc[[index]], config)
            image, mask = images[0], masks[0]
            size = image.shape[0]
            patch, stride = max(4, size // 7), max(2, size // 14)
            starts = list(range(0, size - patch + 1, stride))
            occluded, boxes = [], []
            for y in starts:
                for x in starts:
                    copy = image.copy()
                    copy[y:y + patch, x:x + patch] = 0
                    occluded.append(copy)
                    boxes.append((y, x))
            base = margins(embed_images(model, [image], [mask], config, device), cluster_index)[0]
            drops = []
            for start in range(0, len(occluded), 32):
                chunk = occluded[start:start + 32]
                drops.append(base - margins(embed_images(model, chunk, [mask] * len(chunk), config, device),
                                            cluster_index))
            drops = np.concatenate(drops)
            heat, counts = np.zeros((size, size)), np.zeros((size, size))
            for (y, x), drop in zip(boxes, drops):
                heat[y:y + patch, x:x + patch] += drop
                counts[y:y + patch, x:x + patch] += 1
            heat = np.where(counts > 0, heat / counts.clip(1), 0)
            heat[~mask] = np.nan

            display = read_display_crop(row, config['channel'] if config['channel'] != 'bf_gray' else 'bf',
                                        cyto_scale)
            axes[0, column].imshow(display)
            axes[0, column].set_title(f'margin {base:.3f}', fontsize=8)
            limit = np.nanmax(np.abs(heat)) if np.isfinite(heat).any() else 1
            axes[1, column].imshow(display, alpha=0.5)
            axes[1, column].imshow(heat, cmap='RdBu_r', vmin=-limit, vmax=limit, alpha=0.7)
            for ax in axes[:, column]:
                ax.set_xticks([])
                ax.set_yticks([])
        axes[1, 0].set_ylabel('red: region supports\nthis cluster', fontsize=8)
        fig.suptitle(f'cluster {cluster}: occlusion of the cluster margin')
        fig.tight_layout()
        fig.savefig(join(folder, f'cluster_{cluster}.png'), dpi=150)
        plt.close(fig)
        print(f'occlusion maps of cluster {cluster} saved')


#################################################################
# main pipeline
def interpret_image_clusters(args_dict: dict) -> None:
    """
    Runs the chosen tasks
    """
    output_folder = args_dict['output_folder']
    makedirs(output_folder, exist_ok=True)
    if args_dict['score']:
        score_blind(join(output_folder, 'blind', 'key.csv'), args_dict['score'], join(output_folder, 'blind'))
        return

    df = load_clusters(args_dict['clusters'], args_dict['cluster_column'], args_dict['crop_folders'])
    embeddings_folder = args_dict['embeddings']
    space_path = args_dict['space'] or (join(embeddings_folder, 'prepared_features.pickle')
                                        if embeddings_folder else None)
    space = load_space(df, space_path)
    tasks = args_dict['tasks']

    if 'montage' in tasks:
        run_montage(df, args_dict['cluster_column'], space, args_dict['display'], output_folder)
    if 'blind' in tasks:
        run_blind(df, args_dict['cluster_column'], args_dict['display'], args_dict['n_triplets'], output_folder)
    if 'mapping' in tasks:
        if embeddings_folder and args_dict['raw_features'] and exists(join(embeddings_folder, 'raw_embeddings.npy')):
            embedded = pd.read_csv(join(embeddings_folder, 'embedded_crops.csv'))
            position = pd.Series(np.arange(len(embedded)), index=embedded['cell_id'])
            raw = np.load(join(embeddings_folder, 'raw_embeddings.npy'))
            in_embedding = df['cell_id'].isin(position.index).to_numpy()
            run_mapping(df[in_embedding].reset_index(drop=True), args_dict['cluster_column'],
                        raw[position.loc[df.loc[in_embedding, 'cell_id']].to_numpy()],
                        args_dict['raw_features'], args_dict['include_bf'], output_folder)
        else:
            print('mapping needs --embeddings and --raw-features, skipped')
    if 'occlusion' in tasks:
        if embeddings_folder:
            run_occlusion(df, args_dict['cluster_column'], embeddings_folder, args_dict['n_occlusion'], output_folder)
        else:
            print('occlusion needs --embeddings, skipped')

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'interprets clusters through images: montages, blind test, embedding mapping, occlusion'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--clusters', dest='clusters', default=None,
                        help='csv with cell_id and the cluster column (clusters.csv of run_density_graph)')
    parser.add_argument('-k', '--cluster-column', dest='cluster_column', default=None,
                        help='cluster column (e.g. hdbscan_cluster)')
    parser.add_argument('-c', '--crop-folders', dest='crop_folders', nargs='+', default=[],
                        help='output folders of make_cell_crops')
    parser.add_argument('-e', '--embeddings', dest='embeddings', default=None,
                        help='output folder of embed_crops (needed for mapping and occlusion)')
    parser.add_argument('-s', '--space', dest='space', default=None,
                        help='prepared_features.pickle of the clustered space, for prototypes '
                             '(default: the embeddings one)')
    parser.add_argument('-r', '--raw-features', dest='raw_features', default=None,
                        help='raw_features.pickle of prepare_features (needed for mapping)')
    parser.add_argument('-t', '--tasks', dest='tasks', nargs='+', default=list(TASKS), choices=TASKS,
                        help='tasks to run')
    parser.add_argument('--display', dest='display', default='both', choices=['cyto', 'bf', 'both'],
                        help='crops shown in montages and triplets')
    parser.add_argument('--n-triplets', dest='n_triplets', type=int, default=90,
                        help='blind triplets to export')
    parser.add_argument('--n-occlusion', dest='n_occlusion', type=int, default=4,
                        help='prototypes per cluster in the occlusion maps')
    parser.add_argument('--include-bf', dest='include_bf', action='store_true',
                        help='includes brightfield rgb (x-gal) features in the mapping')
    parser.add_argument('--score', dest='score', nargs='+', default=None,
                        help='filled answer sheets to score (uses blind/key.csv in the output folder)')
    parser.add_argument('-o', '--output-folder', dest='output_folder', required=True,
                        help='folder which will contain the interpretation')
    args_dict = vars(parser.parse_args())
    if not args_dict['score'] and not (args_dict['clusters'] and args_dict['cluster_column']
                                       and args_dict['crop_folders']):
        parser.error('-i, -k and -c are required unless --score is given')

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    interpret_image_clusters(args_dict)


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
