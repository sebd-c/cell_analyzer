# This module makes the visual check of texture features:
#   - montage mode: for each feature, a figure with the k lowest, k middle and k highest cells,
#     so one can see if the feature follows a visible texture property
#   - blind mode: exports pairs of cells (one low, one high for a feature) in random order,
#     with an answer sheet for a rater who doesn't know the features values,
#     and a hidden key to score the answers (see score_blind_ratings.py)
# Cells can be ranked by the raw feature or by the feature residualized on size/brightness,
# so the extremes show texture beyond being big or bright.
# Cells are cut from the images using the contours stored in the df, so no masks are needed.
# Features of red/green/blue channels are shown on the rgb brightfield img,
# grayscale features on the grayscale img of their compartment (cyto or nuc)
##################################################################
# imports
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from os.path import exists
from argparse import ArgumentParser
from functools import lru_cache
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.validation._validation_utils import read_df
from src.validation._validation_utils import get_texture_columns
from src.validation._validation_utils import get_reference_columns
from src.validation._validation_utils import parse_feature_name
from src.validation._validation_utils import residualize

#################################################################
# globals
TILE_SIZE = 160
CROP_PAD = 10
OUTLINE_COLOR = (255, 255, 0)


#################################################################
# image helpers
@lru_cache(maxsize=8)
def read_display_image(image_path: str) -> np.ndarray:
    """
    Reads an img for display, as rgb (3-channel) or grayscale (2D)
    """
    image = cv.imread(image_path, -1)
    if image is None:
        raise FileNotFoundError(image_path)
    if image.ndim == 3:
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    if image.dtype != np.uint8:
        image = cv.normalize(image, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    return image


def get_image_folder(column: str,
                     folders: dict
                     ) -> str | None:
    """
    Returns the folder of the img a feature was computed on
    """
    compartment, channel = parse_feature_name(column)
    if channel in ('red', 'green', 'blue'):
        return folders.get('brightfield')

    return folders.get(compartment)


def make_tile(image: np.ndarray,
              contour: np.ndarray,
              draw_outline: bool = True
              ) -> np.ndarray:
    """
    Crops the cell from the img (contour bbox + padding), draws its outline,
    pads it to a square and resizes it to a fixed tile size.
    Every tile has the same size, so the cell's apparent size is not kept
    (scale is not what is being judged).
    """
    contour = contour.reshape(-1, 1, 2).astype(np.int32)
    x, y, w, h = cv.boundingRect(contour)
    x0, y0 = max(x - CROP_PAD, 0), max(y - CROP_PAD, 0)
    x1, y1 = min(x + w + CROP_PAD, image.shape[1]), min(y + h + CROP_PAD, image.shape[0])

    crop = image[y0:y1, x0:x1].copy()
    if crop.ndim == 2:
        crop = cv.cvtColor(crop, cv.COLOR_GRAY2RGB)

    if draw_outline:
        cv.drawContours(crop, [contour - [x0, y0]], -1, OUTLINE_COLOR, 1)

    side = max(crop.shape[:2])
    square = np.zeros((side, side, 3), dtype=np.uint8)
    top, left = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    square[top:top + crop.shape[0], left:left + crop.shape[1]] = crop

    return cv.resize(square, (TILE_SIZE, TILE_SIZE), interpolation=cv.INTER_AREA)


def get_cell_tile(row: pd.Series,
                  column: str,
                  folder: str
                  ) -> np.ndarray:
    """
    Returns the tile of the cell in a df row, for a given feature column
    """
    compartment, _ = parse_feature_name(column)
    image = read_display_image(join(folder, row[f'{compartment}_image_name']))

    return make_tile(image, row[f'{compartment}_contour'])


#################################################################
# ranking
def get_ranking_values(df: pd.DataFrame,
                       column: str,
                       use_residuals: bool
                       ) -> pd.Series:
    """
    Values used to rank cells: raw feature or feature residualized on size/brightness
    """
    if not use_residuals:
        return df[column]

    references = get_reference_columns(df, column)
    residuals, _ = residualize(df, column, references)

    return pd.Series(residuals, index=df.index)


#################################################################
# montage mode
def make_feature_montage(df: pd.DataFrame,
                         column: str,
                         folder: str,
                         k: int,
                         use_residuals: bool,
                         output_folder: str
                         ) -> None:
    """
    Saves a figure with k lowest, k middle and k highest cells for a feature
    """
    values = get_ranking_values(df, column, use_residuals).dropna().sort_values()
    if len(values) < 3 * k:
        print(f'\nnot enough cells for {column}, skipping')
        return

    middle_start = len(values) // 2 - k // 2
    groups = {'lowest': values.index[:k],
              'middle': values.index[middle_start:middle_start + k],
              'highest': values.index[-k:]}

    fig, axes = plt.subplots(3, k, figsize=(1.6 * k, 5.4))
    for row_index, (group, indexes) in enumerate(groups.items()):
        for column_index, cell_index in enumerate(indexes):
            ax = axes[row_index, column_index]
            row = df.loc[cell_index]
            ax.imshow(get_cell_tile(row, column, folder))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f'{row[column]:.3g}', fontsize=7)
            if column_index == 0:
                ax.set_ylabel(group, fontsize=9)

    ranking = 'residual (size/brightness removed)' if use_residuals else 'raw value'
    fig.suptitle(f'{column}  -  ranked by {ranking}, raw value above each cell', fontsize=10)
    fig.tight_layout()
    suffix = '_resid' if use_residuals else ''
    fig.savefig(join(output_folder, f'montage_{column}{suffix}.png'), dpi=130)
    plt.close(fig)


#################################################################
# blind mode
def export_blind_pairs(df: pd.DataFrame,
                       columns: list,
                       folders: dict,
                       n_pairs: int,
                       quantile: float,
                       use_residuals: bool,
                       question: str,
                       seed: int,
                       output_folder: str
                       ) -> None:
    """
    For each feature, draws pairs of one cell from the low tail and one from the high tail,
    shows them side by side in random order as A/B, and saves:
      - pairs/pair_XXXX.png: the imgs to be rated
      - answer_sheet.csv: pair ids and the question, with an empty answer column (A or B)
      - key.csv: which side is high for each pair (hide it from the rater)
    Pairs of all features are shuffled together.
    """
    rng = np.random.default_rng(seed)
    pairs_folder = join(output_folder, 'pairs')
    makedirs(pairs_folder, exist_ok=True)

    pairs = []
    for column in columns:
        folder = get_image_folder(column, folders)
        if folder is None:
            print(f'\nno img folder for {column}, skipping')
            continue

        values = get_ranking_values(df, column, use_residuals).dropna()
        low_cells = values[values <= values.quantile(quantile)].index.to_numpy()
        high_cells = values[values >= values.quantile(1 - quantile)].index.to_numpy()
        n_feature_pairs = min(n_pairs, len(low_cells), len(high_cells))
        low_chosen = rng.choice(low_cells, size=n_feature_pairs, replace=False)
        high_chosen = rng.choice(high_cells, size=n_feature_pairs, replace=False)

        for low_index, high_index in zip(low_chosen, high_chosen):
            pairs.append((column, folder, low_index, high_index))

    order = rng.permutation(len(pairs))
    key_rows = []
    for pair_id, pair_index in enumerate(order, 1):
        print_progress_message(base_string='exporting pair #INDEX# of #TOTAL#',
                               index=pair_id,
                               total=len(order))
        column, folder, low_index, high_index = pairs[pair_index]
        high_side = 'A' if rng.random() < 0.5 else 'B'
        a_index, b_index = (high_index, low_index) if high_side == 'A' else (low_index, high_index)

        tile_a = get_cell_tile(df.loc[a_index], column, folder)
        tile_b = get_cell_tile(df.loc[b_index], column, folder)
        separator = np.full((TILE_SIZE, 8, 3), 255, dtype=np.uint8)
        pair_image = np.hstack([tile_a, separator, tile_b])
        pair_image = cv.copyMakeBorder(pair_image, 22, 0, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        cv.putText(pair_image, 'A', (TILE_SIZE // 2 - 6, 17), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv.putText(pair_image, 'B', (TILE_SIZE + 8 + TILE_SIZE // 2 - 6, 17),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv.imwrite(join(pairs_folder, f'pair_{pair_id:04d}.png'), cv.cvtColor(pair_image, cv.COLOR_RGB2BGR))

        compartment, _ = parse_feature_name(column)
        key_rows.append({'pair_id': pair_id,
                         'feature': column,
                         'ranked_by': 'residual' if use_residuals else 'raw',
                         'high_side': high_side,
                         'a_image': df.loc[a_index, f'{compartment}_image_name'],
                         'a_index': df.loc[a_index, f'{compartment}_index'],
                         'a_value': df.loc[a_index, column],
                         'b_image': df.loc[b_index, f'{compartment}_image_name'],
                         'b_index': df.loc[b_index, f'{compartment}_index'],
                         'b_value': df.loc[b_index, column]})

    pd.DataFrame(key_rows).to_csv(join(output_folder, 'key.csv'), index=False)
    pd.DataFrame({'pair_id': [row['pair_id'] for row in key_rows],
                  'question': question,
                  'answer': ''}).to_csv(join(output_folder, 'answer_sheet.csv'), index=False)

    print(f'\n{len(key_rows)} pairs exported, give only the pairs folder and answer_sheet.csv to the rater')


#################################################################
# main
def run_montage(df_path: str,
                features: str,
                folders: dict,
                k: int,
                use_residuals: bool,
                blind: bool,
                n_pairs: int,
                quantile: float,
                question: str,
                seed: int,
                output_folder: str
                ) -> None:
    """
    Runs montage or blind mode for the requested features
    """
    makedirs(output_folder, exist_ok=True)
    df = read_df(df_path)

    if features == 'all':
        columns = get_texture_columns(df)
    else:
        columns = [column.strip() for column in features.split(',')]
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(f'columns not found in df: {missing}')

    folders = {name: folder for name, folder in folders.items() if folder and exists(folder)}

    if blind:
        export_blind_pairs(df=df,
                           columns=columns,
                           folders=folders,
                           n_pairs=n_pairs,
                           quantile=quantile,
                           use_residuals=use_residuals,
                           question=question,
                           seed=seed,
                           output_folder=output_folder)
    else:
        for column_index, column in enumerate(columns, 1):
            print_progress_message(base_string='making montage #INDEX# of #TOTAL#',
                                   index=column_index,
                                   total=len(columns))
            folder = get_image_folder(column, folders)
            if folder is None:
                print(f'\nno img folder for {column}, skipping')
                continue
            make_feature_montage(df=df,
                                 column=column,
                                 folder=folder,
                                 k=k,
                                 use_residuals=use_residuals,
                                 output_folder=output_folder)

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'visual check of texture features: extreme cells montages or blind rating pairs'

    parser = ArgumentParser(description=description)

    parser.add_argument('-i', '--input-df',
                        dest='input_df',
                        required=True,
                        help='defines path to features df (.pickle or .csv), with contour columns')

    parser.add_argument('-f', '--features',
                        dest='features',
                        required=False,
                        default='all',
                        help='comma separated feature columns, or "all" for every texture column')

    parser.add_argument('-p', '--brightfield-folder',
                        dest='brightfield_folder',
                        required=False,
                        default=None,
                        help='defines path to folder of rgb brightfield imgs (for red/green/blue features)')

    parser.add_argument('-c', '--cyto-folder',
                        dest='cyto_folder',
                        required=False,
                        default=None,
                        help='defines path to folder of cytoplasm grayscale imgs (for cyto grayscale features)')

    parser.add_argument('-n', '--nuc-folder',
                        dest='nuc_folder',
                        required=False,
                        default=None,
                        help='defines path to folder of nuclei grayscale imgs (for nuc grayscale features)')

    parser.add_argument('-k', '--k-cells',
                        dest='k_cells',
                        required=False,
                        type=int,
                        default=10,
                        help='defines number of cells per row in montages')

    parser.add_argument('-r', '--residualize',
                        dest='residualize',
                        action='store_true',
                        help='ranks cells by the feature residualized on size/brightness')

    parser.add_argument('-b', '--blind',
                        dest='blind',
                        action='store_true',
                        help='exports blind rating pairs instead of montages')

    parser.add_argument('--n-pairs',
                        dest='n_pairs',
                        required=False,
                        type=int,
                        default=20,
                        help='defines number of blind pairs per feature')

    parser.add_argument('--quantile',
                        dest='quantile',
                        required=False,
                        type=float,
                        default=0.2,
                        help='defines tails used for blind pairs (0.2 = lowest and highest 20%%)')

    parser.add_argument('-q', '--question',
                        dest='question',
                        required=False,
                        default='Which cell looks more granular/textured? (A or B)',
                        help='defines the question shown in the answer sheet')

    parser.add_argument('-s', '--seed',
                        dest='seed',
                        required=False,
                        type=int,
                        default=0,
                        help='defines random seed')

    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')

    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function


def main():
    """Runs main code."""
    args_dict = get_args_dict()

    print_execution_parameters(params_dict=args_dict)

    enter_to_continue()

    run_montage(df_path=args_dict['input_df'],
                features=args_dict['features'],
                folders={'brightfield': args_dict['brightfield_folder'],
                         'cyto': args_dict['cyto_folder'],
                         'nuc': args_dict['nuc_folder']},
                k=args_dict['k_cells'],
                use_residuals=args_dict['residualize'],
                blind=args_dict['blind'],
                n_pairs=args_dict['n_pairs'],
                quantile=args_dict['quantile'],
                question=args_dict['question'],
                seed=args_dict['seed'],
                output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
