# This module checks if texture features behave as expected under
# image transformations with a known expected outcome:
#   - geometric (rotations/flips): features should not change, since the
#     GLCM is averaged over angles and the LBP is rotation invariant.
#     rot90/rot180/flips are exact, rot30 needs interpolation (approximate)
#   - photometric (gain, offset, gamma): LBP should not change (it only uses the sign
#     of neighbor differences, so it is invariant to any monotonic intensity change),
#     GLCM/local features will change, showing how much they depend on brightness
#   - noise: shows how stable each feature is to acquisition noise
# For each feature and transformation it reports the spearman correlation between
# original and transformed values across cells (rank stability) and the median
# relative change
##################################################################
# imports
import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from multiprocessing import Pool
from scipy.stats import spearmanr
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.validation._validation_utils import compute_cell_features
from src.validation._validation_utils import read_channel_image
from src.validation._validation_utils import crop_object
from src.validation._validation_utils import sample_objects

#################################################################
# transformations
# padding around the object, larger than the biggest glcm distance
CROP_PAD = 25


def rotate_any(image: np.ndarray,
               mask: np.ndarray,
               angle: float
               ) -> tuple:
    """
    Rotates image (bilinear) and mask (nearest) by any angle, expanding the canvas
    """
    h, w = mask.shape
    matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2

    rotated_image = cv.warpAffine(image, matrix, (new_w, new_h),
                                  flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
    rotated_mask = cv.warpAffine(mask, matrix, (new_w, new_h), flags=cv.INTER_NEAREST)

    return rotated_image, rotated_mask


def to_uint8(image: np.ndarray) -> np.ndarray:
    """
    Rounds and clips to uint8, as an acquisition would
    """
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def get_transforms(seed: int) -> dict:
    """
    Returns a dict of name -> (group, function(image, mask) -> (image, mask))
    """
    rng = np.random.default_rng(seed)

    def gamma(image, value):
        return to_uint8(255.0 * (image / 255.0) ** value)

    def noise(image, sigma):
        return to_uint8(image + rng.normal(0, sigma, image.shape))

    return {
        'rot90': ('geometric', lambda i, m: (np.rot90(i).copy(), np.rot90(m).copy())),
        'rot180': ('geometric', lambda i, m: (np.rot90(i, 2).copy(), np.rot90(m, 2).copy())),
        'flip_h': ('geometric', lambda i, m: (np.fliplr(i).copy(), np.fliplr(m).copy())),
        'flip_v': ('geometric', lambda i, m: (np.flipud(i).copy(), np.flipud(m).copy())),
        'rot30': ('geometric', lambda i, m: rotate_any(i, m, 30)),
        'gain_0.8': ('photometric', lambda i, m: (to_uint8(i * 0.8), m)),
        'gain_1.25': ('photometric', lambda i, m: (to_uint8(i * 1.25), m)),
        'offset_-20': ('photometric', lambda i, m: (to_uint8(i.astype(float) - 20), m)),
        'offset_+20': ('photometric', lambda i, m: (to_uint8(i.astype(float) + 20), m)),
        'gamma_0.8': ('photometric', lambda i, m: (gamma(i, 0.8), m)),
        'gamma_1.25': ('photometric', lambda i, m: (gamma(i, 1.25), m)),
        'noise_2': ('noise', lambda i, m: (noise(i, 2), m)),
        'noise_5': ('noise', lambda i, m: (noise(i, 5), m)),
    }


#################################################################
# per object processing
def process_object(task: tuple) -> list:
    """
    Computes features of one object for the original and every transformed version.
    Returns a list of row dicts.
    """
    images_folder, masks_folder, image_name, label, channels, seed = task

    channel_images = read_channel_image(join(images_folder, image_name))
    full_mask = (tifffile.imread(join(masks_folder, image_name)) == label).astype(np.uint8)

    # seed per object, so noise is reproducible
    transforms = get_transforms(seed + label)

    rows = []
    for channel in channels:
        if channel not in channel_images:
            continue

        image, mask = crop_object(channel_images[channel], full_mask, CROP_PAD)

        versions = {'original': ('original', image, mask)}
        for name, (group, function) in transforms.items():
            transformed_image, transformed_mask = function(image, mask)
            versions[name] = (group, transformed_image, transformed_mask)

        for name, (group, version_image, version_mask) in versions.items():
            features = compute_cell_features(image=version_image,
                                             mask=version_mask,
                                             channel=channel)
            for feature, value in features.items():
                rows.append({'image_name': image_name,
                             'label': label,
                             'channel': channel,
                             'transform': name,
                             'group': group,
                             'feature': feature,
                             'value': value})

    return rows


#################################################################
# summarizing
def summarize(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each feature/transform, compares transformed values against the originals:
    spearman across cells and median relative absolute change
    """
    original = long_df[long_df['transform'] == 'original'].set_index(['image_name', 'label', 'feature'])['value']

    summary_rows = []
    for (transform, group, feature), sub_df in long_df[long_df['transform'] != 'original'].groupby(
            ['transform', 'group', 'feature']):
        transformed = sub_df.set_index(['image_name', 'label', 'feature'])['value']
        paired = pd.concat([original, transformed], axis=1, join='inner').dropna()
        paired.columns = ['original', 'transformed']

        if len(paired) < 3 or paired['original'].nunique() < 2:
            rho = np.nan
        else:
            rho = spearmanr(paired['original'], paired['transformed']).statistic

        # change relative to the spread between cells, so all features are comparable
        between_cells_std = paired['original'].std()
        relative_change = (paired['transformed'] - paired['original']).abs() / (between_cells_std + 1e-12)

        summary_rows.append({'feature': feature,
                             'transform': transform,
                             'group': group,
                             'n_cells': len(paired),
                             'spearman': rho,
                             'median_change_in_cell_stds': relative_change.median()})

    return pd.DataFrame(summary_rows)


def plot_heatmap(summary_df: pd.DataFrame,
                 value: str,
                 output_path: str,
                 vmin: float,
                 vmax: float,
                 cmap: str
                 ) -> None:
    """
    Plots a feature x transform heatmap of a summary value
    """
    order = list(dict.fromkeys(summary_df.sort_values(['group', 'transform'])['transform']))
    table = summary_df.pivot(index='feature', columns='transform', values=value)[order]

    fig_height = max(4, 0.18 * len(table))
    fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(order), fig_height))
    image = ax.imshow(table.values, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(order)), order, rotation=60, ha='right', fontsize=8)
    ax.set_yticks(range(len(table)), table.index, fontsize=6)
    fig.colorbar(image, ax=ax, label=value, shrink=0.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


#################################################################
# main analysis
def run_invariance(images_folder: str,
                   masks_folder: str,
                   extension: str,
                   channels: list,
                   n_objects: int,
                   min_area: int,
                   workers: int,
                   seed: int,
                   output_folder: str
                   ) -> None:
    """
    Samples objects, computes features under every transformation and saves the reports
    """
    makedirs(output_folder, exist_ok=True)

    objects = sample_objects(images_folder=images_folder,
                             masks_folder=masks_folder,
                             extension=extension,
                             n_objects=n_objects,
                             min_area=min_area,
                             seed=seed)
    print(f'\n{len(objects)} objects sampled')

    tasks = [(images_folder, masks_folder, image_name, label, channels, seed)
             for image_name, label in objects]

    rows = []
    with Pool(workers) as pool:
        for task_index, task_rows in enumerate(pool.imap_unordered(process_object, tasks), 1):
            print_progress_message(base_string='processing object #INDEX# of #TOTAL#',
                                   index=task_index,
                                   total=len(tasks))
            rows.extend(task_rows)

    long_df = pd.DataFrame(rows)
    long_df.to_csv(join(output_folder, 'invariance_values.csv'), index=False)

    summary_df = summarize(long_df)
    summary_df.to_csv(join(output_folder, 'invariance_summary.csv'), index=False)

    plot_heatmap(summary_df, 'spearman', join(output_folder, 'invariance_spearman.png'),
                 vmin=0, vmax=1, cmap='viridis')
    plot_heatmap(summary_df, 'median_change_in_cell_stds',
                 join(output_folder, 'invariance_change.png'),
                 vmin=0, vmax=1, cmap='magma_r')

    # console digest: worst features per transformation group
    print('\nlowest spearman per transformation group (1 = fully stable):')
    for group, group_df in summary_df.groupby('group'):
        worst = group_df.groupby('feature')['spearman'].min().sort_values().head(10)
        print(f'\n[{group}]')
        print(worst.round(3).to_string())

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'checks texture features stability under rotations, intensity changes and noise'

    parser = ArgumentParser(description=description)

    parser.add_argument('-i', '--images-folder',
                        dest='images_folder',
                        required=True,
                        help='defines path to folder containing the images (grayscale or rgb)')

    parser.add_argument('-m', '--masks-folder',
                        dest='masks_folder',
                        required=True,
                        help='defines path to folder containing labeled masks (same names as images)')

    parser.add_argument('-x', '--extension',
                        dest='extension',
                        required=False,
                        default='.tif',
                        help='defines extension of images and masks')

    parser.add_argument('-c', '--channels',
                        dest='channels',
                        required=False,
                        default='grayscale,red',
                        help='comma separated channels to test (grayscale for 1-channel imgs, '
                             'red/green/blue for rgb imgs)')

    parser.add_argument('-n', '--n-objects',
                        dest='n_objects',
                        required=False,
                        type=int,
                        default=40,
                        help='defines number of objects to sample')

    parser.add_argument('-a', '--min-area',
                        dest='min_area',
                        required=False,
                        type=int,
                        default=500,
                        help='defines minimum object area in pixels')

    parser.add_argument('-j', '--workers',
                        dest='workers',
                        required=False,
                        type=int,
                        default=4,
                        help='defines number of parallel processes')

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

    run_invariance(images_folder=args_dict['images_folder'],
                   masks_folder=args_dict['masks_folder'],
                   extension=args_dict['extension'],
                   channels=args_dict['channels'].split(','),
                   n_objects=args_dict['n_objects'],
                   min_area=args_dict['min_area'],
                   workers=args_dict['workers'],
                   seed=args_dict['seed'],
                   output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
