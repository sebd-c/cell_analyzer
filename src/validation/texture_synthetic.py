# This module checks if texture features measure what they are supposed to measure,
# by computing them on synthetic objects (phantoms) where the ground truth is known.
# Each phantom series changes a single property, keeping everything else fixed:
#   - grain:     size of the texture grains (smoothing sigma of a random field)
#   - amplitude: contrast of the texture (std of the field), same grains and mean
#   - mean:      brightness of the object, same texture (ideally texture should not change)
#   - spot_density: number of spots per area, fixed spot size
#   - spot_size: size of the spots, fixed number of spots
# Phantoms are drawn inside real object masks (if a masks folder is given) or ellipses.
# The report gives the spearman correlation between the known property and each feature,
# and how much each feature changes along the series in units of its spread between phantoms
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
from src._execution_formatting import get_files_in_folder
from src.validation._validation_utils import compute_cell_features
from src.validation._validation_utils import crop_object

#################################################################
# phantom series definition
# baseline values, used for every property that is not being varied
BASE_MEAN = 128
BASE_STD = 15
BASE_GRAIN = 2.0
BASE_SPOT_DENSITY = 0.002
BASE_SPOT_SIGMA = 1.5
SPOT_DEPTH = 60

SERIES = {'grain': [0.5, 1.0, 2.0, 4.0, 8.0],
          'amplitude': [4, 8, 15, 25, 40],
          'mean': [60, 95, 128, 160, 190],
          'spot_density': [0.0, 0.0005, 0.001, 0.002, 0.004],
          'spot_size': [0.8, 1.2, 1.6, 2.4, 3.2]
          }

# expected direction of each feature family along each series is not imposed,
# the only expectation imposed is for the 'mean' series: texture should not change
PAD = 25


#################################################################
# phantom generation
def get_ellipse_masks(n_masks: int,
                      rng: np.random.Generator
                      ) -> list:
    """
    Returns a list of random ellipse binary masks
    """
    masks = []
    for _ in range(n_masks):
        a, b = rng.uniform(40, 90), rng.uniform(25, 50)
        size = int(2 * max(a, b) + 2 * PAD)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv.ellipse(mask, (size // 2, size // 2), (int(a), int(b)), rng.uniform(0, 180), 0, 360, 1, -1)
        masks.append(mask)

    return masks


def get_real_masks(masks_folder: str,
                   extension: str,
                   n_masks: int,
                   min_area: int,
                   max_area: int,
                   rng: np.random.Generator
                   ) -> list:
    """
    Returns a list of cropped binary masks of real objects
    """
    mask_files = get_files_in_folder(path_to_folder=masks_folder, extension=extension)
    rng.shuffle(mask_files)

    masks = []
    for mask_file in mask_files:
        label_mask = tifffile.imread(join(masks_folder, mask_file))
        labels, areas = np.unique(label_mask, return_counts=True)
        valid = [label for label, area in zip(labels, areas) if label != 0 and min_area <= area <= max_area]
        rng.shuffle(valid)
        for label in valid[:max(1, n_masks // 5)]:
            mask = (label_mask == label).astype(np.uint8)
            _, cropped = crop_object(mask, mask, PAD)
            masks.append(np.pad(cropped, PAD))
            if len(masks) == n_masks:
                return masks

    return masks


def make_field(shape: tuple,
               grain: float,
               mean: float,
               std: float,
               rng: np.random.Generator
               ) -> np.ndarray:
    """
    Gaussian random field with a given grain size (smoothing sigma), mean and std
    """
    field = rng.normal(0, 1, shape)
    if grain > 0:
        field = cv.GaussianBlur(field, (0, 0), grain)
    field = (field - field.mean()) / (field.std() + 1e-12)

    return mean + std * field


def add_spots(image: np.ndarray,
              mask: np.ndarray,
              density: float,
              sigma: float,
              depth: float,
              rng: np.random.Generator
              ) -> tuple:
    """
    Adds gaussian spots (positive depth = bright, negative = dark) at random positions
    inside the mask, keeping them at least 3 sigma away from the mask border.
    Returns (image, number of spots added)
    """
    inner = cv.erode(mask, np.ones((3, 3), np.uint8), iterations=int(np.ceil(3 * sigma)))
    ys, xs = np.where(inner > 0)
    n_spots = int(round(density * mask.sum()))
    if n_spots == 0 or len(ys) == 0:
        return image, 0

    chosen = rng.choice(len(ys), size=min(n_spots, len(ys)), replace=False)
    spots = np.zeros(image.shape, dtype=np.float64)
    spots[ys[chosen], xs[chosen]] = 1.0
    spots = cv.GaussianBlur(spots, (0, 0), sigma)
    # each spot peaks at 'depth' above/below the field
    spots *= 2 * np.pi * sigma ** 2

    return image + depth * spots, len(chosen)


def make_phantom(mask: np.ndarray,
                 series: str,
                 value: float,
                 spot_sign: int,
                 rng: np.random.Generator
                 ) -> tuple:
    """
    Builds one phantom image for a series/value, returns (uint8 image, true spot count)
    """
    grain = value if series == 'grain' else BASE_GRAIN
    std = value if series == 'amplitude' else BASE_STD
    mean = value if series == 'mean' else BASE_MEAN

    # texture series have no spots, spot series have a low contrast background
    if series in ('spot_density', 'spot_size'):
        image = make_field(mask.shape, BASE_GRAIN, BASE_MEAN, BASE_STD / 3, rng)
        density = value if series == 'spot_density' else BASE_SPOT_DENSITY
        sigma = value if series == 'spot_size' else BASE_SPOT_SIGMA
        image, n_spots = add_spots(image, mask, density, sigma, spot_sign * SPOT_DEPTH, rng)
    else:
        image = make_field(mask.shape, grain, mean, std, rng)
        n_spots = 0

    # outside the object, a flat background (it must not affect any feature)
    image = np.where(mask > 0, image, 200)

    return np.clip(np.round(image), 0, 255).astype(np.uint8), n_spots


#################################################################
# per phantom processing
def process_phantom(task: tuple) -> list:
    """
    Builds a phantom and computes its features, for each requested channel convention
    """
    mask_index, mask, series, value, replicate, channels, seed = task
    rows = []
    for channel in channels:
        # grayscale looks for bright spots, brightfield channels for dark ones
        spot_sign = 1 if channel == 'grayscale' else -1
        rng = np.random.default_rng([seed, mask_index, replicate, int(value * 1e4), len(series)])
        image, n_spots = make_phantom(mask, series, value, spot_sign, rng)
        features = compute_cell_features(image=image, mask=mask, channel=channel)

        for feature, feature_value in features.items():
            rows.append({'series': series,
                         'value': value,
                         'mask_index': mask_index,
                         'replicate': replicate,
                         'channel': channel,
                         'true_spot_count': n_spots,
                         'feature': feature.replace(f'{channel}_', '', 1),
                         'feature_value': feature_value})

    return rows


#################################################################
# summarizing and plotting
def summarize(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each series/channel/feature, spearman between the known property and the feature,
    and the change along the series (difference of the extreme levels medians)
    in units of the feature's pooled within-level std
    """
    rows = []
    for (series, channel, feature), sub_df in long_df.groupby(['series', 'channel', 'feature']):
        sub_df = sub_df.dropna(subset=['feature_value'])
        if sub_df['feature_value'].nunique() < 2:
            rho = np.nan
        else:
            rho = spearmanr(sub_df['value'], sub_df['feature_value']).statistic

        levels = sub_df.groupby('value')['feature_value']
        medians = levels.median()
        within_std = np.sqrt(levels.var().mean()) if len(medians) else np.nan
        effect = (medians.iloc[-1] - medians.iloc[0]) / (within_std + 1e-12) if len(medians) > 1 else np.nan

        rows.append({'series': series,
                     'channel': channel,
                     'feature': feature,
                     'spearman_with_property': rho,
                     'effect_in_within_stds': effect})

    return pd.DataFrame(rows)


def summarize_spot_recovery(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compares the detected spot count with the true number of spots added
    """
    spots_df = long_df[(long_df['feature'] == 'spot_count')
                       & long_df['series'].isin(['spot_density', 'spot_size'])]
    rows = []
    for (series, channel, value), sub_df in spots_df.groupby(['series', 'channel', 'value']):
        rows.append({'series': series,
                     'channel': channel,
                     'value': value,
                     'true_count_median': sub_df['true_spot_count'].median(),
                     'detected_count_median': sub_df['feature_value'].median(),
                     'recovery_ratio_median': (sub_df['feature_value']
                                               / sub_df['true_spot_count'].replace(0, np.nan)).median()})

    return pd.DataFrame(rows)


def plot_series(long_df: pd.DataFrame,
                output_folder: str
                ) -> None:
    """
    One figure per channel: one panel per series, each line a feature (standardized),
    showing median feature value along the series
    """
    for channel, channel_df in long_df.groupby('channel'):
        series_list = list(SERIES.keys())
        fig, axes = plt.subplots(1, len(series_list), figsize=(4 * len(series_list), 4), sharey=True)
        for ax, series in zip(axes, series_list):
            series_df = channel_df[channel_df['series'] == series]
            for feature, feature_df in series_df.groupby('feature'):
                values = feature_df['feature_value']
                if values.std() == 0 or values.isna().all():
                    continue
                standardized = (values - values.mean()) / values.std()
                curve = standardized.groupby(feature_df['value']).median()
                ax.plot(curve.index, curve.values, alpha=0.5, lw=1)
            ax.set_title(series)
            ax.set_xlabel('property value')
        axes[0].set_ylabel('median feature (z-score)')
        fig.suptitle(f'{channel}: each line is a feature')
        fig.tight_layout()
        fig.savefig(join(output_folder, f'synthetic_series_{channel}.png'), dpi=150)
        plt.close(fig)


def plot_heatmap(summary_df: pd.DataFrame,
                 output_folder: str
                 ) -> None:
    """
    Feature x series heatmap of spearman with the known property, one per channel
    """
    for channel, channel_df in summary_df.groupby('channel'):
        table = channel_df.pivot(index='feature', columns='series', values='spearman_with_property')
        table = table[[series for series in SERIES if series in table.columns]]
        fig, ax = plt.subplots(figsize=(6, max(4, 0.2 * len(table))))
        image = ax.imshow(table.values, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha='right')
        ax.set_yticks(range(len(table)), table.index, fontsize=6)
        fig.colorbar(image, ax=ax, label='spearman with known property', shrink=0.5)
        ax.set_title(channel)
        fig.tight_layout()
        fig.savefig(join(output_folder, f'synthetic_spearman_{channel}.png'), dpi=150)
        plt.close(fig)


def save_examples(masks: list,
                  output_folder: str,
                  seed: int
                  ) -> None:
    """
    Saves one example phantom per series level, to visually check the phantoms
    """
    mask = masks[0]
    fig, axes = plt.subplots(len(SERIES), len(next(iter(SERIES.values()))), figsize=(12, 2.6 * len(SERIES)))
    for row, (series, values) in enumerate(SERIES.items()):
        for column, value in enumerate(values):
            rng = np.random.default_rng(seed)
            image, _ = make_phantom(mask, series, value, -1, rng)
            axes[row, column].imshow(image, cmap='gray', vmin=0, vmax=255)
            axes[row, column].set_title(f'{series}={value}', fontsize=8)
            axes[row, column].axis('off')
    fig.tight_layout()
    fig.savefig(join(output_folder, 'synthetic_examples.png'), dpi=120)
    plt.close(fig)


#################################################################
# main analysis
def run_synthetic(masks_folder: str | None,
                  extension: str,
                  channels: list,
                  n_masks: int,
                  replicates: int,
                  min_area: int,
                  max_area: int,
                  workers: int,
                  seed: int,
                  output_folder: str
                  ) -> None:
    """
    Builds every phantom series, computes features and saves the reports
    """
    makedirs(output_folder, exist_ok=True)
    rng = np.random.default_rng(seed)

    if masks_folder:
        masks = get_real_masks(masks_folder, extension, n_masks, min_area, max_area, rng)
    else:
        masks = get_ellipse_masks(n_masks, rng)
    print(f'\n{len(masks)} masks used')

    save_examples(masks, output_folder, seed)

    tasks = [(mask_index, mask, series, value, replicate, channels, seed)
             for mask_index, mask in enumerate(masks)
             for series, values in SERIES.items()
             for value in values
             for replicate in range(replicates)]

    rows = []
    with Pool(workers) as pool:
        for task_index, task_rows in enumerate(pool.imap_unordered(process_phantom, tasks, chunksize=4), 1):
            print_progress_message(base_string='processing phantom #INDEX# of #TOTAL#',
                                   index=task_index,
                                   total=len(tasks))
            rows.extend(task_rows)

    long_df = pd.DataFrame(rows)
    long_df.to_csv(join(output_folder, 'synthetic_values.csv'), index=False)

    summary_df = summarize(long_df)
    summary_df.to_csv(join(output_folder, 'synthetic_summary.csv'), index=False)

    spots_df = summarize_spot_recovery(long_df)
    spots_df.to_csv(join(output_folder, 'synthetic_spot_recovery.csv'), index=False)

    plot_series(long_df, output_folder)
    plot_heatmap(summary_df, output_folder)

    # console digest
    table = summary_df.pivot_table(index=['channel', 'feature'], columns='series',
                                   values='spearman_with_property')
    print('\nspearman with the known property (mean column: should be ~0 for texture):')
    print(table.round(2).to_string())
    print('\nspot recovery:')
    print(spots_df.round({'true_count_median': 1, 'detected_count_median': 1, 'recovery_ratio_median': 2}).to_string(index=False))

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'checks texture features on synthetic phantoms with known properties'

    parser = ArgumentParser(description=description)

    parser.add_argument('-m', '--masks-folder',
                        dest='masks_folder',
                        required=False,
                        default=None,
                        help='defines path to folder containing labeled masks, whose shapes are used '
                             'for the phantoms (ellipses are used if not given)')

    parser.add_argument('-x', '--extension',
                        dest='extension',
                        required=False,
                        default='.tif',
                        help='defines extension of masks')

    parser.add_argument('-c', '--channels',
                        dest='channels',
                        required=False,
                        default='grayscale,red',
                        help='comma separated channel conventions to test '
                             '(grayscale = bright spots, red/green/blue = dark spots)')

    parser.add_argument('-n', '--n-masks',
                        dest='n_masks',
                        required=False,
                        type=int,
                        default=8,
                        help='defines number of object shapes')

    parser.add_argument('-r', '--replicates',
                        dest='replicates',
                        required=False,
                        type=int,
                        default=3,
                        help='defines number of random replicates per shape and level')

    parser.add_argument('-a', '--min-area',
                        dest='min_area',
                        required=False,
                        type=int,
                        default=2000,
                        help='defines minimum real object area in pixels')

    parser.add_argument('-A', '--max-area',
                        dest='max_area',
                        required=False,
                        type=int,
                        default=30000,
                        help='defines maximum real object area in pixels (glcm is slow on huge objects)')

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

    run_synthetic(masks_folder=args_dict['masks_folder'],
                  extension=args_dict['extension'],
                  channels=args_dict['channels'].split(','),
                  n_masks=args_dict['n_masks'],
                  replicates=args_dict['replicates'],
                  min_area=args_dict['min_area'],
                  max_area=args_dict['max_area'],
                  workers=args_dict['workers'],
                  seed=args_dict['seed'],
                  output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
