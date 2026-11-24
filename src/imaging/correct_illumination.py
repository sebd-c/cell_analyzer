# This module reduces the image effect (differences of illumination/staining
# background between imgs, and uneven illumination inside each img) before features
# are extracted. It works on the raw imgs, using the segmentation masks only to know
# where the cells are, so the background is estimated from cell-free pixels only.
#   - brightfield/phase mode (multiplicative): img = illumination x sample,
#     so each pixel is divided by the local background and multiplied by a reference
#     level (the median background of the whole folder): every img ends up with the
#     same flat background, and the relative darkening by cells/stain is kept
#   - fluorescence mode (additive): img = signal + background (offset, autofluorescence,
#     stray light), so the local background is subtracted and the folder reference
#     background level is added back (avoids clipping at 0).
#     uneven excitation (a multiplicative effect) can't be estimated from the background
#     of a fluorescence img, an optional flat-field img can be given for that
# The local background is a heavily smoothed map of the cell-free pixels
# (normalized convolution on a downscaled img), so it follows illumination gradients
# but not the cells. Outputs keep names, bit depth and channel order of the inputs,
# so they can be used directly by the segmentation df generator.
# A csv report gives, per img and channel, the background level and its spatial
# variation before and after the correction.
# This does not remove real biological differences between imgs, which is why
# features are not normalized per img (each img has a single treatment, so a per-img
# normalization would also erase the treatment effect)
##################################################################
# imports
import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from src._execution_formatting import enter_to_continue
from src._execution_formatting import get_files_in_folder
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters


#################################################################
# background estimation
def get_background_mask(mask: np.ndarray,
                        margin: int
                        ) -> np.ndarray:
    """
    Returns a boolean mask of cell-free pixels, excluding a margin around every object
    (halos and unsegmented cell borders)
    """
    objects = (mask > 0).astype(np.uint8)
    if margin > 0:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        objects = cv.dilate(objects, kernel)

    return objects == 0


def estimate_background_map(channel: np.ndarray,
                            background_mask: np.ndarray,
                            sigma: float,
                            downscale: int
                            ) -> np.ndarray:
    """
    Estimates a smooth background map from the cell-free pixels only:
    blur(img * bg) / blur(bg), computed on a downscaled img for speed.
    Regions far from any background pixel (big cell clusters) get the
    img's global background median.
    """
    h, w = channel.shape
    small_size = (max(w // downscale, 1), max(h // downscale, 1))

    channel_f = channel.astype(np.float64)
    weights = background_mask.astype(np.float64)

    # area interpolation averages the pixels of each block,
    # so blocks partly covered by cells are weighted by their background fraction
    small_num = cv.resize(channel_f * weights, small_size, interpolation=cv.INTER_AREA)
    small_den = cv.resize(weights, small_size, interpolation=cv.INTER_AREA)

    small_sigma = max(sigma / downscale, 1.0)
    blur_num = cv.GaussianBlur(small_num, (0, 0), small_sigma, borderType=cv.BORDER_REFLECT)
    blur_den = cv.GaussianBlur(small_den, (0, 0), small_sigma, borderType=cv.BORDER_REFLECT)

    global_level = float(np.median(channel[background_mask])) if background_mask.any() else float(np.median(channel))
    small_map = np.where(blur_den > 0.05, blur_num / np.maximum(blur_den, 1e-12), global_level)

    return cv.resize(small_map, (w, h), interpolation=cv.INTER_LINEAR)


def get_background_stats(channel: np.ndarray,
                         background_mask: np.ndarray,
                         background_map: np.ndarray
                         ) -> tuple:
    """
    Returns (median background level, spatial coefficient of variation of the background map
    over the background pixels)
    """
    level = float(np.median(channel[background_mask]))
    map_values = background_map[background_mask]
    variation = float(map_values.std() / (map_values.mean() + 1e-12))

    return level, variation


#################################################################
# io helpers
def read_image_channels(image_path: str) -> tuple:
    """
    Reads an img as stored (BGR for color imgs) and returns (list of 2D channels, original img)
    """
    image = cv.imread(image_path, -1)
    if image.ndim == 2:
        return [image], image

    return list(cv.split(image)), image


def get_channel_names(n_channels: int) -> list:
    """
    Channel names in opencv order
    """
    return ['grayscale'] if n_channels == 1 else ['blue', 'green', 'red']


#################################################################
# correction
def get_reference_levels(images_folder: str,
                         masks_folder: str,
                         image_files: list,
                         margin: int
                         ) -> np.ndarray:
    """
    First pass: median background level per channel of every img,
    returning the median over imgs (per channel), used as common reference level
    """
    levels = []
    for file_index, image_file in enumerate(image_files, 1):
        print_progress_message(base_string='measuring background #INDEX# of #TOTAL#',
                               index=file_index,
                               total=len(image_files))
        channels, _ = read_image_channels(join(images_folder, image_file))
        mask = tifffile.imread(join(masks_folder, image_file))
        background_mask = get_background_mask(mask, margin)
        levels.append([np.median(channel[background_mask]) for channel in channels])

    return np.median(np.array(levels), axis=0)


def correct_single_image(image_path: str,
                         mask_path: str,
                         output_path: str,
                         mode: str,
                         reference_levels: np.ndarray,
                         flatfield: np.ndarray | None,
                         margin: int,
                         sigma: float,
                         downscale: int
                         ) -> list:
    """
    Corrects one img and saves it, returning report rows (one per channel)
    """
    channels, original = read_image_channels(image_path)
    mask = tifffile.imread(mask_path)
    background_mask = get_background_mask(mask, margin)
    max_value = np.iinfo(original.dtype).max if np.issubdtype(original.dtype, np.integer) else None

    corrected_channels = []
    report_rows = []
    for channel_index, channel in enumerate(channels):
        channel_f = channel.astype(np.float64)

        # optional flat-field (fluorescence excitation unevenness), normalized to mean 1
        if flatfield is not None:
            flat = flatfield if flatfield.ndim == 2 else flatfield[..., channel_index]
            channel_f = channel_f / np.maximum(flat / flat.mean(), 1e-6)

        background_map = estimate_background_map(channel_f, background_mask, sigma, downscale)
        level_before, variation_before = get_background_stats(channel_f, background_mask, background_map)

        reference = reference_levels[channel_index]
        if mode == 'brightfield':
            corrected = channel_f * reference / np.maximum(background_map, 1e-6)
        else:
            corrected = channel_f - background_map + reference

        if max_value is not None:
            clipped_fraction = float(np.mean((corrected < 0) | (corrected > max_value)))
            corrected = np.clip(np.round(corrected), 0, max_value)
        else:
            clipped_fraction = 0.0
        corrected = corrected.astype(original.dtype)
        corrected_channels.append(corrected)

        # re-estimating the background on the corrected img, to report the residual effect
        corrected_map = estimate_background_map(corrected.astype(np.float64), background_mask, sigma, downscale)
        level_after, variation_after = get_background_stats(corrected.astype(np.float64),
                                                            background_mask, corrected_map)

        report_rows.append({'channel': get_channel_names(len(channels))[channel_index],
                            'background_fraction': float(background_mask.mean()),
                            'reference_level': float(reference),
                            'level_before': level_before,
                            'level_after': level_after,
                            'spatial_cv_before': variation_before,
                            'spatial_cv_after': variation_after,
                            'clipped_fraction': clipped_fraction})

    corrected_image = corrected_channels[0] if len(corrected_channels) == 1 else cv.merge(corrected_channels)
    cv.imwrite(output_path, corrected_image)

    return report_rows


def correct_dir_images(images_folder: str,
                       masks_folder: str,
                       output_folder: str,
                       extension: str,
                       mode: str,
                       flatfield_path: str | None,
                       margin: int,
                       sigma: float,
                       downscale: int
                       ) -> None:
    """
    Corrects every img with a same-named mask and saves the imgs and the report
    """
    makedirs(output_folder, exist_ok=True)

    mask_files = set(get_files_in_folder(path_to_folder=masks_folder, extension=extension))
    image_files = [image_file
                   for image_file in get_files_in_folder(path_to_folder=images_folder, extension=extension)
                   if image_file in mask_files]
    skipped = len(get_files_in_folder(path_to_folder=images_folder, extension=extension)) - len(image_files)
    if skipped:
        print(f'\n{skipped} imgs without a same-named mask will be skipped')

    flatfield = cv.imread(flatfield_path, -1).astype(np.float64) if flatfield_path else None

    reference_levels = get_reference_levels(images_folder, masks_folder, image_files, margin)
    channel_names = get_channel_names(len(reference_levels))
    print('\nreference background levels: '
          + ', '.join(f'{name}={level:.1f}' for name, level in zip(channel_names, reference_levels)))

    report_rows = []
    for file_index, image_file in enumerate(image_files, 1):
        print_progress_message(base_string='correcting img #INDEX# of #TOTAL#',
                               index=file_index,
                               total=len(image_files))
        rows = correct_single_image(image_path=join(images_folder, image_file),
                                    mask_path=join(masks_folder, image_file),
                                    output_path=join(output_folder, image_file),
                                    mode=mode,
                                    reference_levels=reference_levels,
                                    flatfield=flatfield,
                                    margin=margin,
                                    sigma=sigma,
                                    downscale=downscale)
        for row in rows:
            row['image_name'] = image_file
        report_rows.extend(rows)

    report_df = pd.DataFrame(report_rows)
    report_path = join(output_folder, 'illumination_report.csv')
    report_df.to_csv(report_path, index=False)

    # console digest: spread of background levels between imgs, before and after
    summary = report_df.groupby('channel').agg(level_before_std=('level_before', 'std'),
                                               level_after_std=('level_after', 'std'),
                                               spatial_cv_before=('spatial_cv_before', 'median'),
                                               spatial_cv_after=('spatial_cv_after', 'median'),
                                               max_clipped_fraction=('clipped_fraction', 'max'))
    print('\nbetween-img std of background level and median within-img spatial cv:')
    print(summary.round(4).to_string())

    print(f'\nreport saved to {report_path}')
    print(f'output saved to {output_folder}')
    print('processing complete!')


#####################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'corrects uneven illumination and background differences between imgs'

    parser = ArgumentParser(description=description)

    parser.add_argument('-i', '--input-folder',
                        dest='input_folder',
                        required=True,
                        help='defines path to folder containing raw imgs (rgb brightfield or grayscale)')

    parser.add_argument('-m', '--masks-folder',
                        dest='masks_folder',
                        required=True,
                        help='defines path to folder containing labeled masks of the cells (same names as imgs), '
                             'cytoplasm masks are recommended since they cover the whole cell')

    parser.add_argument('-t', '--mode',
                        dest='mode',
                        required=False,
                        default='brightfield',
                        choices=['brightfield', 'fluorescence'],
                        help='brightfield/phase imgs are corrected by division, fluorescence by subtraction')

    parser.add_argument('-x', '--images-extension',
                        dest='images_extension',
                        required=False,
                        default='.tif',
                        help='defines extension of imgs and masks')

    parser.add_argument('-f', '--flatfield',
                        dest='flatfield',
                        required=False,
                        default=None,
                        help='optional flat-field img (e.g. a uniform fluorescent slide), '
                             'used to correct uneven excitation in fluorescence mode')

    parser.add_argument('-g', '--margin',
                        dest='margin',
                        required=False,
                        type=int,
                        default=15,
                        help='defines margin in pixels around cells excluded from background')

    parser.add_argument('-s', '--sigma',
                        dest='sigma',
                        required=False,
                        type=float,
                        default=150,
                        help='defines smoothing sigma in pixels of the background map '
                             '(should be several cell diameters)')

    parser.add_argument('-d', '--downscale',
                        dest='downscale',
                        required=False,
                        type=int,
                        default=8,
                        help='defines downscale factor used to estimate the background map')

    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder to save corrected imgs')

    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function


def main():
    """Runs main code."""
    args_dict = get_args_dict()

    print_execution_parameters(params_dict=args_dict)

    enter_to_continue()

    correct_dir_images(images_folder=args_dict['input_folder'],
                       masks_folder=args_dict['masks_folder'],
                       output_folder=args_dict['output_folder'],
                       extension=args_dict['images_extension'],
                       mode=args_dict['mode'],
                       flatfield_path=args_dict['flatfield'],
                       margin=args_dict['margin'],
                       sigma=args_dict['sigma'],
                       downscale=args_dict['downscale'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
