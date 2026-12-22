# This module contains auxiliary functions shared by the texture validation scripts
# (invariance, synthetic phantoms, confounds, montages and biological checks)
##################################################################
# imports
import cv2 as cv
import numpy as np
import pandas as pd
import tifffile
from os.path import join
from scipy.stats import norm
from scipy.stats import rankdata
from src.tabular._texture_features import get_intensity_features
from src.tabular._texture_features import run_lbp_metrics
from src.tabular._texture_features import get_glcm_features
from src.tabular._texture_features import get_local_texture_features
from src.tabular._texture_features import get_spot_features
from src._execution_formatting import get_files_in_folder

#################################################################
# feature extraction params
# these mirror the ones used in src.tabular.generate_segmentation_df,
# if they change there, they must be changed here too
GLCM_LEVELS = 32
GLCM_DISTANCES = [3, 6, 9, 18]
GLCM_ANGLES = [0, 45, 90, 135]
LOCAL_RADIUS = 3
LOCAL_LEVELS = 32

# keywords that identify each feature family in the column names
TEXTURE_KEYS = ('_lbp_', '_glcm_', '_local_', '_spot_')
INTENSITY_SUFFIXES = ('_mean', '_median', '_max', '_min', '_sum', '_int_density')
MORPHO_FEATURES = ('area', 'area_box', 'radius_ratio', 'aspect',
                   'eccentricity', 'roundness', 'ii',
                   'perimeter', 'solidity', 'convexity', 'protrusions',
                   'max_defect_depth', 'inscribed_radius', 'inscribed_ratio',
                   'feret_max', 'feret_min', 'major_axis', 'minor_axis', 'radius_cv')
CHANNELS = ('grayscale', 'red', 'green', 'blue')
COMPARTMENTS = ('cyto', 'nuc')


#################################################################
# feature computation
def compute_cell_features(image: np.ndarray,
                          mask: np.ndarray,
                          channel: str
                          ) -> dict:
    """
    Computes intensity and texture features of a single object,
    using the same functions and params as the segmentation df generator.
    Dark spots are searched in brightfield channels, bright spots in grayscale,
    following the same rule as the generator.
    The list of spot sizes is summarized by its median (validation only column).
    """
    mask = (mask > 0).astype(np.uint8)
    area = float(mask.sum())

    features = {}
    features.update(get_intensity_features(area=area,
                                           image=image,
                                           mask_image=mask,
                                           prefix=channel))
    features.update(run_lbp_metrics(image=image,
                                    mask=mask,
                                    prefix=channel))
    features.update(get_glcm_features(image=image,
                                      mask=mask,
                                      levels=GLCM_LEVELS,
                                      distances=GLCM_DISTANCES,
                                      angles_deg=GLCM_ANGLES,
                                      prefix=channel))
    features.update(get_local_texture_features(image=image,
                                               mask=mask,
                                               radius=LOCAL_RADIUS,
                                               levels=LOCAL_LEVELS,
                                               prefix=channel))
    spots_dict = get_spot_features(image=image,
                                   mask=mask,
                                   prefix=channel,
                                   invert=channel != 'grayscale')

    # unwrapping the spot sizes list into a scalar summary
    spot_sizes = spots_dict.pop(f'{channel}_spot_sizes')[0]
    spots_dict[f'{channel}_spot_size_median'] = float(np.median(spot_sizes)) if spot_sizes else np.nan
    features.update(spots_dict)

    return features


#################################################################
# image/mask io
def read_channel_image(image_path: str) -> dict:
    """
    Reads an image as the segmentation df generator does,
    returning a dict of channel name -> 2D uint8 array.
    3-channel imgs return red/green/blue, 1-channel imgs return grayscale.
    """
    image = cv.imread(image_path, -1)

    if image.ndim == 2:
        return {'grayscale': image}

    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    red, green, blue = cv.split(image)

    return {'red': red, 'green': green, 'blue': blue}


def crop_object(image: np.ndarray,
                mask: np.ndarray,
                pad: int
                ) -> tuple:
    """
    Crops an image and its binary mask to the mask bounding box plus a padding.
    Every feature is restricted to mask pixels, so cropping does not change them,
    it only makes the computation faster.
    """
    ys, xs = np.where(mask > 0)
    y0 = max(ys.min() - pad, 0)
    x0 = max(xs.min() - pad, 0)
    y1 = min(ys.max() + pad + 1, mask.shape[0])
    x1 = min(xs.max() + pad + 1, mask.shape[1])

    return image[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def sample_objects(images_folder: str,
                   masks_folder: str,
                   extension: str,
                   n_objects: int,
                   min_area: int,
                   seed: int
                   ) -> list:
    """
    Randomly samples objects from same-named image/mask pairs.
    Objects touching the image border or smaller than min_area are skipped.
    Returns a list of (image_name, label) tuples.
    """
    rng = np.random.default_rng(seed)

    mask_files = get_files_in_folder(path_to_folder=masks_folder,
                                     extension=extension)
    image_files = set(get_files_in_folder(path_to_folder=images_folder,
                                          extension=extension))

    candidates = []
    for mask_file in mask_files:
        if mask_file not in image_files:
            continue

        mask = tifffile.imread(join(masks_folder, mask_file))

        # labels touching the border
        border_labels = np.unique(np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]))

        labels, areas = np.unique(mask, return_counts=True)
        for label, area in zip(labels, areas):
            if label == 0 or label in border_labels or area < min_area:
                continue
            candidates.append((mask_file, int(label)))

    chosen = rng.choice(len(candidates), size=min(n_objects, len(candidates)), replace=False)

    return [candidates[index] for index in sorted(chosen)]


def contour_to_mask(contour: np.ndarray,
                    shape: tuple
                    ) -> np.ndarray:
    """
    Rasterizes a stored contour (as in the df contour columns) into a filled binary mask
    """
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv.drawContours(mask, [contour.astype(np.int32)], -1, 1, thickness=cv.FILLED)

    return mask


#################################################################
# dataframe helpers
def read_df(df_path: str) -> pd.DataFrame:
    """
    Reads a pickle or csv df
    """
    if df_path.endswith('.csv'):
        return pd.read_csv(df_path)

    return pd.read_pickle(df_path)


def get_texture_columns(df: pd.DataFrame) -> list:
    """
    Returns the numeric texture columns (lbp, glcm, local and spot features)
    """
    return [column for column in df.columns
            if any(key in column for key in TEXTURE_KEYS)
            and pd.api.types.is_numeric_dtype(df[column])]


def parse_feature_name(column: str) -> tuple:
    """
    Splits a column name like 'cyto_red_glcm_contrast_d6'
    into (compartment, channel). Missing parts are returned as None.
    """
    parts = column.split('_')
    compartment = parts[0] if parts[0] in COMPARTMENTS else None
    channel = next((part for part in parts if part in CHANNELS), None)

    return compartment, channel


def get_reference_columns(df: pd.DataFrame,
                          column: str,
                          intensity_stat: str = 'median'
                          ) -> list:
    """
    Returns the size and intensity columns a texture feature should be compared against:
    the area of its compartment and the intensity statistic of the same compartment/channel
    """
    compartment, channel = parse_feature_name(column)
    prefix = f'{compartment}_' if compartment else ''

    references = [f'{prefix}area']
    if channel is not None:
        references.append(f'{prefix}{channel}_{intensity_stat}')

    return [reference for reference in references if reference in df.columns]


def rank_gaussianize(values: np.ndarray) -> np.ndarray:
    """
    Maps values to standard normal scores by rank, so skewed features and outliers
    don't dominate linear fits. NaNs stay NaN.
    """
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    valid = ~np.isnan(values)
    out[valid] = norm.ppf((rankdata(values[valid]) - 0.5) / valid.sum())

    return out


def residualize(df: pd.DataFrame,
                column: str,
                references: list
                ) -> tuple:
    """
    Regresses a (rank-gaussianized) feature on its (rank-gaussianized) references,
    with linear, squared and interaction terms.
    Returns (residuals, r2), residuals being NaN where any input is missing.
    """
    target = rank_gaussianize(df[column].values)
    predictors = [rank_gaussianize(df[reference].values) for reference in references]

    # design matrix: intercept, linear, squared and pairwise interaction terms
    terms = [np.ones(len(df))] + predictors + [predictor ** 2 for predictor in predictors]
    for i in range(len(predictors)):
        for j in range(i + 1, len(predictors)):
            terms.append(predictors[i] * predictors[j])
    design = np.column_stack(terms)

    valid = ~np.isnan(target) & ~np.isnan(design).any(axis=1)
    residuals = np.full(len(df), np.nan)
    if valid.sum() <= design.shape[1]:
        return residuals, np.nan

    beta, *_ = np.linalg.lstsq(design[valid], target[valid], rcond=None)
    residuals[valid] = target[valid] - design[valid] @ beta
    r2 = 1 - residuals[valid].var() / target[valid].var()

    return residuals, float(r2)

######################################################################
# end of current module
