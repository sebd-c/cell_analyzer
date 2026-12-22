# This module cuts one crop per cell for image based clustering / embedding,
# from the contours stored in a segmentation df (output of generate_segmentation_df),
# so every crop is linked to its row of features by the same cell_id
# (experiment|image_name|index, as in prepare_features).
# For each cell it saves, in separate folders and with the same file name:
#   - cyto: grayscale fluorescence crop, outside of the cell set to 0
#   - bf: rgb brightfield crop, outside of the cell set to 0
#   - mask: binary mask of the cell (255 inside)
# Crops are square windows of a FIXED size (--size, default from the 99th percentile
# of the cell extents), centered on the centroid and NOT resized, so the apparent
# size of a cell stays proportional to its real size (size is a phenotype).
# Cells larger than the window are downscaled to fit and flagged (scale < 1).
# By default each cell is rotated so its major axis is vertical, so the orientation
# of a cell in the field doesn't become a cluster (--no-align to keep it).
# A manifest csv lists every crop with its cell_id, angle, scale and whether the
# cell touches the image border (truncated cells are a classic artifact cluster)
# Unlike generate_crops, no nuclei / joined cyto-nuc df are needed
# With --fit-cell, each crop is instead the cell's own minAreaRect: a rectangle of the
# minAreaRect's sides (+1 pixel, as the rect is measured between contour pixel centers),
# centered on it and rotated by its angle (long side vertical), with no margin and no
# rescaling. Crops then have different sizes and shapes (crop_width / crop_height in
# the manifest); with --no-align the axis aligned bounding box is used instead
##################################################################
# imports
import cv2 as cv
import numpy as np
import pandas as pd
from os import makedirs
from os.path import join
from os.path import splitext
from argparse import ArgumentParser
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_progress_message
from src._execution_formatting import print_execution_parameters
from src.validation._validation_utils import read_df

#################################################################
# globals
# extra margin around the largest cell extent when the size is automatic
SIZE_MARGIN = 1.1

# pixels from the image border under which a cell is considered truncated
BORDER_DISTANCE = 2


#################################################################
# geometry helpers
def get_contour(row: pd.Series) -> np.ndarray:
    """
    Contour of a df row as an int32 (n, 1, 2) array
    """
    contour = row['contour']
    if isinstance(contour, list):
        contour = contour[0]

    return np.asarray(contour).reshape(-1, 1, 2).astype(np.int32)


def get_major_axis_angle(contour: np.ndarray) -> float:
    """
    Angle (degrees, image convention) of the contour's major axis, from the
    covariance of the contour points
    """
    points = contour.reshape(-1, 2).astype(float)
    if len(points) < 3:
        return 0.0
    covariance = np.cov((points - points.mean(axis=0)).T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, np.argmax(eigenvalues)]

    return float(np.degrees(np.arctan2(major[1], major[0])))


def get_auto_size(contours: list,
                  align: bool
                  ) -> int:
    """
    Window side: 99th percentile of the cell extents (length of the major axis
    when aligned, largest bounding box side otherwise) times SIZE_MARGIN, made even
    """
    extents = []
    for contour in contours:
        if align:
            (_, _), (width, height), _ = cv.minAreaRect(contour)
            extents.append(max(width, height))
        else:
            _, _, width, height = cv.boundingRect(contour)
            extents.append(max(width, height))
    size = int(np.ceil(np.percentile(extents, 99) * SIZE_MARGIN))

    return size + size % 2


def get_rect_long_side_angle(contour: np.ndarray) -> float:
    """
    Angle (degrees, image convention, same as get_major_axis_angle) of the
    long side of the contour's minAreaRect
    """
    box_points = cv.boxPoints(cv.minAreaRect(contour))
    first_side = box_points[1] - box_points[0]
    second_side = box_points[2] - box_points[1]
    long_side = first_side if np.hypot(*first_side) >= np.hypot(*second_side) else second_side

    return float(np.degrees(np.arctan2(long_side[1], long_side[0])))


def get_fit_window(contour: np.ndarray,
                   align: bool
                   ) -> tuple:
    """
    Window of a single cell for --fit-cell: (center, angle, crop_width, crop_height).
    Aligned: the minAreaRect, rotated so its long side is vertical (crop_height = long
    side, crop_width = short side). Not aligned: the axis aligned bounding box.
    Center is in pixel center coordinates (same as the contour points)
    """
    if align:
        (center_x, center_y), (width, height), _ = cv.minAreaRect(contour)
        angle = get_rect_long_side_angle(contour) + 90
        # the rect is measured between contour pixel centers: the drawn cell is 1 pixel larger
        crop_width = int(np.ceil(min(width, height))) + 1
        crop_height = int(np.ceil(max(width, height))) + 1
    else:
        x, y, crop_width, crop_height = cv.boundingRect(contour)
        center_x, center_y = x + (crop_width - 1) / 2, y + (crop_height - 1) / 2
        angle = 0.0

    return (float(center_x), float(center_y)), angle, crop_width, crop_height


def crop_cell_rect(image: np.ndarray,
                   mask: np.ndarray,
                   center: tuple,
                   angle: float,
                   crop_width: int,
                   crop_height: int
                   ) -> tuple:
    """
    Rotates around the center (pixel center coordinates) and cuts the
    crop_width x crop_height window centered on it (no rescaling), returning the
    window of the image and of the mask
    """
    matrix = cv.getRotationMatrix2D(center, angle, 1.0)
    # the center of an n pixel window is at (n - 1) / 2 in pixel center coordinates
    matrix[0, 2] += (crop_width - 1) / 2 - center[0]
    matrix[1, 2] += (crop_height - 1) / 2 - center[1]
    window = cv.warpAffine(image, matrix, (crop_width, crop_height), flags=cv.INTER_LINEAR,
                           borderMode=cv.BORDER_CONSTANT, borderValue=0)
    window_mask = cv.warpAffine(mask, matrix, (crop_width, crop_height), flags=cv.INTER_NEAREST,
                                borderMode=cv.BORDER_CONSTANT, borderValue=0)

    return window, window_mask


#################################################################
# cropping
def crop_cell(image: np.ndarray,
              mask: np.ndarray,
              center: tuple,
              angle: float,
              size: int,
              extent: float
              ) -> tuple:
    """
    Rotates (by angle, so the major axis becomes vertical) and scales (if the
    cell is larger than the window) around the center, returning the size x size
    window of the image and of the mask, and the scale used
    """
    scale = min(1.0, size / (extent * SIZE_MARGIN)) if extent > 0 else 1.0
    matrix = cv.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += size / 2 - center[0]
    matrix[1, 2] += size / 2 - center[1]
    window = cv.warpAffine(image, matrix, (size, size), flags=cv.INTER_LINEAR,
                           borderMode=cv.BORDER_CONSTANT, borderValue=0)
    window_mask = cv.warpAffine(mask, matrix, (size, size), flags=cv.INTER_NEAREST,
                                borderMode=cv.BORDER_CONSTANT, borderValue=0)

    return window, window_mask, scale


def make_cell_crops(df_path: str,
                    cyto_folder: str,
                    bf_folder: str,
                    experiment: str,
                    size: int | None,
                    align: bool,
                    output_folder: str,
                    fit_cell: bool = False
                    ) -> None:
    """
    Cuts the crops of all cells of a df, saving them and the manifest
    """
    folders = {name: join(output_folder, name) for name in ('cyto', 'bf', 'mask')}
    for folder in folders.values():
        makedirs(folder, exist_ok=True)

    df = read_df(df_path)
    contours = [get_contour(row) for _, row in df.iterrows()]
    size = size or get_auto_size(contours, align)
    print(f'{len(df)} cells, window size {size} px')
    if fit_cell:
        print('--fit-cell: each crop is its own cell minAreaRect instead')

    rows = []
    image_names = df['image_name'].unique()
    for image_number, image_name in enumerate(image_names, 1):
        print_progress_message(base_string='cropping cells of img #INDEX# of #TOTAL#',
                               index=image_number,
                               total=len(image_names))
        cyto_image = cv.imread(join(cyto_folder, image_name), -1)
        bf_image = cv.imread(join(bf_folder, image_name), -1)
        if cyto_image is None or bf_image is None:
            print(f'\nmissing cyto/bf img for {image_name}, skipping')
            continue
        if cyto_image.ndim == 3:
            cyto_image = cv.cvtColor(cyto_image, cv.COLOR_BGR2GRAY)
        img_h, img_w = cyto_image.shape

        for row_index in np.flatnonzero((df['image_name'] == image_name).to_numpy()):
            row = df.iloc[row_index]
            contour = contours[row_index]
            object_id = int(row['index']) if 'index' in df.columns else int(row_index)

            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv.drawContours(mask, [contour], -1, 255, cv.FILLED)
            moments = cv.moments(contour)
            if moments['m00'] == 0:
                continue
            center = (moments['m10'] / moments['m00'], moments['m01'] / moments['m00'])

            # rotating by (angle - 90) puts the major axis vertical
            angle = get_major_axis_angle(contour) + 90 if align else 0.0
            (_, _), (width, height), _ = cv.minAreaRect(contour)
            x, y, w, h = cv.boundingRect(contour)
            extent = max(width, height) if align else max(w, h)

            # fit mode: window of the cell's own minAreaRect (window_size = its long side)
            if fit_cell:
                center, angle, crop_width, crop_height = get_fit_window(contour, align)
                size = max(crop_width, crop_height)

            # fit mode: the minAreaRect window itself, no rescaling
            if fit_cell:
                cyto_crop, mask_crop = crop_cell_rect(cyto_image, mask, center, angle, crop_width, crop_height)
                bf_crop, _ = crop_cell_rect(bf_image, mask, center, angle, crop_width, crop_height)
                scale = 1.0
            else:
                cyto_crop, mask_crop, scale = crop_cell(cyto_image, mask, center, angle, size, extent)
                bf_crop, _, _ = crop_cell(bf_image, mask, center, angle, size, extent)
            cyto_crop[mask_crop == 0] = 0
            bf_crop[mask_crop == 0] = 0

            crop_name = f'{experiment}__{splitext(image_name)[0]}__{object_id:04d}.png'
            cv.imwrite(join(folders['cyto'], crop_name), cyto_crop)
            cv.imwrite(join(folders['bf'], crop_name), bf_crop)
            cv.imwrite(join(folders['mask'], crop_name), mask_crop)

            rows.append({'cell_id': f'{experiment}|{image_name}|{object_id}',
                         'experiment': experiment,
                         'image_name': image_name,
                         'index': object_id,
                         'crop_name': crop_name,
                         'crop_folder': output_folder,
                         'window_size': size,
                         'crop_mode': 'fit_cell' if fit_cell else 'fixed',
                         'crop_width': int(cyto_crop.shape[1]),
                         'crop_height': int(cyto_crop.shape[0]),
                         'angle': round(angle, 2),
                         'scale': round(scale, 4),
                         'area': float(cv.contourArea(contour)),
                         'border_distance': int(min(x, y, img_w - (x + w), img_h - (y + h))),
                         'touches_border': bool(min(x, y, img_w - (x + w), img_h - (y + h)) < BORDER_DISTANCE)})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(join(output_folder, 'crops_manifest.csv'), index=False)

    print(f'\n{len(manifest)} crops saved, {int((manifest["scale"] < 1).sum())} downscaled to fit, '
          f'{int(manifest["touches_border"].sum())} touching the img border')
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'cuts fixed size, aligned, masked crops of every cell of a segmentation df'
    parser = ArgumentParser(description=description)
    parser.add_argument('-d', '--df-path',
                        dest='df_path',
                        required=True,
                        help='path to the segmentation df (contours_df.pickle)')
    parser.add_argument('-c', '--cyto-folder',
                        dest='cyto_folder',
                        required=True,
                        help='folder with the grayscale cytoplasm imgs')
    parser.add_argument('-p', '--bf-folder',
                        dest='bf_folder',
                        required=True,
                        help='folder with the rgb brightfield imgs')
    parser.add_argument('-n', '--experiment-name',
                        dest='experiment',
                        required=True,
                        help='experiment name, used in cell_id (same as given to prepare_features)')
    parser.add_argument('-s', '--size',
                        dest='size',
                        required=False,
                        type=int,
                        default=None,
                        help='crop side in pixels (default: 99th percentile of cell extents x 1.1); '
                             'use the same size for every experiment you want to compare')
    parser.add_argument('--no-align',
                        dest='no_align',
                        action='store_true',
                        help='keeps the original orientation of the cells')
    parser.add_argument('--fit-cell',
                        dest='fit_cell',
                        action='store_true',
                        help='crops each cell by its own minAreaRect (rotated so the long side is vertical, '
                             'no margin, no rescaling) instead of one fixed window')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='folder which will contain cyto/, bf/, mask/ and crops_manifest.csv')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    make_cell_crops(df_path=args_dict['df_path'],
                    cyto_folder=args_dict['cyto_folder'],
                    bf_folder=args_dict['bf_folder'],
                    experiment=args_dict['experiment'],
                    size=args_dict['size'],
                    align=not args_dict['no_align'],
                    output_folder=args_dict['output_folder'],
                    fit_cell=args_dict['fit_cell'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
