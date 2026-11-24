# This module converts pseudocolored fluorescence imgs (e.g. Incucyte "as displayed"
# exports) into single channel grayscale imgs.
# The microscope saves each fluorescence channel as an rgb img colored by a lookup
# table: the stain intensity lives in one channel (red for the cytoplasm marker,
# blue for dapi) and the other channels are either ~0 or a scaled copy of it
# (the dapi lut adds green at ~1/3 of the blue). So the grayscale img is just the
# dominant channel, kept with its original values.
# A luminance conversion (cv.COLOR_BGR2GRAY / cv.IMREAD_GRAYSCALE, 0.299R + 0.587G + 0.114B)
# must not be used here: it shrinks the red signal to ~30% of its range, and for dapi
# it gives more weight to the lut's green copy than to the blue signal itself.
# No rescaling or contrast stretching is done, so intensities stay comparable
# between imgs. Outputs keep names and bit depth of the inputs.
# A csv report gives, per img, the kept channel's max/mean, its saturated pixel
# fraction and the max/mean of the discarded channels, and flags imgs in which a
# discarded channel is unexpectedly strong (wrong channel, overlay or mislabeled file)
##################################################################
# imports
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

CHANNEL_INDEXES = {'red': 0, 'green': 1, 'blue': 2}


#################################################################
# channel extraction
def get_channel_index(image: np.ndarray,
                      channel: str
                      ) -> int:
    """
    Returns the index of the channel to keep (rgb order),
    in auto mode the channel with the highest total intensity
    """
    if channel == 'auto':
        channel_sums = image[..., :3].reshape(-1, 3).sum(axis=0, dtype=np.float64)
        return int(np.argmax(channel_sums))

    return CHANNEL_INDEXES[channel]


def extract_image_channel(image_path: str,
                          output_path: str,
                          channel: str,
                          flag_ratio: float
                          ) -> dict:
    """
    Saves the chosen channel of an rgb img as a single channel img,
    returning the report row of that img
    """
    # tifffile reads in rgb order (cv.imread would give bgr)
    image = tifffile.imread(image_path)

    if image.ndim == 2:
        # already grayscale, saved unchanged
        tifffile.imwrite(output_path, image)
        return {'kept_channel': 'gray',
                'kept_max': int(image.max()),
                'kept_mean': float(image.mean()),
                'kept_saturated_pct': float(np.mean(image == np.iinfo(image.dtype).max) * 100),
                'flagged': False}

    channel_index = get_channel_index(image=image, channel=channel)
    gray = np.ascontiguousarray(image[..., channel_index])
    tifffile.imwrite(output_path, gray)

    kept_max = int(gray.max())
    row = {'kept_channel': list(CHANNEL_INDEXES)[channel_index],
           'kept_max': kept_max,
           'kept_mean': float(gray.mean()),
           'kept_saturated_pct': float(np.mean(gray == np.iinfo(gray.dtype).max) * 100),
           'flagged': False}
    for name, index in CHANNEL_INDEXES.items():
        if index == channel_index:
            continue
        discarded = image[..., index]
        row[f'{name}_max'] = int(discarded.max())
        row[f'{name}_mean'] = float(discarded.mean())
        # a discarded channel close to the kept one means it's not just lut/bleed
        if kept_max > 0 and discarded.mean() > flag_ratio * gray.mean():
            row['flagged'] = True

    return row


def extract_dir_channels(input_folder: str,
                         output_folder: str,
                         extension: str,
                         channel: str,
                         flag_ratio: float
                         ) -> None:
    """
    Extracts the chosen channel of all imgs in input folder,
    saving them and a csv report in the output folder
    """
    makedirs(output_folder, exist_ok=True)
    image_files = get_files_in_folder(path_to_folder=input_folder, extension=extension)
    total = len(image_files)

    rows = []
    for index, image_file in enumerate(image_files, start=1):
        print_progress_message(base_string='extracting channel of img #INDEX# of #TOTAL#',
                               index=index,
                               total=total)
        row = extract_image_channel(image_path=join(input_folder, image_file),
                                    output_path=join(output_folder, image_file),
                                    channel=channel,
                                    flag_ratio=flag_ratio)
        rows.append({'image_name': image_file, **row})

    report = pd.DataFrame(rows)
    report_path = join(output_folder, 'channel_extraction_report.csv')
    report.to_csv(report_path, index=False)

    print(f'\nkept channel counts: {report["kept_channel"].value_counts().to_dict()}')
    print(f'imgs with saturated pixels: {(report["kept_saturated_pct"] > 0).sum()} of {total}')
    flagged = report[report['flagged']]['image_name'].tolist()
    if flagged:
        print(f'{len(flagged)} imgs flagged (discarded channel mean > {flag_ratio} x kept mean): {flagged}')
    print(f'report saved to {report_path}')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'converts pseudocolored rgb fluorescence imgs into grayscale by keeping the stain channel'
    parser = ArgumentParser(description=description)
    parser.add_argument('-i', '--input-folder',
                        dest='input_folder',
                        required=True,
                        help='defines path to folder containing rgb fluorescence imgs')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to folder which will contain grayscale imgs and the report')
    parser.add_argument('-c', '--channel',
                        dest='channel',
                        required=False,
                        default='auto',
                        choices=['red', 'green', 'blue', 'auto'],
                        help='channel to keep (red for cytoplasm, blue for dapi), '
                             'auto keeps the channel with the highest total intensity')
    parser.add_argument('-x', '--images-extension',
                        dest='images_extension',
                        required=False,
                        default='.tif',
                        help='defines extension of imgs')
    parser.add_argument('-r', '--flag-ratio',
                        dest='flag_ratio',
                        required=False,
                        type=float,
                        default=0.6,
                        help='flags imgs whose discarded channel mean is above this fraction of the kept '
                             'channel mean (the dapi lut green is ~0.33)')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    extract_dir_channels(input_folder=args_dict['input_folder'],
                         output_folder=args_dict['output_folder'],
                         extension=args_dict['images_extension'],
                         channel=args_dict['channel'],
                         flag_ratio=args_dict['flag_ratio'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
