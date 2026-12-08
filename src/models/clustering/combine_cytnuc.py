# This module makes ONE row per cell with the cytoplasm AND nuclear features, to cluster
# cells on both compartments together (input of prepare_features).
# Input: the cytoplasm contours_df (generate_segmentation_df) and the cytnuc df of
# generate_cytnuc_df (one row per nucleus, linked to its parent cytoplasm; cyto_ and nuc_
# prefixed columns)
# Per cell:
#   - cytoplasm features, prefixed cyto_ (image_name, index, cx_coords, cy_coords and
#     contour stay unprefixed, so the cell_id matches the cytoplasm crops and tables)
#   - features of the cell's LARGEST nucleus, prefixed nuc_ (most cells have one nucleus;
#     averaging nuclei of a multinucleated cell would describe no real nucleus)
#   - nuclei_count, nuc_total_area, nc_area_ratio (total nuclear / cytoplasm area) and
#     nuc_offset (distance between the nucleus and cell centroids / sqrt(cytoplasm area))
# Cells without a linked nucleus have no nuclear features: they are dropped by default
# (counted in the output) or kept with --keep-anucleate (nuclear features NaN)
# Output: cell_table.pickle (-o)
##################################################################
# imports
import numpy as np
import pandas as pd
from os import makedirs
from os.path import dirname
from argparse import ArgumentParser
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters

#################################################################
# globals
KEY_COLUMNS = ['image_name', 'index', 'cx_coords', 'cy_coords', 'contour']


#################################################################
# combining
def get_numeric_columns(df: pd.DataFrame,
                        prefix: str
                        ) -> list:
    """
    Numeric feature columns of one compartment in the cytnuc df (no ids / positions)
    """
    return [column for column in df.select_dtypes('number').columns
            if column.startswith(prefix) and not column.endswith(('_index', '_cx_coords', '_cy_coords'))]


def combine_cytnuc(cyto_df: pd.DataFrame,
                   cytnuc_df: pd.DataFrame,
                   keep_anucleate: bool
                   ) -> pd.DataFrame:
    """
    One row per cytoplasm with its features, its largest nucleus' features and
    nucleus / cytoplasm relations
    """
    cells = cyto_df.copy()
    feature_columns = [column for column in cells.columns if column not in KEY_COLUMNS]
    cells = cells.rename(columns={column: f'cyto_{column}' for column in feature_columns})
    cells = cells[[column for column in cells.columns
                   if column in KEY_COLUMNS or pd.api.types.is_numeric_dtype(cells[column])]]

    nuclei = cytnuc_df.rename(columns={'cyto_image_name': 'image_name', 'cyto_index': 'index'})
    nuclei['index'] = nuclei['index'].astype(int)
    nuc_columns = get_numeric_columns(nuclei, 'nuc_')
    per_cell = nuclei.groupby(['image_name', 'index'])
    relations = pd.DataFrame({'nuclei_count': per_cell.size(),
                              'nuc_total_area': per_cell['nuc_area'].sum()})
    largest = nuclei.loc[per_cell['nuc_area'].idxmax(),
                         ['image_name', 'index', 'nuc_cx_coords', 'nuc_cy_coords'] + nuc_columns]
    largest = largest.merge(relations.reset_index(), on=['image_name', 'index'])

    cells['index'] = cells['index'].astype(int)
    combined = cells.merge(largest, on=['image_name', 'index'], how='left')
    combined['nuclei_count'] = combined['nuclei_count'].fillna(0).astype(int)
    combined['nc_area_ratio'] = combined['nuc_total_area'] / combined['cyto_area']
    combined['nuc_offset'] = (np.hypot(combined['nuc_cx_coords'] - combined['cx_coords'],
                                       combined['nuc_cy_coords'] - combined['cy_coords'])
                              / np.sqrt(combined['cyto_area']))
    combined = combined.drop(columns=['nuc_cx_coords', 'nuc_cy_coords'])

    anucleate = combined['nuclei_count'] == 0
    print(f'{len(combined)} cells: {(~anucleate).sum()} with nucleus '
          f'({(combined["nuclei_count"] > 1).sum()} multinucleated), {anucleate.sum()} without')
    unlinked = len(nuclei) - combined['nuclei_count'].sum()
    if unlinked:
        print(f'warning: {unlinked} linked nuclei point to cells missing from the cytoplasm df')
    if not keep_anucleate:
        combined = combined[~anucleate]

    return combined.reset_index(drop=True)


#################################################################
# main pipeline
def make_cell_table(cyto_path: str,
                    cytnuc_path: str,
                    output_path: str,
                    keep_anucleate: bool
                    ) -> None:
    """
    Reads both dfs, combines them and saves the cell table
    """
    combined = combine_cytnuc(pd.read_pickle(cyto_path), pd.read_pickle(cytnuc_path), keep_anucleate)
    makedirs(dirname(output_path) or '.', exist_ok=True)
    combined.to_pickle(output_path)
    print(f'{len(combined)} cells x {combined.shape[1]} columns saved to {output_path}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'one row per cell with cytoplasm and nuclear features (for clustering both together)'
    parser = ArgumentParser(description=description)
    parser.add_argument('-c', '--cyto-df', dest='cyto_df', required=True,
                        help='contours_df.pickle of the cytoplasm (generate_segmentation_df output)')
    parser.add_argument('-n', '--cytnuc-df', dest='cytnuc_df', required=True,
                        help='contours_cytnuc.pickle (generate_cytnuc_df output)')
    parser.add_argument('-o', '--output-path', dest='output_path', required=True,
                        help='path of the output cell_table.pickle')
    parser.add_argument('--keep-anucleate', dest='keep_anucleate', action='store_true',
                        help='keep cells without a linked nucleus (nuclear features NaN)')
    args_dict = vars(parser.parse_args())

    return args_dict


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    make_cell_table(cyto_path=args_dict['cyto_df'],
                    cytnuc_path=args_dict['cytnuc_df'],
                    output_path=args_dict['output_path'],
                    keep_anucleate=args_dict['keep_anucleate'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
