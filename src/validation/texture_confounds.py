# This module checks how much of each texture feature is explained by
# object size (area) and brightness (intensity of the same compartment/channel).
# A texture feature that is almost fully predicted by them adds no texture information.
# For each texture feature it reports:
#   - spearman with area and with the intensity statistic
#   - r2 of a flexible fit (linear, squared and interaction terms, on rank-gaussianized values)
#   - unique fraction = 1 - r2, the part of the feature not explained by size/brightness
# It can also save the residualized texture features (the part not explained),
# which can be used by the montage script to look at texture beyond size/brightness
##################################################################
# imports
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os import makedirs
from os.path import join
from argparse import ArgumentParser
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.validation._validation_utils import read_df
from src.validation._validation_utils import get_texture_columns
from src.validation._validation_utils import get_reference_columns
from src.validation._validation_utils import residualize


#################################################################
# analysis
def get_family(column: str) -> str:
    """
    Returns the texture family of a column
    """
    for family in ('lbp', 'glcm', 'local', 'spot'):
        if f'_{family}_' in column:
            return family

    return 'other'


def run_confounds(df_path: str,
                  intensity_stat: str,
                  save_residuals: bool,
                  output_folder: str
                  ) -> None:
    """
    Computes the size/brightness dependence of every texture feature and saves the reports
    """
    makedirs(output_folder, exist_ok=True)

    df = read_df(df_path)
    texture_columns = get_texture_columns(df)
    print(f'\n{len(texture_columns)} texture columns found')

    rows = []
    residuals_dict = {}
    for column in texture_columns:
        references = get_reference_columns(df, column, intensity_stat)
        if not references:
            continue

        area_column = next((reference for reference in references if reference.endswith('area')), None)
        intensity_column = next((reference for reference in references if not reference.endswith('area')), None)

        residuals, r2 = residualize(df, column, references)
        residuals_dict[f'{column}_resid'] = residuals

        rows.append({'feature': column,
                     'family': get_family(column),
                     'area_column': area_column,
                     'intensity_column': intensity_column,
                     'spearman_area': df[column].corr(df[area_column], method='spearman') if area_column else np.nan,
                     'spearman_intensity': (df[column].corr(df[intensity_column], method='spearman')
                                            if intensity_column else np.nan),
                     'r2_size_brightness': r2,
                     'unique_fraction': 1 - r2 if not np.isnan(r2) else np.nan})

    report_df = pd.DataFrame(rows).sort_values('unique_fraction')
    report_df.to_csv(join(output_folder, 'texture_confounds.csv'), index=False)

    if save_residuals:
        residuals_df = pd.DataFrame(residuals_dict, index=df.index)
        keep_columns = [column for column in df.columns if column.endswith(('image_name', '_index'))]
        residuals_df = pd.concat([df[keep_columns], residuals_df], axis=1)
        residuals_df.to_pickle(join(output_folder, 'texture_residuals.pickle'))

    plot_confounds(report_df, output_folder)

    # console digest
    print('\nmedian unique fraction per family (1 = nothing explained by size/brightness):')
    print(report_df.groupby('family')['unique_fraction'].median().round(3).to_string())
    print('\nfeatures most explained by size/brightness:')
    print(report_df.head(15)[['feature', 'spearman_area', 'spearman_intensity', 'unique_fraction']]
          .round(3).to_string(index=False))

    print(f'\noutput saved to {output_folder}')
    print('analysis complete!')


def plot_confounds(report_df: pd.DataFrame,
                   output_folder: str
                   ) -> None:
    """
    Scatter of spearman with area vs with intensity (one dot per feature, colored by family),
    and the distribution of unique fractions per family
    """
    families = sorted(report_df['family'].unique())
    colors = dict(zip(families, plt.get_cmap('tab10').colors))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for family in families:
        family_df = report_df[report_df['family'] == family]
        axes[0].scatter(family_df['spearman_area'], family_df['spearman_intensity'],
                        s=12, alpha=0.7, color=colors[family], label=family)
    axes[0].axhline(0, color='grey', lw=0.5)
    axes[0].axvline(0, color='grey', lw=0.5)
    axes[0].set_xlim(-1, 1)
    axes[0].set_ylim(-1, 1)
    axes[0].set_xlabel('spearman with area')
    axes[0].set_ylabel('spearman with intensity')
    axes[0].legend(fontsize=8)

    data = [report_df.loc[report_df['family'] == family, 'unique_fraction'].dropna() for family in families]
    axes[1].boxplot(data, tick_labels=families)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel('unique fraction (1 - r2)')
    axes[1].set_title('texture not explained by size/brightness')

    fig.tight_layout()
    fig.savefig(join(output_folder, 'texture_confounds.png'), dpi=150)
    plt.close(fig)


######################################################################
# argument parsing related functions


def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    description = 'checks how much texture features are explained by object size and brightness'

    parser = ArgumentParser(description=description)

    parser.add_argument('-i', '--input-df',
                        dest='input_df',
                        required=True,
                        help='defines path to features df (.pickle or .csv)')

    parser.add_argument('-s', '--intensity-stat',
                        dest='intensity_stat',
                        required=False,
                        default='median',
                        help='defines intensity statistic used as brightness reference (median, mean)')

    parser.add_argument('-r', '--save-residuals',
                        dest='save_residuals',
                        action='store_true',
                        help='saves a df with the texture features residualized on size/brightness')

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

    run_confounds(df_path=args_dict['input_df'],
                  intensity_stat=args_dict['intensity_stat'],
                  save_residuals=args_dict['save_residuals'],
                  output_folder=args_dict['output_folder'])


######################################################################
# running main function


if __name__ == '__main__':
    main()

######################################################################
# end of current module
