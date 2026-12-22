# This module fits, for each type of feature separately, a linear discriminant analysis (LDA)
# and a logistic regression predicting the classes made from the manual labels
# (plot_label_classes: 4class and 8class, one set per label source), to see which kinds of
# feature carry the class information.
# Feature types (<compartment>_<type>):
#   - morpho: morphological features (plot_cytnuc_features.MORPHO_FEATURES)
#   - <channel>_intensity / <channel>_texture / <channel>_spots, for grayscale, red, green, blue
#   - plus all_morpho (cyto + nuc morphology), all_grayscale_texture (cyto + nuc) and all (every feature)
#   - with -f, only the given types, plus "combined" (all their features together)
# Preprocessing (unsupervised, so done once before the cross-validation): missing values
# filled with the median, log1p of heavily right-skewed non-negative features, robust
# scaling (median / IQR) inside each experiment (as prepare_features, so acquisition
# differences between experiments don't drive the fits), clipped to +-5.
# Models:
#   - LDA with shrinkage (lsqr, Ledoit-Wolf), which copes with correlated / redundant features
#   - multinomial logistic regression, L2 penalty, balanced class weights
# Evaluation: 5-fold cross-validation grouped by image (cells of one image never in both
# training and testing, as they aren't independent); balanced accuracy (mean recall per
# class; chance = 1 / number of classes) and macro F1, from the out-of-fold predictions.
# One row per cytoplasm (its first nucleus); rows with a -1 label are dropped.
# Caution: size and starriness are judged from the cytoplasm's shape, and x-gal from the
# brightfield colour, so feature types measuring those are expected to score high.
# Input: the cytnuc df, the label csvs (as in plot_label_classes) and source_map.csv
# (image_name -> source_experiment)
# Outputs (in -o): lda_summary.csv, logreg_summary.csv and summary.png (balanced accuracy for every
# target x feature type); per <source>/<scheme>/<feature type>/: confusion matrices of both
# models (out-of-fold), lda_scores.png (LD1 x LD2 of the LDA fitted on all cells),
# top_features.png, lda_coefficients.csv (LDA coefficients) and logreg_coefficients.csv
# (logistic regression coefficients), one row per class x feature,
# lda_coefficients.png and logreg_coefficients.png (signed coefficients, features x classes)
##################################################################
# imports
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from src._execution_formatting import enter_to_continue
from src._execution_formatting import print_execution_parameters
from src.plotters import plot_cytnuc_features as pcf
from src.plotters.plot_label_classes import SCHEMES
from src.plotters.plot_label_classes import register_classes
from src.plotters.plot_label_classes import get_source_name
from src.plotters.plot_label_classes import read_labels
from src.plotters.plot_label_classes import get_classes

#################################################################
# globals
NOT_FEATURES = ('_index', '_cx_coords', '_cy_coords')
CHANNELS = ('grayscale', 'red', 'green', 'blue')
SKEW_THRESHOLD = 1.0
N_FOLDS = 5
TOP_FEATURES = 15
COEFFICIENT_TOP_N = 40
RANDOM_STATE = 42
MODELS = ('lda', 'logreg')


#################################################################
# data
def get_feature_type(feature: str) -> str:
    """
    cyto_solidity -> cyto_morpho, nuc_red_glcm_ASM_d3 -> nuc_red_texture...
    """
    compartment, name = feature.split('_', 1)
    if name in pcf.MORPHO_FEATURES:
        return f'{compartment}_morpho'
    channel, channel_feature = name.split('_', 1) if '_' in name else (name, '')
    if channel not in CHANNELS:
        return f'{compartment}_other'
    if channel_feature in pcf.INTENSITY_FEATURES:
        return f'{compartment}_{channel}_intensity'
    if channel_feature.startswith(pcf.TEXTURE_MARKERS):
        return f'{compartment}_{channel}_texture'
    if channel_feature.startswith(pcf.SPOT_MARKER):
        return f'{compartment}_{channel}_spots'

    return f'{compartment}_other'


MARKERS = ('xgal', 'size', 'starry', 'morpho')


def load_data(input_df_path: str,
              label_paths: list,
              source_map_path: str,
              markers: bool = False
              ) -> tuple:
    """
    One row per cytoplasm with a class in every source x scheme;
    returns (df, [class columns]).
    With markers, the binary markers (xgal, size, starry, morpho) of every source are
    targets too (<source>__<marker>, values 0 / 1), listed after the schemes.
    """
    df = pd.read_pickle(input_df_path).reset_index(drop=True)
    class_columns, marker_columns = [], []
    for label_path in label_paths:
        source = get_source_name(label_path)
        labels_df = get_classes(read_labels(label_path))
        for scheme in SCHEMES:
            column = f'{source}__{scheme}'
            df[column] = labels_df[scheme]
            class_columns.append(column)
        if markers:
            valid = labels_df['4class'].notna()
            for marker in MARKERS:
                column = f'{source}__{marker}'
                df[column] = labels_df[marker].where(valid).astype('float')
                marker_columns.append(column)
    class_columns += marker_columns
    df = df.dropna(subset=class_columns).drop_duplicates(subset=pcf.CYTO_KEYS).reset_index(drop=True)
    df[marker_columns] = df[marker_columns].astype(int)
    source_map = pd.read_csv(source_map_path).set_index('image_name')['source_experiment']
    df['experiment'] = df['cyto_image_name'].map(source_map)
    if df['experiment'].isna().any():
        raise ValueError(f'images missing from {source_map_path}: '
                         f'{sorted(df.loc[df["experiment"].isna(), "cyto_image_name"].unique())}')

    return df, class_columns


def get_feature_types(df: pd.DataFrame) -> dict:
    """
    {feature type: [features]}, types with at least 2 features, plus all_morpho, all_grayscale_texture and all
    """
    features = [column for column in df.select_dtypes('number').columns
                if column.startswith(('cyto_', 'nuc_')) and not column.endswith(NOT_FEATURES)
                and df[column].isna().mean() <= 0.2 and df[column].nunique() > 1]
    types = {}
    for feature in features:
        types.setdefault(get_feature_type(feature), []).append(feature)
    types = {name: columns for name, columns in sorted(types.items()) if len(columns) >= 2}
    types['all_morpho'] = types.get('cyto_morpho', []) + types.get('nuc_morpho', [])
    types['all_grayscale_texture'] = types.get('cyto_grayscale_texture', []) + types.get('nuc_grayscale_texture', [])
    types['all'] = features

    return types


def preprocess(df: pd.DataFrame,
               features: list
               ) -> pd.DataFrame:
    """
    Median fill, log1p of skewed non-negative features, robust scaling per experiment, clip
    """
    values = df[features].astype(float)
    values = values.fillna(values.median())
    skewed = [column for column in features
              if values[column].min() >= 0 and values[column].skew() > SKEW_THRESHOLD]
    values[skewed] = np.log1p(values[skewed])
    scaled = []
    for _, group in values.groupby(df['experiment']):
        iqr = (group.quantile(0.75) - group.quantile(0.25)).replace(0, np.nan)
        # features constant inside an experiment's quartiles: scaled by their std instead
        iqr = iqr.fillna(group.std()).replace(0, 1)
        scaled.append((group - group.median()) / iqr)

    return pd.concat(scaled).loc[values.index].clip(-5, 5)


#################################################################
# models
def get_models() -> dict:
    """
    {name: model}
    """
    return {'lda': LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'),
            'logreg': LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000)}


def get_coefficients(models: dict,
                     features: list
                     ) -> pd.DataFrame:
    """
    Long df (model, class, feature, coefficient) of the models fitted on all cells
    (features are on the same scale, so coefficients are comparable within a model)
    """
    rows = []
    for name, model in models.items():
        coefficients = pd.DataFrame(model.coef_, index=model.classes_, columns=features)
        if len(model.classes_) == 2 and len(coefficients) == 1:
            coefficients.index = [model.classes_[1]]
        rows.append(coefficients.stack().rename('coefficient').rename_axis(['class', 'feature'])
                    .reset_index().assign(model=name))

    return pd.concat(rows, ignore_index=True)


#################################################################
# plots
def plot_confusion(classes: pd.Series,
                   predicted: dict,
                   order: list,
                   title: str,
                   output_path: str
                   ) -> None:
    """
    Out-of-fold confusion matrices (rows = true class, normalized to 1), one per model
    """
    fig, axes = plt.subplots(1, len(predicted), figsize=(6.5 * len(predicted), 0.5 * len(order) + 3))
    for ax, (name, model_predicted) in zip(axes, predicted.items()):
        matrix = confusion_matrix(classes, model_predicted, labels=order, normalize='true')
        sns.heatmap(pd.DataFrame(matrix, index=order, columns=order), annot=True, fmt='.2f', cmap='Blues',
                    vmin=0, vmax=1, cbar=False, ax=ax, annot_kws={'size': 7})
        accuracy = balanced_accuracy_score(classes, model_predicted)
        ax.set_title(f'{name} (balanced accuracy {accuracy:.2f})')
        ax.set_xlabel('predicted')
        ax.set_ylabel('true')
        ax.tick_params(axis='x', rotation=35)
        for label in ax.get_xticklabels():
            label.set_ha('right')
    fig.suptitle(title)
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_lda_scores(scores: np.ndarray,
                    classes: pd.Series,
                    order: list,
                    explained: np.ndarray,
                    title: str,
                    output_path: str
                    ) -> None:
    """
    LD1 x LD2 (or LD1 histogram when there is only one discriminant)
    """
    palette = pcf.get_group_palette(order)
    fig, ax = plt.subplots(figsize=(7, 6))
    if scores.shape[1] == 1:
        for name in order:
            ax.hist(scores[(classes == name).to_numpy(), 0], bins=30, alpha=0.5, color=palette[name], label=name)
        ax.set_xlabel(f'LD1 ({explained[0]:.0%})')
    else:
        for name in order:
            mask = (classes == name).to_numpy()
            ax.scatter(scores[mask, 0], scores[mask, 1], s=8, alpha=0.6, color=palette[name],
                       label=f'{name} (n={mask.sum()})')
        ax.set_xlabel(f'LD1 ({explained[0]:.0%})')
        ax.set_ylabel(f'LD2 ({explained[1]:.0%})')
    ax.legend(fontsize=7, markerscale=2, frameon=False)
    ax.set_title(title, fontsize=9)
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_top_features(coefficients: pd.DataFrame,
                      title: str,
                      output_path: str
                      ) -> None:
    """
    Features with the largest mean |coefficient| over classes, one panel per model
    """
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7 * len(MODELS), 0.3 * TOP_FEATURES + 2))
    for ax, name in zip(axes, MODELS):
        importance = (coefficients[coefficients['model'] == name].groupby('feature')['coefficient']
                      .apply(lambda values: values.abs().mean()).nlargest(TOP_FEATURES))
        ax.barh(importance.index[::-1], importance.to_numpy()[::-1], color='#4c72b0')
        ax.set_title(f'{name}: mean |coefficient| over classes')
        ax.tick_params(axis='y', labelsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


def plot_model_coefficients(coefficients: pd.DataFrame,
                            model: str,
                            order: list,
                            title: str,
                            output_path: str
                            ) -> None:
    """
    Signed coefficients of one model, features x classes (the most important
    COEFFICIENT_TOP_N features), with the importance (norm over classes).
    LDA coefficients (linear terms of the log-posterior of each class) are centred over the
    classes of each feature, as the multinomial logistic regression's are, so both read the
    same way: positive = raises the odds of that class vs the others.
    """
    # imported here: lasso_selection imports this module
    from src.models.df_based.lasso_selection import plot_multiclass_coefficients
    table = coefficients[coefficients['model'] == model].copy()
    if model == 'lda':
        table['coefficient'] -= table.groupby('feature')['coefficient'].transform('mean')
    n_features = table['feature'].nunique()
    shown = 'all features' if n_features <= COEFFICIENT_TOP_N else f'top {COEFFICIENT_TOP_N} of {n_features} features'
    name = {'lda': 'LDA coefficients (centred over classes)', 'logreg': 'logistic regression coefficients'}[model]
    plot_multiclass_coefficients(table, order, title, output_path, top_n=COEFFICIENT_TOP_N,
                                 subtitle=f'{name} ({shown}; log-odds per IQR; '
                                          f'positive = raises the odds of that class vs the others)')


def plot_summary(summary: pd.DataFrame,
                 output_path: str
                 ) -> None:
    """
    Heatmaps of balanced accuracy (feature type x target), one per model, with chance per target
    """
    targets = list(dict.fromkeys(summary['target']))
    types = list(dict.fromkeys(summary['feature_type']))
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.5 * len(MODELS), 0.33 * len(types) + 2.5))
    for ax, name in zip(axes, MODELS):
        table = (summary[summary['model'] == name].pivot(index='feature_type', columns='target',
                                                         values='balanced_accuracy')
                 .reindex(index=types, columns=targets))
        chance = summary.drop_duplicates('target').set_index('target')['chance'].reindex(targets)
        table.columns = [f'{target.replace("__", " ")}\n(chance {chance[target]:.2f})' for target in targets]
        sns.heatmap(table, annot=True, fmt='.2f', cmap='viridis', vmin=0, vmax=1, ax=ax,
                    annot_kws={'size': 7}, cbar=name == MODELS[-1])
        ax.set_title(f'{name}: balanced accuracy (image-grouped CV)')
        ax.set_ylabel('')
        ax.tick_params(axis='x', labelsize=7)
    fig.tight_layout()
    pcf.save_fig(fig, os.path.dirname(output_path), os.path.basename(output_path), 'png')


#################################################################
# main pipeline
def fit_target_type(df: pd.DataFrame,
                    matrix: pd.DataFrame,
                    target: str,
                    feature_type: str,
                    output_folder: str
                    ) -> list:
    """
    Cross-validated predictions, plots and coefficients of both models for one target x feature type
    """
    register_classes()
    os.makedirs(output_folder, exist_ok=True)
    classes = df[target]
    order = pcf.get_group_order(df, target)
    groups = df['cyto_image_name']
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    title = f'{target.replace("__", " | ")} | {feature_type} ({matrix.shape[1]} features)'

    predicted, rows = {}, []
    for name, model in get_models().items():
        predicted[name] = cross_val_predict(model, matrix, classes, groups=groups, cv=cv)
        rows.append({'target': target, 'feature_type': feature_type, 'model': name,
                     'n_features': matrix.shape[1], 'n_cells': len(df), 'n_classes': classes.nunique(),
                     'balanced_accuracy': balanced_accuracy_score(classes, predicted[name]),
                     'macro_f1': f1_score(classes, predicted[name], average='macro'),
                     'chance': 1 / classes.nunique()})
    plot_confusion(classes, predicted, order, title, join(output_folder, 'confusion_matrices'))

    fitted = {name: model.fit(matrix, classes) for name, model in get_models().items()}
    lda = fitted['lda']
    # lsqr LDA has no transform: projecting on the eigen solution, only for the plot
    eigen = LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto').fit(matrix, classes)
    plot_lda_scores(eigen.transform(matrix)[:, :2], classes, order, eigen.explained_variance_ratio_, title,
                    join(output_folder, 'lda_scores'))
    coefficients = get_coefficients({'lda': lda, 'logreg': fitted['logreg']}, list(matrix.columns))
    for name in MODELS:
        coefficients[coefficients['model'] == name].to_csv(join(output_folder, f'{name}_coefficients.csv'),
                                                           index=False)
    plot_top_features(coefficients, title, join(output_folder, 'top_features'))
    for name in MODELS:
        plot_model_coefficients(coefficients, name, order, title, join(output_folder, f'{name}_coefficients'))

    return rows


def run(input_df_path: str,
        label_paths: list,
        source_map_path: str,
        output_folder: str,
        workers: int,
        selected_types: list = None
        ) -> None:
    """
    Fits every target x feature type (in parallel) and summarizes.
    selected_types: only these feature types, plus 'combined' (all their features together)
    """
    register_classes()
    os.makedirs(output_folder, exist_ok=True)
    df, class_columns = load_data(input_df_path, label_paths, source_map_path)
    feature_types = get_feature_types(df)
    if selected_types:
        unknown = [name for name in selected_types if name not in feature_types]
        if unknown:
            raise ValueError(f'unknown feature types {unknown}; available: {list(feature_types)}')
        combined = list(dict.fromkeys(feature for name in selected_types for feature in feature_types[name]))
        feature_types = {name: feature_types[name] for name in selected_types}
        feature_types['combined'] = combined
    print(f'{len(df)} cytoplasms, {len(feature_types)} feature types:')
    print('  ' + ', '.join(f'{name} ({len(columns)})' for name, columns in feature_types.items()))
    matrices = {name: preprocess(df, columns) for name, columns in feature_types.items()}

    jobs = [(df, matrices[feature_type], target, feature_type,
             join(output_folder, *target.split('__'), feature_type))
            for target in class_columns for feature_type in feature_types]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index, future in enumerate([executor.submit(fit_target_type, *job) for job in jobs], 1):
            rows += future.result()
            print(f'\r{index}/{len(jobs)} fits', end='', flush=True)
    print()

    summary = pd.DataFrame(rows)
    for name in MODELS:
        summary[summary['model'] == name].to_csv(join(output_folder, f'{name}_summary.csv'), index=False)
    plot_summary(summary, join(output_folder, 'summary'))
    best = summary.pivot_table(index='feature_type', columns=['target', 'model'], values='balanced_accuracy')
    print(best.round(2).to_string())
    print(f'output saved to {output_folder}')
    print('analysis complete!')


######################################################################
# argument parsing related functions
def get_args_dict() -> dict:
    """
    Parses the arguments and returns a dictionary of the arguments.
    """
    parser = ArgumentParser(description='LDA and logistic regression of label classes, per type of feature')
    parser.add_argument('-i', '--input-dataframe',
                        dest='input_dataframe',
                        required=True,
                        help='defines path to input cytnuc pickle (contours_cytnuc.pickle)')
    parser.add_argument('-l', '--label-csvs',
                        dest='label_csvs',
                        required=True,
                        nargs='+',
                        help='defines paths to label csvs (to_label_contours_<source>.csv), one per label source')
    parser.add_argument('-s', '--source-map',
                        dest='source_map',
                        required=True,
                        help='defines path to source_map.csv (image_name -> source_experiment)')
    parser.add_argument('-o', '--output-folder',
                        dest='output_folder',
                        required=True,
                        help='defines path to output folder')
    parser.add_argument('-f', '--feature-types',
                        dest='feature_types',
                        required=False,
                        nargs='*',
                        default=None,
                        help='defines feature types to fit (e.g. cyto_morpho nuc_morpho); all their features '
                             'together are fitted too, as "combined". Default: every type')
    parser.add_argument('-w', '--workers',
                        dest='workers',
                        required=False,
                        type=int,
                        default=8,
                        help='defines how many fits run in parallel')

    return vars(parser.parse_args())


######################################################################
# defining main function
def main():
    """Runs main code."""
    args_dict = get_args_dict()
    print_execution_parameters(params_dict=args_dict)
    enter_to_continue()
    run(input_df_path=args_dict['input_dataframe'],
        label_paths=args_dict['label_csvs'],
        source_map_path=args_dict['source_map'],
        output_folder=args_dict['output_folder'],
        workers=args_dict['workers'],
        selected_types=args_dict['feature_types'])


######################################################################
# running main function
if __name__ == '__main__':
    main()

######################################################################
# end of current module
