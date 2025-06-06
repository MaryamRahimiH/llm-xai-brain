import pandas as pd
from pathlib import Path
import numpy as np
from tqdm.notebook import tqdm
from glob import glob
import torch
import os
import json
import logging
import re
from itertools import groupby
from numpy.random import permutation
from sklearn.metrics import pairwise_distances, r2_score
from submitit import AutoExecutor
import mne
import nibabel as nib
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.linear_model import RidgeCV, LinearRegression, Ridge
from sklearn.base import BaseEstimator, TransformerMixin

"""
This script is adapted and extended from https://github.com/charlottecaucheteux/brainscore

Original pipeline supported activation-based features for brain encoding.
We have extended the code to support multiple feature spaces:
- Activation
- Attention
- Attribution (including layer conductance)

The feature type can now be configured using the `feature_type` variable
defined near the top of this script.

Parts of the code (e.g., model loading, preprocessing, and regression)
are reused or modified from the original implementation for reproducibility.
"""


# ========= SET FEATURE TYPE =========
# One of: "activation", "attention", "attribution"
feature_type = "attribution"  # <--- CHANGE THIS before each run
# ===================================

base_dir = Path("PATH TO DATA")
root = Path("PATH TO PROJECT")
afni_dir = base_dir / "derivatives" / "afni-smooth"
afni_dir_nosmooth = base_dir / "derivatives" / "afni-nosmooth"
surf_dir = base_dir / "derivatives/freesurfer/fsaverage6/surf/"
gentle_path = base_dir/"/stimuli"/"gentle"
checked_gentle_path = base_dir / "stimuli" / "gentle_checked"
cache_dir = root / "cache"
scan_exclude_path = base_dir / "code" / "scan_exclude.json"

def get_task_df(
    task_exclude=["notthefalllongscram", "notthefallshortscram", "schema"],
    keep_milk=False,
):
    # Matching between task and subjects
    df = pd.read_csv(f'{base_dir}/participants.tsv', sep="\t")
    df = df.astype("str")
    dataset = []
    for i, row in df.iterrows():

        for task, condition, comprehension in zip(
            row.task.split(","), row.condition.split(
                ","), row.comprehension.split(",")
        ):
            if task == "milkyway" and keep_milk:
                task = task + condition
            if task in task_exclude:
                continue
            if comprehension != "n/a":
                comprehension = float(comprehension)
                if "shapes" in task:
                    comprehension /= 10
            else:
                comprehension = np.nan
            dataset.append(
                {
                    "audio_task": task,
                    "subject": row.participant_id,
                    "comprehension": comprehension,
                }
            )
    dataset = pd.DataFrame(dataset)

    # Task info
    checked_tasks = get_checked_tasks()

    # Merge
    dataset = pd.merge(dataset, checked_tasks, on="audio_task", how="inner")

    return dataset
def get_checked_tasks():
    """
    Tasks checked by hand - report onset of the paper.
    """
    if checked_gentle_path.exists():
        tasks = [
            p.parent.name
            for p in list(
                Path(checked_gentle_path).glob("*/align.csv"))]
        tasks = {k: {} for k in tasks}

        for key in tasks.keys():
            if key in [
                "milkywayoriginal",
                "milkywaysynonyms",
                "milkywayvodka",
            ]:
                tasks[key]["bold_task"] = "milkyway"
            else:
                tasks[key]["bold_task"] = key

        # Set onsets for some tasks
        for key in [
            "21styear",
            "milkywayoriginal",
            "milkywaysynonyms",
            "milkywayvodka",
            "prettymouth",
            "pieman"]:
            tasks[key]["onset"] = 0
        for key in ["piemanpni", "bronx", "black", "forgot"]:
            tasks[key]["onset"] = 8
        for key in [
            "slumlordreach",
            "shapessocial",
            "shapesphysical",
            "sherlock",
            "merlin",
            "notthefallintact",
        ]:
            tasks[key]["onset"] = 3
        for key in ["lucy"]:
            tasks[key]["onset"] = 2  # 1 in events.tsv, 2 in text
        for key in ["tunnel"]:
            tasks[key]["onset"] = 2

        checked_tasks = {k: v for k, v in tasks.items() if "onset" in v}
        checked_tasks = pd.DataFrame(checked_tasks).T.reset_index()
        checked_tasks = checked_tasks.rename(columns={"index": "audio_task"})
    else:
        create_checked_stimuli()
        checked_tasks = get_checked_tasks()
    return checked_tasks

def create_checked_stimuli():
    """Save to a new directory checked stimuli"""
    logger.info(f"Creating new checked stimuli in {checked_gentle_path}")
    tasks_with_issues = ["notthefallintact", "prettymouth", "merlin"]
    new_starts = [[25.8], [21], [29, 29.15]]
    tasks = [p.parent.name for p in list(
        Path(gentle_path).glob("*/align.csv"))]
    for task in tasks:
        save_folder = checked_gentle_path / task
        save_folder.mkdir(exist_ok=True, parents=True)
        df = pd.read_csv(f'{gentle_path}/{task}/align.csv', header=None)
        (checked_gentle_path / task).mkdir(exist_ok=True)
        df.to_csv(f'{checked_gentle_path}/{task}/align.csv', header=None, index=False)
    for task, new_vals in zip(tasks_with_issues, new_starts):
        df = pd.read_csv(f'{gentle_path}/{task}/align.csv', header=None)
        for i, val in enumerate(new_vals):
            df.iloc[i, 2] = val
            df.iloc[i, 3] = val + 0.05
        df.to_csv(f'{checked_gentle_path}/{task}/align.csv', header=None, index=False)
    return True




# Function to check if scan should be excluded
def exclude_scan(bids_fn, scan_exclude):
    """Checks whether filename should be excluded given exclusion dictionary
    """

    # Flatten input dictionary for simplicity
    exclude_list = []
    for task in scan_exclude:
        if len(scan_exclude[task].keys()) > 0:
            exclude_list.extend([r for s in
                                 list(scan_exclude[task].values())
                                 for r in s])

    # Check exclusion strings against BIDS input filename
    for exclude_fn in exclude_list:
        if exclude_fn in basename(bids_fn):
            exclude = True
            break
        else:
            exclude = False

    return exclude

"""From a model_name or path to its brain score"""

def get_brain_score(
    feature_files,
    subject="avg",
    layers=None,
    # X
    x_pca=0,
    concat_layers=False,
    # Y
    select_tasks=None,
    rois=False,
    hemi="L",
    space="fsaverage6",
    TR=1.5,
    trim_init=2,
    y_pca=0,
    # FIR
    n_delays=5,
    n_delays_start=1,
    # Model
    fit_intercept=False,
    alpha_per_target=True,
    n_folds=5,
    n_jobs=10,
    # Output
    #metric="r2",
    metric="correlate",
    average_folds=False,
):
    corr_function = get_metric(metric)
    if select_tasks is None:
        select_tasks = get_task_df().audio_task.unique()

    if subject == "avg":
        singlesub = False
        print("Using average subject")
        print("Loading BOLD ...")
        mean_bold = get_mean_bold(hemi=hemi)
        params = list(mean_bold.keys())
        print("Done")
        params = [k for k in params if k in select_tasks]
    else:
        singlesub = True
        df_task = get_task_df()
        df_task = df_task.query(
            "subject==@subject and audio_task in @select_tasks")
        assert len(df_task), f"Subject {subject} does not exists"
        params = zip(df_task.audio_task, df_task.bold_task,
                     df_task.subject, df_task.onset)

    # ---------- Build features (X) and brain (Y) ----------
    features = []
    Y = []
    for params_ in params:

        # try:
        if singlesub:
            task, bold_task, subject, onset = params_
            # Load bold responses
            gii_fname = f"{subject}_task-{bold_task}_*space-{space}_hemi-{hemi}_desc-clean.func.gii"
            subj_data = get_bold(
                gii_fname, subject, exclude=True,
                afni_dir=afni_dir_nosmooth)
            if subj_data is None:
                continue
            subj_data = subj_data[onset:, :]

        else:
            task = params_
            subj_data = mean_bold[task]
        print(f"Processing task {task}")

        if subj_data is None:
            continue

        if rois:
            subj_data = bold_to_rois(subj_data, hemi=hemi)

        # Load stimulus
        stimuli = get_stimulus(task)

        # Update
        Y.append(subj_data.copy())
        # --- Load features based on type ---
        f = Path(feature_files[task])
        assert f.is_file(), f"{f} does not exist"

        if feature_type == "activation":
            feat = torch.load(f).numpy()
        elif feature_type == "attention":
            feat = np.load(f, allow_pickle=True)
            feat = feat.reshape(feat.shape[0], -1)
        elif feature_type == "attribution":
            feat = np.load(f, allow_pickle=True)[:, 1:]  # remove word column
        else:
            raise ValueError(f"Unsupported feature_type: {feature_type}")


        # --- Handle layers ---
        if layers is None:
            if feature_type == "activation":
                layers = np.arange(len(feat))  # multi-layer
            else:
                layers = [0]  r

        # --- Convert to FIR format ---
        fir_feat = np.zeros((len(layers), len(subj_data), feat.shape[-1]))
        for k, layer in enumerate(layers):
            if feature_type == "activation":
                # Use specific layer
                fir_feat[k] = sum_between_tr(
                    feat[layer], stimuli,
                    n_TR=len(subj_data),
                    TR=TR,
                    merge_func="sum")
            else:
                # Use full feature (not layered)
                fir_feat[k] = sum_between_tr(
                    feat, stimuli,
                    n_TR=len(subj_data),
                    TR=TR,
                    merge_func="sum")
        if concat_layers:
            print("Concatenating layers")
            fir_feat = np.concatenate(list(fir_feat), axis=-1)[None]
        features.append(fir_feat)

    # Check only one task
    task_len = [len(i) for i in Y]
    if len(task_len) == 0:
        print("No task left")
        return np.array([np.nan])

    # Concatenate
    features = np.concatenate(features, axis=1)  # (nl, ntr, dim)
    Y = np.concatenate(Y, axis=0)  # (ntr, nvox)
    assert len(Y) == features.shape[1]
    print(
        f"Shapes after concatenation \t deep net: {features.shape} \t brain: {Y.shape}")

    # Brain mapping
    brain_scores = []
    for k, X in enumerate(list(features)):

        print(f"Running for layer {layers[k]}")
        #breakpoint()
        r = np.zeros((Y.shape[1], n_folds))
        valid = Y.std(0) > 0

        r[valid] = mapping(
            X,
            Y[:, valid],
            corr_function=corr_function,
            #model = LinearRegression(),
            #model = Ridge(alpha=0.01),
            model=RidgeCV(
                np.logspace(-1, 8, 10),
                fit_intercept=fit_intercept,
                alpha_per_target=alpha_per_target,
            ),
            n_folds=n_folds,
            n_jobs=n_jobs,
            average_folds=False,
            y_pca=y_pca,
            n_delays=n_delays,
            n_delays_start=n_delays_start,
            x_pca=x_pca,
            return_coef=False,
        )

        brain_scores.append(r)

    # Reorder
    brain_scores = np.stack(brain_scores)
    if average_folds:
        brain_scores = np.nanmean(brain_scores, -1)
    return brain_scores


def mapping(
    X,  # (n, 768 * n_future)
    Y,
    # Encoding
    corr_function=r2_score,
    model=RidgeCV(np.logspace(-1, 8, 10)),
    n_folds=5,
    n_jobs=10,
    average_folds=False,
    # Y
    y_pca=0,
    n_delays_start=1,
    n_delays=6,
    apply_fir=True,
    # X
    x_pca=0,
    x_pca_split=0,
    return_coef=False,
    groups=None,
):

    def clone_list(x):
        clones = []
        for k, est in x:
            clones.append((k, clone(est)))
        return clones

    cv = KFold(n_folds, shuffle=False)

    steps = []
    if x_pca:
        pca_steps = [("pca_scaler", StandardScaler()), ("pca", PCA(x_pca))]
        steps.append(("pca", Pipeline(clone_list(pca_steps))))

    if x_pca_split:
        assert (groups is not None) and len(groups)
        pca_steps = [
            ("pca_scaler", StandardScaler()),
            ("pca", PCA(x_pca_split))]
        steps.append(
            (
                "pca",
                ColumnTransformer(
                    [
                        (
                            "present",
                            Pipeline(clone_list(pca_steps)),
                            np.where(groups == 0)[0],
                        )
                    ],
                    remainder=Pipeline(clone_list(pca_steps)),
                ),
            )
        )

    if apply_fir:
        steps.append(("fir", FIRTransformer(n_delays, start=n_delays_start)))

    steps.extend(
        [
            ("scaler", StandardScaler()),
            ("ridge", clone(model)),
        ]
    )
    pipe = Pipeline(steps)

    y_steps = [("scaler", RobustScaler(quantile_range=(0.1, 99.9)))]
    if y_pca:
        y_steps.append(("pca", PCA(y_pca)))

    if return_coef:
        print("Returning coefficients")
        xdim = len(np.unique(
            groups)) * x_pca_split if x_pca_split else x_pca if x_pca else X.shape[1]
        R = np.zeros((Y.shape[-1], xdim * n_delays, n_folds))
    else:
        R = np.zeros((Y.shape[-1], n_folds))

    for i, (train, test) in enumerate(cv.split(X)):
        print(".", end="")
        y_pipe = Pipeline(y_steps)
        y_pipe.fit(Y[train])
        Y_true = y_pipe.transform(Y)

        pipe.fit(X[train], Y_true[train])
        Y_pred = pipe.predict(X[test])
        Y_pred = y_pipe.inverse_transform(Y_pred)
        if return_coef:
            R[:, :, i] = pipe["ridge"].coef_
        else:
            R[:, i] = corr_function(Y[test], Y_pred)
            #R[:, i] = corr_function(Y[test], Y_pred, multioutput='raw_values')

    if average_folds:
        R = np.nanmean(R, -1)

    return R

def sum_between_tr(feature, word_events, n_TR=None, TR=1.5, merge_func="sum"):
    """
    feature of shape [n_words, dim]
    n_TR < n_words
    """
    word_events["onset"] = word_events["onset"].interpolate()
    word_events["TR"] = (word_events["onset"] // TR).astype(int) + 1
    word_events["word_index"] = np.arange(len(word_events))

    if merge_func == "sum":
        #merge_func = np.sum
        merge_func = np.nansum
    elif merge_func == "mean":
        merge_func = np.mean

    X = np.zeros((n_TR, feature.shape[1]))
    for tr in np.arange(n_TR):
        idx = word_events.query("TR==@tr")["word_index"].values
        if not len(idx):
            continue
        X[tr] = merge_func(feature[idx], axis=0)
    return X

class FIRTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, n_delays=5, start=0):
        self.n_delays = n_delays
        self.start = start

    def fit(self, X=None, y=None):
        return self

    def transform(self, X):
        out = np.concatenate(
            [
                np.roll(X, k, axis=0)
                for k in np.arange(self.start, self.start + self.n_delays)
            ],
            axis=-1,
        )
        assert out.shape[-1] == self.n_delays * X.shape[-1]
        return out


def compute_brainscore(subject, feature_files, output_file,
                       layers=[8], to_rois=True, x_pca=0, concat_layers=False):
    score = get_brain_score(
        feature_files,
        subject=subject,
        layers=layers,
        # X
        x_pca=x_pca,
        # Y
        rois=to_rois,
        hemi="L",
        space="fsaverage6",
        TR=1.5,
        y_pca=0,
        # FIR
        n_delays=5,
        n_delays_start=0,
        # Model
        fit_intercept=True,
        alpha_per_target=True,
        n_folds=20 if subject == "avg" else 5,
        n_jobs=10,
        # Output
        metric="correlate",
        #average_folds=(subject != "avg"),
        average_folds=False,
        concat_layers=concat_layers,
        select_tasks=list(feature_files.keys()),
    )
    print(f"Saving score to {output_file}")
    Path(output_file).parent.mkdir(exist_ok=True, parents=True)
    np.save(output_file, score)
    return np.nanmean(score)

def run_eval_brainscore(feature_files,
                        output_dir,
                        layers=[8],
                        average_bold=False,
                        max_n_subjects=10,
                        subjects=None,
                        hemis=["L"],
                        to_rois=True,
                        x_pca=False,
                        slurm_partition="learnfair",
                        slurm_array_parallelism=200,
                        local=True,
                        overwrite=False,
                        feature_name=None,
                        concat_layers=False,
                        ):
    """
    feature_files is a dictionnary with {task: embedding_file} with embedding_file
    the model's activations. embeddings of shape [n_layers, n_samples, dim]
    """

    if average_bold:
        print("Average subject")
        subjects = ["avg"]
        tasks = get_task_df().audio_task.unique()
    else:
        assert max_n_subjects is None or max_n_subjects > 0
        if subjects is None:
            subjects = get_task_df().subject.unique()
        subjects = subjects[:max_n_subjects]
        tasks = get_task_df().query("subject in @subjects").audio_task.unique()
    tasks=['pieman']
    for task in tasks:
        assert task in feature_files, f"provide embedding file for task {task}"

    # Compute brain scores
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    df_output_file = output_dir / "brain_scores_df.csv"
    print(
        f"Computing brain scores and saving to {output_dir}, and {df_output_file}")

    params = []
    for hemi in hemis:
        for subject in subjects:
            output_file = output_dir / f"{subject}_{hemi}.npy"
            params.append(
                dict(
                    subject=subject,
                    feature_files=feature_files,
                    output_file=str(output_file),
                    layers=layers,
                    to_rois=to_rois,
                    x_pca=x_pca,
                    feature_name=feature_name,
                    to_run=overwrite or (not output_file.is_file()),
                    concat_layers=concat_layers,
                )
            )

    df = pd.DataFrame(params)
    df.to_csv(df_output_file)
    df_to_run = df.query("to_run")
    keys = ["subject", "feature_files",
            "output_file", "layers", "to_rois", "x_pca", "concat_layers"]

    print(f"{len(df_to_run)} jobs, {df_to_run.subject.nunique()} subjects")
    #breakpoint()
    if local:
        for _, row in df_to_run.iterrows():
            score = compute_brainscore(*[row[k] for k in keys])
            print(f"{score:.2f}")
        jobs = None
    else:
        name = "brainscore_r"
        executor = AutoExecutor(
            f"submitit_jobs/submitit_jobs/{name}")
        executor.update_parameters(
            slurm_partition="learnfair",
            slurm_array_parallelism=slurm_array_parallelism,
            timeout_min=60,
            # cpus_per_tasks=3,
            name=name,
            cpus_per_task=2,
            gpus_per_node=0,
        )

        jobs = executor.map_array(compute_brainscore,
                                  *[df_to_run[k].values for k in keys])

    # Load average scores
    df = pd.read_csv(df_output_file)
    df["is_file"] = df["output_file"].apply(lambda x: Path(x).is_file())
    df["avg_r"] = np.nan
    tmp = df.query("is_file")
    scores = tmp["output_file"].apply(lambda x: np.nanmean(np.load(x))).values
    # scores = [np.nanmean(x) if x is not None else np.nan for x in scores]
    df.loc[df.query("is_file").index, "avg_r"] = scores
    print(f"Averaged scores saved to {df_output_file}")
    df.to_csv(df_output_file)

    return df, jobs



def split_parc(xyz, label, n, axis="y"):

    axes = dict(x=0, y=1, z=2)

    m = xyz[:, axes[axis]].min()
    M = xyz[:, axes[axis]].max()
    bounds = (M - m) * np.linspace(0, 1.0, 1 + n) + m

    groups = np.digitize(xyz[:, axes[axis]], bounds)

    labels = list()
    for group_id, _ in enumerate(bounds):
        label_ = label.copy()
        label_.name = f"{group_id}_" + label.name
        label_.vertices = label.vertices[groups == group_id]
        labels.append(label_)
    return labels

def split_labels(
    all_labels,
    subjects_dir= base_dir / "derivatives/freesurfer/",
    fsaverage="fsaverage6",
    surf="pial",
    max_vox=250,
):

    areas = [
        "-".join(k.name.split("-")[:-1]) for k in all_labels
    ]  # if "Networks" in i]
    areas = np.unique(areas)

    surf = Path(subjects_dir) / fsaverage / "surf" / f"%s.{surf}"
    xyz = {
        "rh": nib.freesurfer.read_geometry(str(surf) % "rh")[0],
        "lh": nib.freesurfer.read_geometry(str(surf) % "lh")[0],
    }
    new_labels = []
    for area in areas:
        labels = [k for k in all_labels if k.name in [
            area + "-lh", area + "-rh"]]
        assert len(labels) == 2
        n = max([len(k.vertices) for k in labels])
        if n > max_vox:
            n = n // max_vox
            for hemi, k in zip(["lh", "rh"], labels):
                new = split_parc(xyz[hemi][k.vertices], k, n)
                new_labels.extend(new)
        else:
            new_labels.extend(labels)
    return new_labels

def get_rois(hemi="lh", max_vox=None):
    subjects_dir = base_dir / "derivatives/freesurfer/"
    all_labels = mne.read_labels_from_annot(
        "fsaverage6",
        parc="aparc.a2009s",  # parc='Yeo2011_17Networks_N1000',
        subjects_dir=subjects_dir,
        verbose=False,
    )

    if max_vox:
        all_labels = split_labels(
            all_labels, subjects_dir=subjects_dir, max_vox=max_vox
        )

    rois = {k.name: k.vertices for k in all_labels}
    rois_colors = {
        "-".join(k.name.split("-")[:-1]): k.color for k in all_labels if "lh" in k.name
    }

    # areas = [i.split("-")[0] for i in rois.keys() if "Networks" in i]
    areas = ["-".join(i.split("-")[:-1])
             for i in rois.keys()]  # if "Networks" in i]
    areas = np.unique(areas)

    mapping_rois = {k: rois[f"{area}-{hemi}"]
                    for (k, area) in enumerate(areas)}
    return areas, rois, mapping_rois, rois_colors

def to_rois(x, mapping_rois):
    y = np.zeros((*x.shape[:-1], len(mapping_rois)))
    for j, vert in mapping_rois.items():
        if len(vert):
            y[..., j] = np.nanmean(x[..., vert], -1)
    return y

def to_vox(y, mapping_rois, nvox=40962):
    x = np.zeros((*y.shape[:-1], nvox))
    for j, vert in mapping_rois.items():
        if y[..., j].any():
            x[..., vert] = y[..., j][..., None]
    return x

def bold_to_rois(vox_bold, hemi="L", max_vox=None):
    hemi = f"{hemi.lower()}h"
    _, _, mapping_rois, _ = get_rois(hemi=hemi, max_vox=max_vox)
    roi_bold = to_rois(vox_bold, mapping_rois)
    return roi_bold
# %load src/encode


def get_metric(metric_name):
    """

    Parameters
    ----------
    metric_name : str
        Should be in
        dico = {
        "correlate": correlate,
        "t_correlate": t_correlate,
        "v2v": v2v,
        "v2v_per_voxel": v2v_per_voxel,
        "jr_2v2": jr_2v2,
    }

    Returns
    -------
    metric_name
    """
    dico = {
        "correlate": correlate,
        "t_correlate": t_correlate,
        "v2v": v2v,
        "v2v_per_voxel": v2v_per_voxel,
        "jr_2v2": jr_2v2,
        "r2": r2_score,
    }
    assert metric_name in dico
    return dico[metric_name]

def v2v(true, pred, metric="cosine"):
    assert len(true) == len(pred)
    if len(true) <= 1:
        acc = 1
    else:
        ns = len(true)
        first = permutation(ns)  # first group of TR
        second = permutation(ns)  # second group of TR
        i = 0
        while (first == second).any() and i < 10:  # check that distinct TRs in pairs
            print("invalid", len(first))
            first[first == second] = np.random.choice((first == second).sum())
            i += 1

        correct = 0
        for i, j in zip(first, second):
            r = pairwise_distances(
                true[[i, j]], pred[[i, j]], metric
            )  # compute the 4 distances
            diag = np.diag(r).sum()  # distances of corresponding TR
            cross = r.sum() - diag  # distance of cross TR
            correct += 1 * (diag < cross)  # comparison
        acc = correct / ns
    return np.array(acc)[None]

def jr_2v2(true, pred, metric="cosine"):
    """Tsonova et al 2019 https://arxiv.org/pdf/2009.08424.pdf"""
    assert len(true) == len(pred)
    ns = len(true)
    first = permutation(ns)  # first group of TR
    second = permutation(ns)  # second group of TR
    while (first == second).any():  # check that distinct TRs in pairs
        first[first == second] = np.random.choice((first == second).sum())

    r = pairwise_distances(true, pred)
    s1 = r[first, first] + r[second, second]
    s2 = r[first, second] + r[second, first]

    acc = np.mean(1.0 * (s1 < s2))
    return acc[None]

def v2v_per_voxel(true, pred):
    assert len(true) == len(pred)
    if len(true) <= 2:
        print("invalid")
        return np.ones(true.shape[-1])
    ns = len(true)
    first = permutation(ns)
    second = permutation(ns)
    i = 0
    while (first == second).any() and i < 10:
        print("invalid", len(first))
        first[first == second] = np.random.choice((first == second).sum())
        i += 1

    correct = np.zeros(true.shape[-1])
    for i, j in zip(first, second):
        r = np.abs(true[[i, j]][None] - pred[[i, j]][:, None])
        diag = r[0, 0] + r[1, 1]
        correct += 1 * (diag < r.sum((0, 1)) - diag)
    acc = correct / ns
    return acc

def correlate(X, Y):
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    SX2 = (X ** 2).sum(0) ** 0.5
    SY2 = (Y ** 2).sum(0) ** 0.5
    SXY = (X * Y).sum(0)
    return SXY / (SX2 * SY2)

def t_correlate(X, Y):
    return correlate(X.T, Y.T)

"""
Get brain data
"""

logger = logging.getLogger(__name__)


class Dataset:
    """Task/subtask/group/subject iterator for simplicity"""

    def __init__(self, base_dir):

        # Get metadata for all subjects for a given task

        base_dir = Path(base_dir)
        with open(base_dir / "code" / "task_meta.json") as f:
            self.task_meta = json.load(f)

        # Skip 'schema' task for simplicity
        skip_tasks = ["notthefalllongscram", "notthefallshortscram", "schema"]

        for skip in skip_tasks:
            self.task_meta.pop(skip)

        # Skip 'notthefall' scramble and 'schema' tasks for simplicity
        self.task_id = 0
        self.subtask_id = 0
        self.group_id = 0
        self.subject_id = 0

    def __repr__(self):
        print("task_id %i " % self.task_id)
        print("subtask_id %i" % self.subtask_id)
        print("group_id %i" % self.group_id)

    def __iter__(self):
        return self

    def __next__(
        self,
    ):

        # task
        task_keys = list(self.task_meta.keys())
        task = task_keys[self.task_id]

        # subtask
        subtasks = ["slumlord", "reach"] if task == "slumlordreach" else [task]
        subtask = subtasks[self.subtask_id]

        # groups
        if task == "milkyway":
            groups = ["original", "vodka", "synonyms"]
        # elif task == 'prettymouth':
        #    groups = ['affair', 'paranoia']
        else:
            groups = [None]
        group = groups[self.group_id]

        stim_label = task + group if group else task

        # subjects
        subjects = sorted(self.task_meta[task].keys())
        subject = subjects[self.subject_id]

        # next iter

        def next():
            # update iterator
            self.subject_id += 1
            if self.subject_id == len(subjects):
                self.subject_id = 0
                self.group_id += 1
            if self.group_id == len(groups):
                self.group_id = 0
                self.subtask_id += 1
            if self.subtask_id == len(subtasks):
                self.subtask_id = 0
                self.task_id += 1
            if self.task_id == len(task_keys):
                raise StopIteration

        if group and group != self.task_meta[subtask][subject]["condition"]:
            next()
            return self.__next__()

        next()

        return task, subtask, group, subject, stim_label



def format_text(text, lower=True):
    text = text.replace("\n", " ")
    text = text.replace(" -- ", ". ")
    text = text.replace(" – ", ", ")
    text = text.replace("–", "-")
    text = text.replace(' "', ". ")
    text = text.replace(' "', ". ")
    text = text.replace('" ', ". ")
    text = text.replace('". ', ". ")
    text = text.replace('." ', ". ")
    text = text.replace("?. ", "? ")
    text = text.replace(",. ", ", ")
    text = text.replace("...", ". ")
    text = text.replace(".. ", ". ")
    text = text.replace(":", ". ")
    text = text.replace("…", ". ")
    text = text.replace("-", " ")
    text = text.replace("  ", " ")
    if lower:
        text = text.lower()
    return text


def replace_special_character_chains(text):
    text = text.replace("-", " ")
    text = text.replace('laughs:"You', 'laughs: "You')
    return text


def gentle_tokenizer(raw_sentence):
    seq = []
    for m in re.finditer(
            REGEX_GENTLE_TOKENIZER, raw_sentence, re.UNICODE):
        start, end = m.span()
        word = m.group()
        seq.append((word, start, end))
    return seq


def split_with_index(s, c=" "):
    p = 0
    for k, g in groupby(s, lambda x: x == c):
        q = p + sum(1 for i in g)
        if not k:
            yield p, q  # or p, q-1 if you are really sure you want that
        p = q


def format_tokens(x, lower=False):
    x = np.array(x)
    fx = [format_text(" " + xi + " ", lower=lower).strip()
          for xi in x.reshape(-1)]
    fx = np.array(fx).reshape(x.shape)
    return fx


def space_tokenizer(text):
    return [(text[i:j], i, j) for i, j in split_with_index(text, c=" ")]


def match_transcript_tokens(transcript_tokens, gentle_tokens):
    transcript_line = np.array(
        [i[1] for i in transcript_tokens])  # begin of each word
    raw_words = []
    for word, start, end in gentle_tokens:
        middle = (start + end) / 2
        diff = (middle - transcript_line).copy()
        diff[diff < 0] = np.inf
        matching_idx = np.argmin(diff).astype(int)
        raw_words.append(transcript_tokens[matching_idx])

    return raw_words


def preproc_stim(df, text_fname, lower=False):
    text = open(text_fname).read()

    text = format_text(text, lower=lower)
    transcript_tokens = space_tokenizer(text)
    gentle_tokens = gentle_tokenizer(text)
    assert len(gentle_tokens) == len(df)

    spans = match_transcript_tokens(transcript_tokens, gentle_tokens)
    assert len(spans) == len(gentle_tokens)

    tokens = [w[0] for w in spans]
    tokens = format_tokens(tokens, lower=lower)

    # word raw
    df["word_raw"] = tokens

    # is_final_word
    begin_of_sentences_marks = [".", "!", "?"]
    df["is_eos"] = [np.any([k in i for k in begin_of_sentences_marks])
                    for i in tokens]

    # is_bos
    df["is_bos"] = np.roll(df["is_eos"], 1)

    # seq_id
    df["sequ_index"] = df["is_bos"].cumsum() - 1

    # wordpos_in_seq
    df["wordpos_in_seq"] = df.groupby("sequ_index").cumcount()

    # wordpos_in_stim
    df["wordpos_in_stim"] = np.arange(len(tokens))

    # seq_len
    df["seq_len"] = df.groupby("sequ_index")["word_raw"].transform(len)

    # end of file
    df["is_eof"] = [False] * (len(df) - 1) + [True]
    df["is_bof"] = [True] + [False] * (len(df) - 1)

    df["word_raw"] = df["word_raw"].fillna("")
    df["word"] = df["word"].fillna("")


def get_timing(task, subtask):
    event_meta = json.load(open(event_meta_path))
    onset = event_meta[task][subtask]["onset"]
    duration = event_meta[task][subtask]["duration"]
    return onset, duration


def get_stimulus(task, add_phones=False, add_pos=False, lower=True):
    stim_fname = f'{gentle_path}/{task}/align.csv'
    text_fname = f'{gentle_path}/{task}/transcript.txt'
    stimuli = pd.read_csv(
        stim_fname, names=["word", "word_low", "onset", "offset"])
    preproc_stim(stimuli, text_fname, lower=lower)
    if add_phones:
        json_name = gentle_path / task / "align.json"
        dico = json.load(open(json_name, "r"))
        stimuli["phones"] = [
            [v2["phone"] for v2 in v["phones"]] if "phones" in v else []
            for v in dico["words"]
        ]

        stimuli["phones0"] = [
            ",".join([j.split("_")[0] for j in i]) for i in stimuli["phones"]
        ]
        stimuli["phones1"] = [
            ",".join([j.split("_")[1] for j in i]) for i in stimuli["phones"]
        ]
        stimuli["phones"] = [",".join(i) for i in stimuli["phones"]]

        stimuli["n_phones"] = [len(i.split(",")) for i in stimuli["phones"]]
        stimuli["n_words"] = 1

    if add_pos:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        pos = []
        for word in stimuli["word_low"]:
            if type(word) is float:
                pos.append("")
            else:
                tok = nlp(word)
                p = [w.tag_ for w in tok]
                pos.append("|".join(p))
        stimuli["postag"] = pos

    return stimuli


def add_pulses_to_stim(stimuli, n_pulse, TR=1.5, reset_onset=False):
    """
    Return a dataframe with volumes and stimulus (similar to MOUS)
    """
    events = stimuli.copy().interpolate()
    events["word_index"] = range(len(events))
    if reset_onset:
        min_time = events.iloc[0].onset
        if min_time >= 1:  # TO CHECK WHEN IT IS STORY VS MUSIC FILE
            events[["onset", "offset"]] -= events.iloc[0].onset
    events["condition"] = "word"
    events["type"] = "word"
    pulses = pd.DataFrame(
        {
            "condition": "Pulse",
            "type": "Pulse",
            "onset": np.arange(n_pulse) * TR,
            "volume": np.arange(n_pulse),
        }
    )
    pulses["offset"] = pulses["onset"]
    events = pd.concat([events, pulses], axis=0).sort_values(
        ["onset", "offset"])
    events["volume"] = events["volume"].fillna(method="ffill").astype(int)
    events["volume_delay"] = events.groupby("volume").cumcount(
    ) / events.groupby("volume")["volume"].transform("count")
    events["volume"] += events["volume_delay"]
    return events


def trim_pulses_and_stim(subj_data, events, offset, trim_init=6):
    """
    Cut extra pulses
    """
    subj_data = subj_data[trim_init:offset]
    events = events.query("volume<@offset and volume>=@trim_init")
    events["volume"] -= trim_init
    assert len(subj_data) == len(events.query("condition=='Pulse'"))
    return subj_data, events


def get_phone_dic(overwrite=False, kind="phones"):
    """
    If does not exists, generate and save the dictionnary
    {phone: id vector} for each possible phoneme of the
    tasks.
    """

    if kind == "phones":
        f = phone_dic
    elif kind == "phones0":
        f = phone0_dic
    elif kind == "phones1":
        f = phone1_dic

    if f.is_file() and not overwrite:
        return np.load(f, allow_pickle=True).item()

    tasks = [p.parent.name for p in list(
        gentle_path.glob("*/align.csv"))]
    phones = []
    for task in tasks:
        stimuli = get_stimulus(task, add_phones=True)
        phones.extend([f.split(",") for f in stimuli[kind]])
    phones = np.concatenate(phones)
    phones = [ph for ph in phones if len(ph) > 0]
    phones = np.unique(phones)

    phone_dic = {k: np.eye(len(phones))[i] for i, k in enumerate(phones)}
    phone_dic[""] = np.zeros(len(phones))

    phone_dic.parent.mkdir(exist_ok=True, parents=True)
    np.save(phone_dic, phone_dic)
    return phone_dic


def get_pos_dic(overwrite=False):
    if pos_dic.is_file():
        return np.load(pos_dic, allow_pickle=True).item()

    print("LOADING SPACY")
    import spacy
    nlp = spacy.load("en_core_web_sm")
    labels = nlp.get_pipe("tagger").labels

    pos_dic = {k: np.eye(len(labels))[i] for i, k in enumerate(labels)}
    pos_dic[""] = np.zeros(len(labels))

    pos_dic.parent.mkdir(exist_ok=True, parents=True)
    np.save(pos_dic, pos_dic)
    return pos_dic


def read_gifti(gifti_fn):
    gii = nib.load(gifti_fn)
    data = np.vstack([da.data[np.newaxis, :] for da in gii.darrays])
    return data


def get_bold(gii_fname, subject, exclude=True, afni_dir=afni_dir):

    # Load scans to exclude
    scan_exclude = json.load(open(scan_exclude_path))

    # Load bold responses
    subj_data = None
    bold_fns = natsorted(glob(str(afni_dir / subject / "func" / gii_fname)))
    assert len(bold_fns), str(afni_dir / subject / "func" / gii_fname)
    for bold_fn in bold_fns:

        if exclude and exclude_scan(bold_fn, scan_exclude):
            print(f"Excluding {os.path.basename(bold_fn)}")
            continue
        subj_data = read_gifti(bold_fn)

    return subj_data


# MEAN BOLD


def compute_mean_bold(hemi, df_task, space="fsaverage6"):
    bold = {}
    counts = {}
    for i, row in tqdm(df_task.iterrows()):
        if i % 100 == 0:
            print("i", i)
        # Load bold responses
        gii_fname = f"{row.subject}_task-{row.bold_task}_*space"
        gii_fname += f"-{space}_hemi-{hemi}_desc-clean.func.gii"
        try:
            subj_data = get_bold(
                gii_fname, row.subject, exclude=True,
                afni_dir=afni_dir_nosmooth)
        except AssertionError as e:
            print("Assertion error", e)
            continue
        if subj_data is None:
            continue
        subj_data = subj_data[row.onset:, :]
        if row.audio_task not in bold:
            bold[row.audio_task] = subj_data
            counts[row.audio_task] = 0
        else:
            nr, nc = np.stack(
                [subj_data.shape, bold[row.audio_task].shape]).min(0)
            bold[row.audio_task] = bold[row.audio_task][:nr, :nc]
            bold[row.audio_task] += subj_data[:nr, :nc]
            counts[row.audio_task] += 1
    mean_bolds = {k: bold[k] / counts[k] for k in bold.keys()}
    # np.save(save_file, mean_bolds)
    return mean_bolds


def get_mean_bold(hemi='L'):
    bold_file = str(mean_bolds) % hemi
    if Path(bold_file).is_file():
        return np.load(bold_file, allow_pickle=True).item()
    else:
        print(f"Computing mean bolds to {bold_file}....")
        Path(bold_file).parent.mkdir(exist_ok=True, parents=True)
        df_task = get_task_df()
        bold = compute_mean_bold(hemi, df_task)
        np.save(bold_file, bold)
        print(f"Saved mean bolds to {bold_file}....")
        return bold
REGEX_GENTLE_TOKENIZER = r"(\w|\’\w|\'\w)+"

TRANSFORMER_NAMES = {
    "gpt2": "gpt2",
    "bert": "bert-base-cased",
    "bert-base-cased": "bert-base-cased",
    "bert-large": "bert-large-cased",
}

for model in [
    "albert-base-v1",
    "roberta-base-openai-detector",
    "distilbert-base-uncased",
    "distilgpt2",
    "microsoft/layoutlm-base-uncased",
    "allenai/longformer-base-4096",
    "bert-base-uncased",
    "squeezebert/squeezebert-mnli",
    "xlnet-base-cased",
    "roberta-base",
    "transfo-xl-wt103",
    "allenai/longformer-base-4096",
]:
    label = model.split("/")[-1]
    TRANSFORMER_NAMES[label] = label


logger = logging.getLogger(__name__)
df_task = get_task_df()
select_tasks = 'pieman'
subjects = get_task_df().query("audio_task in @ select_tasks")


models = ['GPT2','Phi2']
tasks = ['pieman']
attribution_methods = ['integrated_gradients']
for att in attribution_methods:
    for model in models:
        for task in tasks:
            print(task)
            feature_dir = f'/{cache_dir}/{att}/{att}/{model}/{model}_attribution_{att}_{task}_max_len_10_Method2.npy'
            feature_files = {'pieman': feature_dir}
            output_dir = f'/{cache_dir}/attribution/{att}/{task}/{att}_{task}_{model}/L'
            run_eval_brainscore(feature_files,
                                    output_dir= output_dir,
                                    layers=[8],
                                    average_bold=False,
                                    max_n_subjects= None,
                                    subjects=subjects['subject'],
                                    hemis=["L"],
                                    to_rois=False,
                                    x_pca=False,
                                    slurm_partition="learnfair",
                                    slurm_array_parallelism=200,
                                    local=True,
                                    overwrite=False,
                                    feature_name=None,
                                    concat_layers=False,
                                    )