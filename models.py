"""Train and evaluate ECG-only classifiers on participant- and trial-grouped splits."""

import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from deep_models import TRIAL_FIELDS, load_waveforms, train_predict_waveforms


TASKS = {"arousal": ("High", "Low"), "valence": ("High", "Low"),
         "quadrant": ("HAHV", "HALV", "LAHV", "LALV")}
BASE_MODELS = ("Majority baseline", "Logistic regression", "SVM", "Random forest", "KNN")
DEEP_MODELS = ("1D-CNN", "CNN-LSTM")
WINDOW_FIELDS = ("trace_path", "requested_seconds", "sampling_rate_hz", "stimulus_start_sample", "stimulus_stop_sample")


def read_features(path: Path, seconds: float) -> tuple[pd.DataFrame, list[str]]:
    """Keep IDs as strings and use only explicitly named waveform features."""
    from features import FEATURE_NAMES

    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = set(TRIAL_FIELDS) | set(WINDOW_FIELDS) | {f"{task}_label" for task in TASKS}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Feature table is missing fields: {', '.join(missing)}")
    selected = [name for name in FEATURE_NAMES if name in rows]
    if not selected:
        raise ValueError("The input contains none of the signal features defined by features.py.")
    rows = rows.loc[pd.to_numeric(rows["requested_seconds"], errors="coerce").sub(seconds).abs().lt(1e-6)].copy()
    if rows.empty:
        raise ValueError(f"No {seconds:g}-second feature rows found in {path}.")
    if rows[TRIAL_FIELDS].eq("").any().any():
        raise ValueError("Dataset, participant, and trial identifiers must be nonempty.")
    if rows.duplicated(TRIAL_FIELDS + ["stimulus_start_sample", "stimulus_stop_sample"]).any():
        raise ValueError("The input has duplicate windows.")
    rows[selected] = rows[selected].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "mean_rr_ms" in selected:
        rows = rows.loc[rows["mean_rr_ms"].notna()].copy()
        if rows.empty:
            raise ValueError(f"No {seconds:g}-second windows have usable beat intervals.")
    return rows.reset_index(drop=True), selected


def make_splits(rows: pd.DataFrame, protocol: str, seed: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Keep complete trials intact in both evaluation protocols."""
    participant_codes = rows.groupby(["dataset", "subject_id"], sort=True).ngroup().to_numpy()
    participants = np.unique(participant_codes)
    if protocol == "loso":
        if len(participants) < 2:
            return []
        return [(f"LOSO-{fold:02d}", train, test)
                for fold, (train, test) in enumerate(LeaveOneGroupOut().split(rows, groups=participant_codes), start=1)]

    rng = np.random.default_rng(seed)
    assignments = np.full(len(rows), -1, dtype=int)
    for participant in participants:
        indexes = np.flatnonzero(participant_codes == participant)
        labels_at_participant = rows.iloc[indexes]["trial_id"].to_numpy()
        trials = np.unique(labels_at_participant)
        if len(trials) < 2:
            continue
        fold_by_trial = {trial: fold % 3 for fold, trial in enumerate(rng.permutation(trials))}
        assignments[indexes] = [fold_by_trial[trial] for trial in labels_at_participant]
    return [(f"Within-{fold + 1}", np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold))
            for fold in range(3) if np.any(assignments == fold)]


def select_features(train: pd.DataFrame, target: np.ndarray, mode: str, seed: int) -> list[str]:
    """Remove missing/constant columns, then optionally apply correlation, MI, and RFE."""
    usable = [column for column in train if train[column].notna().sum() >= 3 and train[column].nunique() >= 2]
    if not usable:
        return []
    if mode == "none":
        return usable

    imputed = SimpleImputer(strategy="median").fit_transform(train[usable])
    correlation = np.abs(np.corrcoef(imputed, rowvar=False)) if len(usable) > 1 else np.ones((1, 1))
    kept = []
    for index in range(len(usable)):
        if not np.any(correlation[index, kept] >= 0.97):
            kept.append(index)
    if mode == "correlation" or len(set(target)) < 2 or len(train) < 6:
        return [usable[index] for index in kept]

    values = imputed[:, kept]
    scores = mutual_info_classif(values, target, random_state=seed, n_neighbors=3)
    ordered = np.argsort(-scores, kind="stable")[:min(16, len(kept))]
    ranked = [usable[kept[index]] for index in ordered]
    if mode == "mi" or len(ranked) <= 10:
        return ranked

    selector = RFE(LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=seed),
                   n_features_to_select=10, step=0.3)
    selector.fit(StandardScaler().fit_transform(values[:, ordered]), target)
    return [column for column, selected in zip(ranked, selector.support_, strict=True) if selected]


def _classifier(name: str, n_train: int, class_count: int, seed: int):
    if name == "Majority baseline":
        return DummyClassifier(strategy="most_frequent")
    if name == "Logistic regression":
        return LogisticRegression(C=0.6, max_iter=600, random_state=seed)
    if name == "SVM":
        return SVC(C=2.0, gamma="scale", probability=True, random_state=seed)
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=90, min_samples_leaf=3, random_state=seed, n_jobs=1)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=min(9, n_train), weights="distance", n_jobs=1)
    if name == "XGBoost":
        from xgboost import XGBClassifier

        binary = class_count == 2
        return XGBClassifier(n_estimators=65, max_depth=3, learning_rate=0.07, tree_method="hist", n_jobs=1,
                             objective="binary:logistic" if binary else "multi:softprob",
                             eval_metric="logloss" if binary else "mlogloss", random_state=seed)
    raise ValueError(f"Unknown classifier {name}.")


def _pipeline(classifier) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", classifier)])


def _window_weights(rows: pd.DataFrame, target: np.ndarray, balanced: bool) -> np.ndarray:
    work = rows[TRIAL_FIELDS].copy()
    work["target"] = target
    windows_per_trial = work.groupby(TRIAL_FIELDS, sort=False)["target"].transform("size").to_numpy(dtype=float)
    weights = 1 / windows_per_trial
    if balanced:
        trials_per_class = work.drop_duplicates(TRIAL_FIELDS)["target"].value_counts()
        weights /= work["target"].map(trials_per_class).to_numpy(dtype=float)
    return weights / weights.mean()


def _dense_probabilities(probabilities: np.ndarray, local_fitted: np.ndarray,
                         available: np.ndarray, all_classes: tuple[str, ...]) -> np.ndarray:
    aligned = np.zeros((len(probabilities), len(all_classes)))
    for column, local_class in enumerate(local_fitted):
        aligned[:, all_classes.index(available[int(local_class)])] = probabilities[:, column]
    return aligned


def _predict_classical(name: str, x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame,
                       weights: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    classifier = _classifier(name, len(x_train), len(np.unique(y_train)), seed)
    if name == "Majority baseline":
        dummy = np.zeros((len(x_train), 1))
        classifier.fit(dummy, y_train, sample_weight=weights)
        return classifier.predict_proba(np.zeros((len(x_test), 1))), classifier.classes_

    estimator = _pipeline(classifier)
    if name == "KNN":
        # Distance weighting is complemented by a reproducible class-balanced training sample.
        rng = np.random.default_rng(seed)
        sample = rng.choice(len(y_train), size=len(y_train), replace=True, p=weights / weights.sum())
        if len(np.unique(y_train[sample])) < len(np.unique(y_train)):
            first_for_each = [np.flatnonzero(y_train == label)[0] for label in np.unique(y_train)]
            sample[:len(first_for_each)] = first_for_each
        estimator.fit(x_train.iloc[sample], y_train[sample])
    else:
        estimator.fit(x_train, y_train, model__sample_weight=weights)
    return estimator.predict_proba(x_test), estimator.classes_


def _trial_predictions(rows: pd.DataFrame, probabilities: np.ndarray, classes: tuple[str, ...],
                       task: str, protocol: str, fold: str, name: str, input_kind: str) -> list[dict]:
    labels = rows[f"{task}_label"].to_numpy()
    grouped_rows = rows[TRIAL_FIELDS].copy().reset_index(drop=True)
    result = []
    for ids, indexes in grouped_rows.groupby(TRIAL_FIELDS, sort=False).indices.items():
        if len(np.unique(labels[indexes])) != 1:
            raise ValueError(f"{task} target differs among windows of trial {ids}.")
        mean = probabilities[indexes].mean(axis=0)
        result.append(dict(zip(TRIAL_FIELDS, ids, strict=True), task=task, protocol=protocol, fold=fold,
                           model=name, input_kind=input_kind, actual=labels[indexes[0]],
                           predicted=classes[int(np.argmax(mean))], window_count=len(indexes),
                           **{f"p_{class_name}": value for class_name, value in zip(classes, mean, strict=True)}))
    return result


def evaluate(rows: pd.DataFrame, features: list[str], waveforms: np.ndarray | None, waveform_kind: str,
             models: list[str], epochs: int, selection: str, seed: int,
             protocols: tuple[str, ...] = ("loso", "subject_dependent")) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, audits, selected_features = [], [], []
    for task, classes in TASKS.items():
        target_column = f"{task}_label"
        indexes = np.flatnonzero(rows[target_column].isin(classes).to_numpy())
        eligible = rows.iloc[indexes].reset_index(drop=True)
        targets = eligible[target_column].to_numpy()
        if len(np.unique(targets)) < 2:
            warnings.warn(f"{task} has fewer than two observed classes. It was skipped.", stacklevel=2)
            continue

        for protocol in protocols:
            splits = make_splits(eligible, protocol, seed)
            print(f"Starting {task} / {protocol}: {len(splits)} folds, {len(eligible)} windows", flush=True)
            for fold, train, test in splits:
                x_train, x_test = eligible.iloc[train], eligible.iloc[test]
                available, y_train = np.unique(targets[train], return_inverse=True)
                usable = select_features(x_train[features], y_train, selection, seed)
                common = {"task": task, "protocol": protocol, "fold": fold}
                audits.append({**common, "train_windows": len(train), "test_windows": len(test),
                               "train_trials": len(x_train.drop_duplicates(TRIAL_FIELDS)),
                               "test_trials": len(x_test.drop_duplicates(TRIAL_FIELDS)),
                               "test_subjects": ", ".join(sorted({f"{r.dataset}/{r.subject_id}" for r in x_test.itertuples()})),
                               "missing_train_classes": ", ".join(label for label in classes if label not in available),
                               "feature_count": len(usable)})
                selected_features.extend({**common, "feature": feature} for feature in usable)
                balanced = _window_weights(x_train, y_train, balanced=True)
                unbalanced = _window_weights(x_train, y_train, balanced=False)

                for name in models:
                    is_deep = name in DEEP_MODELS
                    input_kind = waveform_kind if is_deep else "ecg_features"
                    if len(available) == 1 or (not is_deep and not usable and name != "Majority baseline"):
                        majority = np.bincount(y_train, weights=unbalanced).argmax()
                        fitted_classes, scores = np.array([majority]), np.ones((len(test), 1))
                    elif is_deep:
                        scores = train_predict_waveforms(name, waveforms[indexes[train]], y_train,
                                                        waveforms[indexes[test]], balanced, len(available), epochs, seed)
                        fitted_classes = np.arange(len(available))
                    else:
                        weights = unbalanced if name == "Majority baseline" else balanced
                        scores, fitted_classes = _predict_classical(name, x_train[usable], y_train,
                                                                     x_test[usable], weights, seed)
                    probabilities = _dense_probabilities(scores, fitted_classes, available, classes)
                    predictions.extend(_trial_predictions(x_test, probabilities, classes, task, protocol, fold, name, input_kind))
            print(f"Finished {task} / {protocol}", flush=True)
    return pd.DataFrame(predictions), pd.DataFrame(audits), pd.DataFrame(selected_features)


def summarize_predictions(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, protocol, name, input_kind), indexes in table.groupby(["task", "protocol", "model", "input_kind"]).groups.items():
        scores = table.loc[indexes]
        truth = scores["actual"].to_numpy()
        predicted = scores["predicted"].to_numpy()
        observed = [label for label in TASKS[task] if np.any(truth == label)]
        precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, labels=observed,
                                                                    average="macro", zero_division=0)
        auc = [roc_auc_score(truth == label, scores[f"p_{label}"]) for label in observed if np.any(truth != label)]
        rows.append({"task": task, "protocol": protocol, "model": name, "input_kind": input_kind,
                     "subjects": len(scores.drop_duplicates(["dataset", "subject_id"])), "trials": len(scores),
                     "classes_observed": ",".join(observed), "accuracy": accuracy_score(truth, predicted),
                     "precision_macro": precision, "recall_macro": recall, "f1_macro": f1,
                     "roc_auc_ovr": np.mean(auc) if auc else np.nan, "auc_class_count": len(auc)})
    return pd.DataFrame(rows).sort_values(["task", "protocol", "model"], ignore_index=True)


def evaluate_baseline_ablation(rows: pd.DataFrame, features: list[str], selection: str,
                               seed: int) -> pd.DataFrame:
    """Compare raw and baseline-delta random forests on the same eligible paired windows."""
    corresponding = [feature for feature in features if f"delta_{feature}" in rows]
    if not corresponding:
        return pd.DataFrame()
    delta_columns = [f"delta_{feature}" for feature in corresponding]
    deltas = rows[delta_columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    has_baseline = deltas.notna().sum(axis=1) >= 2
    if len(rows.loc[has_baseline, ["dataset", "subject_id"]].drop_duplicates()) < 2:
        return pd.DataFrame()
    paired = rows.loc[has_baseline].reset_index(drop=True).copy()
    paired[delta_columns] = deltas.loc[has_baseline].reset_index(drop=True)
    comparison = []
    for representation, names in (("raw", corresponding), ("baseline_delta", delta_columns)):
        predictions, _, _ = evaluate(paired, names, None, "", ["Random forest"], 1, selection, seed, ("loso",))
        if not predictions.empty:
            comparison.append(summarize_predictions(predictions).assign(representation=representation))
    return pd.concat(comparison, ignore_index=True) if comparison else pd.DataFrame()


def _plot_confusion_and_roc(predictions: pd.DataFrame, plot_dir: Path) -> None:
    import matplotlib.pyplot as plt

    for (task, protocol), rows in predictions.groupby(["task", "protocol"]):
        names = rows["model"].unique().tolist()
        classes = TASKS[task]
        figure, axes = plt.subplots((len(names) + 2) // 3, 3, figsize=(10, 3 * ((len(names) + 2) // 3)),
                                     squeeze=False, layout="constrained")
        roc, roc_axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 3.6), squeeze=False, layout="constrained")
        for axis, name in zip(axes.flat, names):
            sample = rows.loc[rows["model"] == name]
            cm = confusion_matrix(sample["actual"], sample["predicted"], labels=classes)
            axis.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
            axis.set_title(name, fontsize=10)
            axis.set_xticks(range(len(classes)), classes, rotation=30)
            axis.set_yticks(range(len(classes)), classes)
            for row, column in np.ndindex(cm.shape):
                axis.text(column, row, str(cm[row, column]), ha="center", va="center",
                          color="white" if cm[row, column] > 0.6 * cm.max() else "black", fontsize=9)
            for roc_axis, label in zip(roc_axes.flat, classes, strict=True):
                binary = sample["actual"] == label
                if binary.nunique() > 1:
                    fpr, tpr, _ = roc_curve(binary, sample[f"p_{label}"])
                    roc_axis.plot(fpr, tpr, label=name, lw=1.1)
        for axis in list(axes.flat)[len(names):]:
            axis.axis("off")
        figure.supxlabel("Predicted label")
        figure.supylabel("Recorded clip label")
        figure.suptitle(f"Trial-level {task} confusion matrices | {protocol.replace('_', ' ')}")
        figure.savefig(plot_dir / f"confusion_{task}_{protocol}.png", dpi=145)
        plt.close(figure)
        for axis, label in zip(roc_axes.flat, classes, strict=True):
            axis.plot([0, 1], [0, 1], color="#777777", ls=":", lw=0.9)
            axis.set_title(label)
            axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
        handles, legend = roc_axes.flat[0].get_legend_handles_labels()
        if handles:
            roc_legend = roc.legend(handles, legend, loc="outside lower center", ncol=4, fontsize=7, frameon=False)
            roc_legend.set_in_layout(True)
        roc.suptitle(f"One-vs-rest ROC | {task} | {protocol.replace('_', ' ')}")
        roc.savefig(plot_dir / f"roc_{task}_{protocol}.png", dpi=145)
        plt.close(roc)


def fit_deployment(rows: pd.DataFrame, columns: list[str], seconds: float, selection: str,
                   output: Path, plot_dir: Path, skip_shap: bool, seed: int) -> dict:
    """Fit the specified demo random forest on all eligible pilot windows."""
    import matplotlib.pyplot as plt

    sample = rows.loc[rows["quadrant_label"].isin(TASKS["quadrant"])].reset_index(drop=True)
    targets = sample["quadrant_label"].to_numpy()
    available = np.unique(targets)
    if len(available) < 2:
        return {"deployment": "unavailable", "reason": "Fewer than two distinct quadrants in eligible trials."}
    chosen = select_features(sample[columns], targets, selection, seed)
    if not chosen:
        return {"deployment": "unavailable", "reason": "No nonconstant, finite signal features."}
    weights = _window_weights(sample, targets, balanced=True)
    estimator = _pipeline(_classifier("Random forest", len(sample), len(available), seed))
    estimator.fit(sample[chosen], targets, model__sample_weight=weights)
    classifier = estimator.named_steps["model"]
    sampling_rates = pd.to_numeric(sample["sampling_rate_hz"], errors="raise").unique()
    bundle = {"model": estimator, "feature_columns": chosen, "classes": classifier.classes_.tolist(),
              "window_seconds": seconds, "model_name": "Random forest", "dataset": ", ".join(sorted(sample["dataset"].unique())),
              "descriptive_only": True, "probability_calibrated": False, "overlap_fraction": 0.5,
              "analysis_sampling_rate_hz": float(sampling_rates[0]) if len(sampling_rates) == 1 else None,
              "training_subjects": len(sample.drop_duplicates(["dataset", "subject_id"])),
              "training_trials": len(sample.drop_duplicates(TRIAL_FIELDS))}
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(bundle, model_dir / "quadrant.joblib", compress=3)
    importance = pd.Series(classifier.feature_importances_, index=chosen, name="impurity_importance").sort_values(ascending=False)
    importance.to_csv(output / "feature_importance.csv", index_label="feature")
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    importance.iloc[:12].sort_values().plot.barh(ax=axis, color="#116b76", width=0.7)
    axis.set(xlabel="Mean decrease in impurity", title="Quadrant random forest feature importance")
    axis.grid(axis="x", alpha=0.2)
    figure.savefig(plot_dir / "feature_importance.png", dpi=160)
    plt.close(figure)
    details = {key: value for key, value in bundle.items() if key != "model"}
    details["deployment"] = "fit"
    details["shap"] = "skipped by request" if skip_shap else _explain_shap(estimator, sample, chosen, targets, weights, output, plot_dir, seed)
    return details


def _explain_shap(estimator: Pipeline, sample: pd.DataFrame, chosen: list[str], targets: np.ndarray,
                  weights: np.ndarray, output: Path, plot_dir: Path, seed: int) -> str:
    import matplotlib.pyplot as plt

    # Choose one window per trial before sampling so long clips cannot dominate these plots.
    explain = sample.drop_duplicates(TRIAL_FIELDS).sample(n=min(120, len(sample.drop_duplicates(TRIAL_FIELDS))), random_state=seed)
    transformed = estimator[:-1].transform(explain[chosen])
    classifier = estimator.named_steps["model"]
    try:
        import shap

        values = shap.TreeExplainer(classifier).shap_values(transformed, check_additivity=False)
        if isinstance(values, list):
            values = np.stack(values, axis=-1)
        values = np.asarray(values)
        names = classifier.classes_
        units = "predicted probability"
        method = "TreeSHAP on the full-fitted quadrant random forest (descriptive in-sample explanation)"
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as error:
        # For a linear logit under interventional masking, each feature's exact Shapley
        # value is its coefficient times its offset from its background mean.
        linear = _pipeline(_classifier("Logistic regression", len(sample), len(classifier.classes_), seed))
        linear.fit(sample[chosen], targets, model__sample_weight=weights)
        classifier = linear.named_steps["model"]
        background = linear[:-1].transform(sample[chosen]).mean(axis=0)
        transformed = linear[:-1].transform(explain[chosen])
        coefficients = classifier.coef_
        if len(classifier.classes_) == 2 and coefficients.shape[0] == 1:
            coefficients = np.vstack([-coefficients[0], coefficients[0]])
        values = (transformed - background)[:, :, None] * coefficients.T[None, :, :]
        names = classifier.classes_
        units = "class logit"
        method = f"Exact interventional Shapley values for a separately fitted linear model. TreeSHAP was unavailable ({type(error).__name__})."

    magnitude = np.abs(values).mean(axis=(0, 2))
    ordering = np.argsort(magnitude)[-min(12, len(chosen)):]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].barh([chosen[item] for item in ordering], magnitude[ordering], color="#116b76", height=0.7)
    axes[0].set(xlabel=f"Mean absolute Shapley value ({units})", title="Class-averaged importance")
    class_index = 0
    generator = np.random.default_rng(seed)
    for vertical, index in enumerate(ordering):
        axes[1].scatter(values[:, index, class_index], vertical + generator.uniform(-0.18, 0.18, len(values)),
                        c=transformed[:, index], cmap="coolwarm", s=12, alpha=0.65, vmin=-2, vmax=2)
    axes[1].axvline(0, color="#666666", lw=0.8)
    axes[1].set_yticks(range(len(ordering)), [chosen[item] for item in ordering])
    axes[1].set(xlabel=f"Signed Shapley value ({units})", title=f"Contribution to {names[class_index]}")
    figure.suptitle("ECG feature explanations for the quadrant classifier", weight="bold")
    figure.savefig(plot_dir / "shap_quadrant.png", dpi=165)
    plt.close(figure)
    pd.DataFrame({"feature": chosen, **{f"mean_abs_{name}": np.abs(values[:, :, i]).mean(axis=0)
                                       for i, name in enumerate(names)}}).to_csv(output / "shap_summary.csv", index=False)
    return method


def run(args: argparse.Namespace) -> pd.DataFrame:
    import matplotlib

    matplotlib.use("Agg")
    rows, features = read_features(args.features, args.seconds)
    args.output.mkdir(parents=True)
    plot_dir = args.output / "plots"
    plot_dir.mkdir()
    names = list(BASE_MODELS)
    notices = []
    if importlib.util.find_spec("xgboost") is not None:
        try:
            __import__("xgboost")
            names.append("XGBoost")
        except (ImportError, OSError) as error:
            notices.append(f"XGBoost runtime unavailable: {error}")
    else:
        notices.append("XGBoost was unavailable.")

    waveforms = None
    waveform_kind = "raw_ecg" if args.raw else "filtered_ecg"
    if not args.skip_deep:
        try:
            __import__("torch")
        except (ImportError, OSError, RuntimeError) as error:
            notices.append(f"PyTorch unavailable: {error}")
        else:
            waveforms = load_waveforms(rows, args.preprocessed, args.raw, args.seconds, args.waveform_rate)
            names.extend(DEEP_MODELS)
    else:
        notices.append("Waveform models skipped by request.")

    protocols = ("loso", "subject_dependent")
    predictions, folds, selection = evaluate(rows, features, waveforms, waveform_kind, names,
                                             args.epochs, args.selection, args.seed, protocols)
    if predictions.empty:
        raise ValueError("No valid evaluation folds. At least two classes and two eligible participants or grouped trials are needed.")
    metrics = summarize_predictions(predictions)
    predictions.to_csv(args.output / "predictions.csv", index=False)
    metrics.to_csv(args.output / "model_comparison.csv", index=False)
    folds.to_csv(args.output / "fold_audit.csv", index=False)
    selection.to_csv(args.output / "feature_selection.csv", index=False)
    deployment = fit_deployment(rows, features, args.seconds, args.selection, args.output, plot_dir, args.skip_shap, args.seed)
    if args.baseline_ablation:
        ablation = evaluate_baseline_ablation(rows, features, args.selection, args.seed)
        if ablation.empty:
            notices.append("The paired baseline ablation has insufficient eligible windows.")
        else:
            ablation.to_csv(args.output / "baseline_ablation.csv", index=False)
    audit = {"input_windows": len(rows), "subjects": len(rows.drop_duplicates(["dataset", "subject_id"])),
             "trials": len(rows.drop_duplicates(TRIAL_FIELDS)), "window_seconds": args.seconds,
             "feature_selection_mode": args.selection, "seed": args.seed, "epochs": args.epochs,
             "waveform_rate_hz": args.waveform_rate if waveforms is not None else None,
             "models": names, "notices": notices, "deployment": deployment}
    (args.output / "evaluation_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    _plot_confusion_and_roc(predictions, plot_dir)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--preprocessed", required=True, type=Path, help="Phase 3 export directory")
    parser.add_argument("--raw", type=Path, help="Matching Phase 2 export directory for the waveform models")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--selection", choices=("none", "correlation", "mi", "rfe"), default="rfe",
                        help="rfe uses correlation pruning, mutual information ranking, then RFE")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--waveform-rate", type=int, default=100)
    parser.add_argument("--skip-deep", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--baseline-ablation", action="store_true", help="Compare a random forest with and without the matched baseline on paired rows")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or args.seed < 0 or args.epochs < 1 or not 80 <= args.waveform_rate <= 500:
        parser.error("Use a positive duration, nonnegative seed, at least one epoch and a waveform rate of 80-500 Hz.")
    try:
        report = run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Training error: {error}\n")
    print(f"Saved {len(report)} comparison rows to {args.output}.")


if __name__ == "__main__":
    main()
