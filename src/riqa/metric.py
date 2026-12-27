"""Classification metrics for RIQA (vendored from ``EyeQ/MCF_Net/utils/metric.py``).

Kept byte-for-byte compatible with the EyeQ reproduction so numbers are
directly comparable. ``compute_metric`` reports quadratic-weighted Cohen's
kappa, per-class F1 / AUC / sensitivity / precision, and micro averages.
"""
import numpy as np
from sklearn.metrics import (
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    cohen_kappa_score,
)


def compute_metric(datanpGT, datanpPRED, target_names):
    n_class = len(target_names)
    argmaxPRED = np.argmax(datanpPRED, axis=1)
    F1_metric = np.zeros([n_class, 1])
    tn = np.zeros([n_class, 1])
    fp = np.zeros([n_class, 1])
    fn = np.zeros([n_class, 1])
    tp = np.zeros([n_class, 1])
    AUC_per_class = np.zeros([n_class, 1])

    Accuracy_score = accuracy_score(datanpGT, argmaxPRED)
    ROC_curve = {}
    mAUC = 0

    for i in range(n_class):
        tmp_label = datanpGT == i
        tmp_pred = argmaxPRED == i
        F1_metric[i] = f1_score(tmp_label, tmp_pred)
        tn[i], fp[i], fn[i], tp[i] = confusion_matrix(tmp_label, tmp_pred).ravel()
        outAUROC = roc_auc_score(tmp_label, datanpPRED[:, i])
        AUC_per_class[i] = outAUROC

        mAUC = mAUC + outAUROC
        [roc_fpr, roc_tpr, roc_thresholds] = roc_curve(tmp_label, datanpPRED[:, i])

        ROC_curve.update(
            {
                "ROC_fpr_" + str(i): roc_fpr,
                "ROC_tpr_" + str(i): roc_tpr,
                "ROC_T_" + str(i): roc_thresholds,
                "AUC_" + str(i): outAUROC,
            }
        )

    # A class with no predicted or actual positives yields 0/0 = nan; keep that
    # value (comparability with the EyeQ reproduction) but silence the warning.
    with np.errstate(divide="ignore", invalid="ignore"):
        mPrecision = sum(tp) / sum(tp + fp)
        mRecall = sum(tp) / sum(tp + fn)
        Sensitivity = tp / (tp + fn)
        Precision = tp / (tp + fp)
        Specificity = tn / (fp + tn)
        micro_Specificity = sum(tn) / sum(fp + tn)
        micro_F1 = 2 * mPrecision * mRecall / (mPrecision + mRecall)
        Accuracy_per_class = (tp + tn) / (tp + tn + fp + fn)

    output = {
        "class_name": target_names,
        "F1": F1_metric,
        "macro-F1": float(np.mean(F1_metric)),
        "AUC": float(np.mean(AUC_per_class)),
        "AUC_per_class": AUC_per_class,
        "Kappa": cohen_kappa_score(datanpGT, argmaxPRED, weights="quadratic"),
        "Accuracy": Accuracy_score,
        "Accuracy_per_class": Accuracy_per_class,
        "Sensitivity": Sensitivity,
        "Precision": Precision,
        "Specificity": Specificity,
        "ROC_curve": ROC_curve,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "micro-Precision": mPrecision,
        "micro-Sensitivity": mRecall,
        "micro-Specificity": micro_Specificity,
        "micro-F1": micro_F1,
    }

    return output
