"""PyTorch/numpy port of src/ood_functions/metrics.py (projected-bayes).
(The original is itself adapted from laplace-redux/utils/utils.py.)

All inputs are numpy arrays: probabilities (N, C) and one-hot labels (N, C).
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(i, id, all_y_prob, test_loader, all_y_prob_in, all_y_var, benchmark, supress=False,
                    all_y_true=None):
    """Calibration metrics for distribution-shift benchmarks; AUROC/FPR95 for OOD benchmarks.
    i = position of the dataset in the list (0 = in-distribution).

    Fix compared with the original: the original re-reads the labels by looping
    over `test_loader` again. The rotated-MNIST loaders are shuffled, so that
    second pass returns the labels in a different order than the predictions,
    and Brier/ECE/MCE are computed against mismatched labels. Pass `all_y_true`
    (the labels collected together with the predictions) to avoid this; the
    loop over test_loader is only used if it is not given.
    """
    metrics = {}
    if benchmark in ["R-MNIST", "R-FMNIST"]:
        if not supress:
            print(f"{benchmark} with distribution shift intensity {i}")
        labels = (all_y_true if all_y_true is not None
                  else np.concatenate([b["label"].numpy() for b in test_loader]))
        metrics["brier"] = get_brier_score(all_y_prob, labels)
        metrics["ece"], metrics["mce"] = get_calib(all_y_prob, labels)
        if i > 0:
            metrics["auroc"] = get_auroc(all_y_prob_in, all_y_prob)
    if benchmark in ["MNIST-OOD", "FMNIST-OOD"]:
        if not supress:
            print(f"{benchmark} - dataset: {id}")
        if i > 0:
            metrics["auroc"] = get_auroc(all_y_prob_in, all_y_prob)
            metrics["fpr95"], _ = get_fpr95(all_y_prob_in, all_y_prob)
    return metrics


def get_auroc(py_in, py_out):
    """AUROC of the max predicted probability (in-distribution = positive class)."""
    labels = np.zeros(len(py_in) + len(py_out), dtype="int32")
    labels[: len(py_in)] = 1
    examples = np.concatenate([py_in.max(1), py_out.max(1)])
    return roc_auc_score(labels, examples)


def get_fpr95(py_in, py_out):
    conf_in, conf_out = py_in.max(1), py_out.max(1)
    tpr = 95
    perc = np.percentile(conf_in, 100 - tpr)
    fpr = np.sum(conf_out >= perc) / len(conf_out)
    return fpr.item(), perc.item()


def get_brier_score(probs, targets):
    return np.mean(np.sum((probs - targets) ** 2, axis=1)).item()


def get_calib(pys, y_true, M=100):
    """ECE and MCE with M equal-width confidence bins."""
    _, bins = np.histogram(pys, M, range=(0, 1))
    labels = pys.argmax(1)
    y_true = y_true.argmax(1)
    confs = np.max(pys, axis=1)
    conf_idxs = np.digitize(confs, bins)

    accs_bin, confs_bin, nitems_bin = [], [], []
    for i in range(M):                       # bin index M (confidence exactly 1.0) is skipped, as in the original
        labels_i = labels[conf_idxs == i]
        y_true_i = y_true[conf_idxs == i]
        confs_i = confs[conf_idxs == i]
        # empty bin -> 0 (the original's np.nan_to_num(x, 0) does this, but its
        # second argument means copy=False in NumPy 2 and raises an error)
        acc = float(np.mean(labels_i == y_true_i)) if len(labels_i) else 0.0
        conf = float(np.mean(confs_i)) if len(confs_i) else 0.0
        accs_bin.append(acc)
        confs_bin.append(conf)
        nitems_bin.append(len(labels_i))
    accs_bin, confs_bin, nitems_bin = np.array(accs_bin), np.array(confs_bin), np.array(nitems_bin)
    ECE = np.average(np.abs(confs_bin - accs_bin), weights=nitems_bin / nitems_bin.sum())
    MCE = np.max(np.abs(accs_bin - confs_bin))
    return ECE, MCE
