from collections import defaultdict

import numpy as np
import torch


def orientation_error(u_pred, u_gt):
    """Compute axis orientation error in degrees using symmetric cosine angle."""
    cos_sim = torch.sum(u_pred * u_gt, dim=-1).abs().clamp(0.0, 1.0)
    return torch.acos(cos_sim) * 180.0 / torch.pi


def position_error(h_pred, u_pred, h_gt, u_gt):
    """Compute point-to-line distance from h_pred to GT axis (h_gt, u_gt)."""
    del u_pred
    diff = h_pred - h_gt
    proj = torch.sum(diff * u_gt, dim=-1, keepdim=True) * u_gt
    perp = diff - proj
    return torch.norm(perp, dim=-1)


def state_error(v_pred, v_gt):
    """Compute absolute joint-state error."""
    return (v_pred - v_gt).abs().squeeze(-1)


def type_accuracy(logits, labels):
    """Compute classification accuracy for joint type."""
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


def movability_ap(pred_logits, gt_labels):
    """Compute per-point movability Average Precision."""
    from sklearn.metrics import average_precision_score

    pred = torch.sigmoid(pred_logits).squeeze(-1).detach().cpu().numpy().flatten()
    gt = gt_labels.detach().cpu().numpy().flatten()
    return average_precision_score(gt, pred)


class MetricsAccumulator:
    """Accumulate metrics and produce per-category/overall summaries."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.records = []

    def update(self, category, type_acc, ori_err, pos_err, state_err, mov_ap=None):
        self.records.append(
            {
                "category": category,
                "type_acc": type_acc,
                "ori_err": ori_err,
                "pos_err": pos_err,
                "state_err": state_err,
                "mov_ap": mov_ap,
            }
        )

    def summarize(self):
        by_cat = defaultdict(lambda: defaultdict(list))
        for record in self.records:
            cat = record["category"]
            for key in ["type_acc", "ori_err", "pos_err", "state_err", "mov_ap"]:
                if record[key] is not None:
                    by_cat[cat][key].append(record[key])

        summary = {}
        all_metrics = defaultdict(list)

        for cat, metrics in by_cat.items():
            summary[cat] = {}
            for key, values in metrics.items():
                mean_val = float(np.mean(values))
                summary[cat][key] = mean_val
                all_metrics[key].append(mean_val)

        summary["overall"] = {
            key: float(np.mean(vals)) for key, vals in all_metrics.items()
        }
        return summary

    def print_table(self, summary=None):
        if summary is None:
            summary = self.summarize()

        header = (
            f"{'Category':<20} | {'Type Acc':>9} | {'Ori Err':>9} | "
            f"{'Pos Err':>9} | {'State Err':>10}"
        )
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        for cat, metrics in summary.items():
            if cat == "overall":
                continue
            print(
                f"{cat:<20} | "
                f"{metrics.get('type_acc', 0) * 100:>8.1f}% | "
                f"{metrics.get('ori_err', 0):>8.2f}° | "
                f"{metrics.get('pos_err', 0):>9.4f} | "
                f"{metrics.get('state_err', 0):>10.4f}"
            )

        print("-" * len(header))
        overall = summary.get("overall", {})
        print(
            f"{'Overall':<20} | "
            f"{overall.get('type_acc', 0) * 100:>8.1f}% | "
            f"{overall.get('ori_err', 0):>8.2f}° | "
            f"{overall.get('pos_err', 0):>9.4f} | "
            f"{overall.get('state_err', 0):>10.4f}"
        )
        print("=" * len(header))
