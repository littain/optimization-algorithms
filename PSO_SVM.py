# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_friedman1
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

ALGO = "PSO"
ALGO_FULL = "Particle Swarm Optimization"

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BOUNDS = {
    "regression": (np.array([-1.0, -3.0, -3.0]), np.array([2.5, 1.0, 0.0])),
    "classification": (np.array([-1.0, -3.0]), np.array([2.5, 1.0])),
}


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
@dataclass
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    target_name: str
    task: str


def load_dataset(path: str | None, task: str, test_size: float, seed: int,
                 target: str | None, n_samples: int) -> Dataset:
    if path:
        df = pd.read_csv(path).dropna()
        if target is None:
            target = str(df.columns[-1])
        if target not in df.columns:
            raise SystemExit(f"[ERROR] 目标列 '{target}' 不在数据中，可用列：{list(df.columns)}")
        y = df[target].to_numpy(dtype=float)
        X_df = df.drop(columns=[target])
        feature_names = [str(c) for c in X_df.columns]
        X = X_df.to_numpy(dtype=float)
    else:
        if task == "regression":
            X, y = make_friedman1(n_samples=n_samples, n_features=5, noise=1.0,
                                  random_state=seed)
            feature_names = [f"x{i + 1}" for i in range(X.shape[1])]
        else:
            X, y = make_classification(n_samples=n_samples, n_features=8,
                                       n_informative=5, n_redundant=0,
                                       n_classes=2, class_sep=1.2,
                                       random_state=seed)
            feature_names = [f"x{i + 1}" for i in range(X.shape[1])]
        target = "y"

    if task == "classification":
        y = y.astype(int)

    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify)
    return Dataset(X_train, X_test, y_train, y_test, feature_names, target, task)


def decode_position(pos: np.ndarray, task: str) -> tuple[float, ...]:
    """把优化器位置解码为 SVM 超参数。"""
    C = float(10.0 ** pos[0])
    gamma = float(10.0 ** pos[1])
    if task == "regression":
        epsilon = float(10.0 ** pos[2])
        return C, gamma, epsilon
    return C, gamma


def build_estimator(pos: np.ndarray, task: str):
    params = decode_position(pos, task)
    if task == "regression":
        return SVR(C=params[0], gamma=params[1], epsilon=params[2], kernel="rbf")
    return SVC(C=params[0], gamma=params[1], kernel="rbf")


def make_objective(X: np.ndarray, y: np.ndarray, task: str, cv: int, seed: int):
    """返回 fitness(pos) -> float，值越小越好。"""
    def fitness(pos: np.ndarray) -> float:
        est = build_estimator(pos, task)
        if task == "regression":
            splitter = KFold(n_splits=cv, shuffle=True, random_state=seed)
        else:
            splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        scores = []
        for tr, va in splitter.split(X, y):
            est.fit(X[tr], y[tr])
            pred = est.predict(X[va])
            if task == "regression":
                scores.append(float(np.sqrt(mean_squared_error(y[va], pred))))
            else:
                scores.append(float(1.0 - accuracy_score(y[va], pred)))
        return float(np.mean(scores))

    return fitness


# ----------------------------------------------------------------------------
class PSO:
    """Kennedy & Eberhart (1995) 粒子群优化算法。

    速度/位置更新：
        v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        x <- x + v
    惯性权重 w 从 0.9 线性递减到 0.4，前期强勘探、后期强开发；
    速度按搜索空间跨度的 20% 钳制，避免粒子飞出边界。
    """

    def __init__(self, objective, lb: np.ndarray, ub: np.ndarray,
                 pop_size: int = 20, max_iter: int = 40, seed: int = 42,
                 patience: int = 10, w_max: float = 0.9, w_min: float = 0.4,
                 c1: float = 2.0, c2: float = 2.0):
        self.objective = objective
        self.lb = np.asarray(lb, dtype=float)
        self.ub = np.asarray(ub, dtype=float)
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        self.rng = np.random.default_rng(seed)
        self.patience = int(patience)
        self.dim = self.lb.size
        self.w_max, self.w_min = float(w_max), float(w_min)
        self.c1, self.c2 = float(c1), float(c2)
        self.history: list[float] = []
        self.n_eval = 0

    def _fitness(self, pop: np.ndarray) -> np.ndarray:
        vals = np.empty(pop.shape[0])
        for i in range(pop.shape[0]):
            vals[i] = self.objective(pop[i])
        self.n_eval += pop.shape[0]
        return vals

    def optimize(self) -> tuple[np.ndarray, float]:
        rng = self.rng
        span = self.ub - self.lb
        pos = rng.uniform(self.lb, self.ub, size=(self.pop_size, self.dim))
        vel = rng.uniform(-0.1, 0.1, size=(self.pop_size, self.dim)) * span
        v_max = 0.2 * span

        fit = self._fitness(pos)
        pbest = pos.copy()
        pbest_fit = fit.copy()
        g_idx = int(np.argmin(pbest_fit))
        gbest, gbest_fit = pbest[g_idx].copy(), float(pbest_fit[g_idx])

        best_fit, stall = gbest_fit, 0
        for t in range(self.max_iter):
            w = self.w_max - (self.w_max - self.w_min) * t / self.max_iter
            r1 = rng.random((self.pop_size, self.dim))
            r2 = rng.random((self.pop_size, self.dim))
            vel = (w * vel + self.c1 * r1 * (pbest - pos)
                   + self.c2 * r2 * (gbest - pos))
            vel = np.clip(vel, -v_max, v_max)
            pos = np.clip(pos + vel, self.lb, self.ub)

            fit = self._fitness(pos)
            better = fit < pbest_fit
            pbest[better] = pos[better]
            pbest_fit[better] = fit[better]

            g_idx = int(np.argmin(pbest_fit))
            if pbest_fit[g_idx] < gbest_fit:
                gbest_fit = float(pbest_fit[g_idx])
                gbest = pbest[g_idx].copy()

            self.history.append(gbest_fit)
            print(f"    iter {t + 1:>3}/{self.max_iter}  best CV error = {gbest_fit:.6f}")

            if gbest_fit < best_fit - 1e-12:
                best_fit = gbest_fit
                stall = 0
            else:
                stall += 1
                if self.patience > 0 and stall >= self.patience:
                    print(f"    早停于第 {t + 1} 代（连续 {self.patience} 代无改进）")
                    break

        return gbest, float(gbest_fit)


# ----------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    mask = np.abs(y_true) > 1e-8
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) \
        if mask.any() else float("nan")
    return {
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE(%)": mape,
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average="weighted",
                                           zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average="weighted",
                                     zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def plot_convergence(history: list[float], out_path: Path, task: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    iters = np.arange(1, len(history) + 1)
    ax.plot(iters, history, color="#1f4e79", lw=1.6, marker="o", ms=3.2,
            mfc="white", mew=1.0, label=f"{ALGO}-SVM")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Fitness (CV error rate)" if task == "classification"
                  else r"Fitness (CV RMSE)")
    ax.set_title(f"Convergence curve of {ALGO}-SVM")
    ax.grid(True, ls=":", lw=0.7, alpha=0.6)
    ax.legend(loc="upper right")
    fig.savefig(out_path)
    plt.close(fig)


def plot_prediction(y_true: np.ndarray, y_pred: np.ndarray, r2: float,
                    out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.9, 4.6))
    ax.scatter(y_true, y_pred, s=26, c="#c0504d", edgecolors="black",
               linewidths=0.4, alpha=0.85, zorder=3, label="Test samples")
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.06 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.0,
            label="1:1 line")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Measured value")
    ax.set_ylabel("Predicted value")
    ax.set_title(f"{ALGO}-SVM prediction (test set)")
    ax.text(0.06, 0.90, rf"$R^2$ = {r2:.4f}", transform=ax.transAxes, fontsize=11)
    ax.grid(True, ls=":", lw=0.6, alpha=0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{ALGO}-SVM confusion matrix (test set)")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
def predict_from_model(model_path: str, data_path: str, out_csv: str | None) -> pd.DataFrame:
    bundle = joblib.load(model_path)
    df = pd.read_csv(data_path)
    cols = bundle["feature_names"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"[ERROR] 新数据缺少特征列：{missing}")
    X = bundle["x_scaler"].transform(df[cols].to_numpy(dtype=float))
    pred = bundle["model"].predict(X)
    if bundle["task"] == "regression" and bundle["y_scaler"] is not None:
        pred = bundle["y_scaler"].inverse_transform(pred.reshape(-1, 1)).ravel()

    out = df.copy()
    out["prediction"] = pred
    out_csv = out_csv or str(Path(data_path).with_name(
        Path(data_path).stem + "_predicted.csv"))
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] 预测完成，结果已保存：{out_csv}")
    return out


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"{ALGO}-SVM：{ALGO_FULL} 优化支持向量机预测模型")
    p.add_argument("--data", type=str, default=None,
                   help="CSV 数据路径；不填则使用内置演示数据")
    p.add_argument("--target", type=str, default=None,
                   help="目标列名；不填默认取最后一列")
    p.add_argument("--task", choices=["regression", "classification"],
                   default="regression", help="任务类型，默认 regression")
    p.add_argument("--test-size", type=float, default=0.2, help="测试集比例")
    p.add_argument("--pop", type=int, default=20, help="种群规模")
    p.add_argument("--iter", type=int, default=40, help="最大迭代代数")
    p.add_argument("--cv", type=int, default=5, help="交叉验证折数")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--n-samples", type=int, default=400, help="内置数据样本量")
    p.add_argument("--outdir", type=str, default="results", help="输出目录")
    p.add_argument("--patience", type=int, default=10, help="早停耐心代数，0 表示关闭")
    p.add_argument("--predict", type=str, default=None,
                   help="对新样本 CSV 做预测（需配合 --model）")
    p.add_argument("--model", type=str, default=None, help="已保存的模型路径")
    p.add_argument("--out-csv", type=str, default=None, help="预测结果输出路径")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.predict:
        if not args.model:
            raise SystemExit("[ERROR] 使用 --predict 时必须同时指定 --model")
        predict_from_model(args.model, args.predict, args.out_csv)
        return {}

    t_start = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print(f" {ALGO}-SVM  |  {ALGO_FULL} 优化支持向量机")
    print("=" * 68)

    # ---- 1) 数据 ----
    data = load_dataset(args.data, args.task, args.test_size, args.seed,
                        args.target, args.n_samples)
    x_scaler = StandardScaler().fit(data.X_train)
    X_train = x_scaler.transform(data.X_train)
    X_test = x_scaler.transform(data.X_test)

    y_scaler = None
    if args.task == "regression":
        y_scaler = StandardScaler().fit(data.y_train.reshape(-1, 1))
        y_train = y_scaler.transform(data.y_train.reshape(-1, 1)).ravel()
        y_test = y_scaler.transform(data.y_test.reshape(-1, 1)).ravel()
    else:
        y_train, y_test = data.y_train, data.y_test

    print(f"[1/5] 数据加载完成：训练 {X_train.shape[0]} 条 / 测试 {X_test.shape[0]} 条，"
          f"特征 {X_train.shape[1]} 个，任务类型 {args.task}")

    # ---- 2) 优化 ----
    lb, ub = BOUNDS[args.task]
    objective = make_objective(X_train, y_train, args.task, args.cv, args.seed)
    optimizer = PSO(objective, lb, ub, pop_size=args.pop, max_iter=args.iter,
                    seed=args.seed, patience=args.patience)

    print(f"[2/5] {ALGO} 开始寻优：种群 {args.pop}，最大迭代 {args.iter}，"
          f"适应度 = {args.cv} 折交叉验证误差")
    best_pos, best_cv = optimizer.optimize()
    best_params = decode_position(best_pos, args.task)
    print(f"[3/5] 最优超参数：{best_params}，CV 误差 = {best_cv:.6f}")

    # ---- 3) 用最优参数重训并预测 ----
    model = build_estimator(best_pos, args.task)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if args.task == "regression":
        y_pred_raw = y_scaler.inverse_transform(y_pred.reshape(-1, 1)).ravel()
        metrics = regression_metrics(data.y_test, y_pred_raw)
        print("[4/5] 测试集指标：" + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    else:
        y_pred_raw = y_pred.astype(int)
        metrics = classification_metrics(data.y_test, y_pred_raw)
        print("[4/5] 测试集指标：" + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    # ---- 4) 保存结果 ----
    tag = f"{ALGO}_SVM"
    pred_df = pd.DataFrame({"y_true": data.y_test, "y_pred": y_pred_raw})
    pred_df.to_csv(outdir / f"{tag}_predictions.csv", index=False,
                   encoding="utf-8-sig")
    pd.DataFrame({"iteration": np.arange(1, len(optimizer.history) + 1),
                  "best_fitness": optimizer.history}).to_csv(
        outdir / f"{tag}_convergence.csv", index=False, encoding="utf-8-sig")

    if args.task == "regression":
        plot_prediction(data.y_test, y_pred_raw, metrics["R2"],
                        outdir / f"{tag}_prediction.png")
    else:
        plot_confusion(data.y_test, y_pred_raw,
                       outdir / f"{tag}_confusion_matrix.png")
    plot_convergence(optimizer.history, outdir / f"{tag}_convergence.png",
                     args.task)

    bundle = {
        "algorithm": ALGO,
        "task": args.task,
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "params": {"C": best_params[0], "gamma": best_params[1],
                   **({"epsilon": best_params[2]} if args.task == "regression" else {})},
        "feature_names": data.feature_names,
        "target_name": data.target_name,
        "metrics": metrics,
    }
    joblib.dump(bundle, outdir / f"{tag}_model.joblib")

    summary = {
        "algorithm": ALGO,
        "algorithm_full_name": ALGO_FULL,
        "task": args.task,
        "best_params": bundle["params"],
        "cv_error": best_cv,
        "test_metrics": metrics,
        "pop_size": args.pop,
        "max_iter": args.iter,
        "evaluations": optimizer.n_eval,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "runtime_s": round(time.time() - t_start, 2),
        "seed": args.seed,
    }
    with open(outdir / f"{tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[5/5] 结果已保存至：{outdir.resolve()}")
    print(f"      用时 {summary['runtime_s']} s，共评价 {optimizer.n_eval} 次")
    return summary


if __name__ == "__main__":
    main()