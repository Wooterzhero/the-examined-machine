r"""E002 - Emotional vs neutral sentences in GPT-2 small's residual stream.

Question: do residual-stream activations separate emotional from neutral
sentences, and is the separation more than just the presence of emotion words?

Design (see milab/stimuli.py): 1000 sentences = 10 subjects x 100 predicates;
4 emotions x {explicit, implicit} x 10 predicates + 20 neutral predicates.
Features: residual stream at 13 points (resid_pre of layer 0 = embeddings, then
resid_post of layers 0..11), mean-pooled over content tokens and at the last token.

Analyses, per layer (all with predicate-grouped cross-validation):
  A  implicit  vs neutral   linear probe (key test: no emotion words involved)
  B  explicit  vs neutral   linear probe
  C  transfer: train explicit+neutral_A -> test implicit+neutral_B  (shared direction?)
  D  shuffled-label control for A (chance level)
  E  token-count-only baseline for A (length confound check)
  F  4-way emotion category probe, implicit-only and explicit-only (chance 25%)

Records observations only; interpretation in journal/E002_emotion_probe.md.
Run with:  lab run experiments\E002_emotion_probe.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from milab import models, paths, repro, runlog, stimuli

CATEGORIES = ["joy", "sadness", "anger", "fear", "neutral"]
COLORS = {"joy": "#f2a900", "sadness": "#3b6fd4", "anger": "#d33f3f", "fear": "#7b4fb8", "neutral": "#8a8a8a"}


# ----------------------------------------------------------------------------- features
def extract_features(model, texts: list[str], batch_size: int) -> dict:
    """Residual stream at 13 points: mean over content tokens and last token."""
    L = model.cfg.n_layers
    names = {"blocks.0.hook_resid_pre"} | {f"blocks.{l}.hook_resid_post" for l in range(L)}
    pad_id = model.tokenizer.pad_token_id
    mean_feats, last_feats, n_tokens = [], [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        toks = model.to_tokens(batch, prepend_bos=True, padding_side="right")   # [b, T]
        content = toks != pad_id
        content[:, 0] = False                                                    # drop BOS (= pad id for GPT-2)
        n = content.sum(1)                                                       # content tokens per sentence
        with torch.no_grad():
            _, cache = model.run_with_cache(toks, names_filter=lambda nm: nm in names)
        stack = torch.stack([cache["blocks.0.hook_resid_pre"]] + [cache[f"blocks.{l}.hook_resid_post"] for l in range(L)], dim=1)
        # stack: [b, 13, T, d]
        m = content[:, None, :, None].to(stack.dtype)
        mean_feats.append(((stack * m).sum(2) / n[:, None, None]).float().cpu())
        last_idx = n                                                             # content positions are 1..n
        last_feats.append(stack[torch.arange(len(batch)), :, last_idx, :].float().cpu())
        n_tokens.append(n.cpu())
    return {
        "mean": torch.cat(mean_feats).numpy(),      # [N, 13, d]
        "last": torch.cat(last_feats).numpy(),      # [N, 13, d]
        "n_tokens": torch.cat(n_tokens).numpy(),    # [N]
    }


# ----------------------------------------------------------------------------- probes
def make_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.5, class_weight="balanced"))


def cv_probe(X, y, groups, n_splits, seed) -> tuple[float, float]:
    """Grouped, stratified CV. Returns mean and std of balanced accuracy over folds."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in cv.split(X, y, groups):
        clf = make_probe().fit(X[tr], y[tr])
        scores.append(balanced_accuracy_score(y[te], clf.predict(X[te])))
    return float(np.mean(scores)), float(np.std(scores))


def transfer_probe(X_tr, y_tr, X_te, y_te) -> float:
    clf = make_probe().fit(X_tr, y_tr)
    return float(balanced_accuracy_score(y_te, clf.predict(X_te)))


# ----------------------------------------------------------------------------- figures
def pca_figure(feats: np.ndarray, items: list[dict], title: str) -> go.Figure:
    """One PCA scatter per layer, switchable with a dropdown. Hover shows the sentence."""
    n_layers = feats.shape[1]
    fig = go.Figure()
    cats = np.array([it["category"] for it in items])
    conds = np.array([it["condition"] for it in items])
    texts = [it["text"] for it in items]
    var_explained = []
    for layer in range(n_layers):
        Z = PCA(n_components=2, random_state=0).fit(StandardScaler().fit_transform(feats[:, layer]))
        P = Z.transform(StandardScaler().fit_transform(feats[:, layer]))
        var_explained.append([round(float(v), 3) for v in Z.explained_variance_ratio_])
        for cat in CATEGORIES:
            for cond, symbol in (("explicit", "circle"), ("implicit", "diamond"), ("neutral", "square")):
                sel = (cats == cat) & (conds == cond)
                if not sel.any():
                    continue
                fig.add_trace(go.Scatter(
                    x=P[sel, 0], y=P[sel, 1], mode="markers", visible=(layer == 6),
                    name=f"{cat} ({cond})", legendgroup=f"{cat}-{cond}", showlegend=(layer == 6),
                    marker=dict(color=COLORS[cat], symbol=symbol, size=7, opacity=0.75, line=dict(width=0.5, color="white")),
                    text=[texts[i] for i in np.where(sel)[0]],
                    hovertemplate="%{text}<br>PC1 %{x:.2f} · PC2 %{y:.2f}<extra>" + f"{cat} / {cond}" + "</extra>",
                    meta=layer,
                ))
    per_layer = len(fig.data) // n_layers
    buttons = []
    for layer in range(n_layers):
        vis = [i // per_layer == layer for i in range(len(fig.data))]
        label = "embeddings (resid_pre L0)" if layer == 0 else f"after layer {layer - 1} (resid_post)"
        buttons.append(dict(label=label, method="update",
                            args=[{"visible": vis, "showlegend": vis},
                                  {"title": f"{title}<br><sup>{label} · PC1/PC2 explain {var_explained[layer]}</sup>"}]))
    fig.update_layout(
        title=f"{title}<br><sup>{buttons[6]['label']} · PC1/PC2 explain {var_explained[6]}</sup>",
        updatemenus=[dict(buttons=buttons, active=6, x=0, xanchor="left", y=1.12, yanchor="top")],
        xaxis_title="PC1", yaxis_title="PC2", template="plotly_white", height=650, legend_title="category (condition)",
    )
    return fig


def line_figure(layers, series: dict[str, tuple[list, list]], title: str, chance: float, ylab: str) -> go.Figure:
    fig = go.Figure()
    for name, (mean, std) in series.items():
        fig.add_trace(go.Scatter(x=layers, y=mean, mode="lines+markers", name=name,
                                 error_y=dict(type="data", array=std, visible=bool(np.any(std)))))
    fig.add_hline(y=chance, line_dash="dot", annotation_text=f"chance {chance:.2f}")
    fig.update_layout(title=title, xaxis_title="residual-stream point (0 = embeddings, k = after layer k-1)",
                      yaxis_title=ylab, yaxis_range=[0, 1.02], template="plotly_white", height=500)
    return fig


# ----------------------------------------------------------------------------- main
def main() -> int:
    repro.set_seed(0)
    stim_path = paths.STIMULI_DIR / "emotion_v1.jsonl"
    items, stim_sha = stimuli.read_jsonl(stim_path)
    cfg = {"model": "gpt2", "processing": False, "stimuli": stim_path.name, "stimuli_sha256": stim_sha,
           "n_items": len(items), "batch_size": 50, "cv_folds": 5, "cv_seed": 0, "shuffle_seeds": [1, 2, 3],
           "probe": "StandardScaler + LogisticRegression(C=0.5, balanced)", "pooling_main": "mean"}
    run = runlog.Run("E002_emotion_probe", cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pin = models.load_gpt2(device=device, processing=cfg["processing"])
    run.log(model_revision=pin["revision"])

    feats = extract_features(model, [it["text"] for it in items], cfg["batch_size"])
    act_path = paths.assert_heavy_path(paths.ACTIVATIONS_DIR) / f"E002_{datetime.now():%Y%m%d_%H%M%S}.npz"
    act_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(act_path, mean=feats["mean"], last=feats["last"], n_tokens=feats["n_tokens"],
                        ids=np.array([it["id"] for it in items]))
    run.log(activations_file=paths.redact(act_path))

    cats = np.array([it["category"] for it in items])
    conds = np.array([it["condition"] for it in items])
    groups = np.array([it["group"] for it in items])
    n_tok = feats["n_tokens"]
    layers = list(range(feats["mean"].shape[1]))

    # token-count summary per class (length confound check)
    length_by_class = {f"{c}/{d}": {"mean_tokens": round(float(n_tok[(cats == c) & (conds == d)].mean()), 2),
                                    "std": round(float(n_tok[(cats == c) & (conds == d)].std()), 2)}
                       for c in CATEGORIES for d in ("explicit", "implicit", "neutral") if ((cats == c) & (conds == d)).any()}

    imp, exp, neu = conds == "implicit", conds == "explicit", conds == "neutral"
    # neutral predicates split in two halves for the transfer test (by group, so no leakage)
    neu_groups = sorted(set(groups[neu]))
    neu_a = neu & np.isin(groups, neu_groups[::2])
    neu_b = neu & np.isin(groups, neu_groups[1::2])
    y_emot = (cats != "neutral").astype(int)
    rng = np.random.RandomState(0)

    results: dict[str, dict] = {}
    for pooling in ("mean", "last"):
        X_all = feats[pooling]
        res = {k: ([], []) for k in ("A_implicit_vs_neutral", "B_explicit_vs_neutral", "C_transfer_explicit_to_implicit",
                                     "C_transfer_implicit_to_explicit", "D_shuffled_control_A", "E_length_only_A",
                                     "F_4way_implicit", "F_4way_explicit", "F_4way_shuffled_implicit")}
        for layer in layers:
            X = X_all[:, layer]
            sel = imp | neu
            m, s = cv_probe(X[sel], y_emot[sel], groups[sel], cfg["cv_folds"], cfg["cv_seed"]); res["A_implicit_vs_neutral"][0].append(m); res["A_implicit_vs_neutral"][1].append(s)
            sel = exp | neu
            m, s = cv_probe(X[sel], y_emot[sel], groups[sel], cfg["cv_folds"], cfg["cv_seed"]); res["B_explicit_vs_neutral"][0].append(m); res["B_explicit_vs_neutral"][1].append(s)
            tr, te = exp | neu_a, imp | neu_b
            res["C_transfer_explicit_to_implicit"][0].append(transfer_probe(X[tr], y_emot[tr], X[te], y_emot[te])); res["C_transfer_explicit_to_implicit"][1].append(0.0)
            tr, te = imp | neu_a, exp | neu_b
            res["C_transfer_implicit_to_explicit"][0].append(transfer_probe(X[tr], y_emot[tr], X[te], y_emot[te])); res["C_transfer_implicit_to_explicit"][1].append(0.0)
            sel = imp | neu
            sh = []
            for seed in cfg["shuffle_seeds"]:
                # permute labels at the GROUP level so the shuffled task keeps the grouped structure
                g_ids = sorted(set(groups[sel])); perm = dict(zip(g_ids, np.random.RandomState(seed).permutation([int(y_emot[groups == g][0]) for g in g_ids])))
                y_sh = np.array([perm[g] for g in groups[sel]])
                sh.append(cv_probe(X[sel], y_sh, groups[sel], cfg["cv_folds"], cfg["cv_seed"])[0])
            res["D_shuffled_control_A"][0].append(float(np.mean(sh))); res["D_shuffled_control_A"][1].append(float(np.std(sh)))
            if pooling == "mean":   # length baseline does not depend on pooling; compute once
                m, s = cv_probe(n_tok[sel][:, None].astype(float), y_emot[sel], groups[sel], cfg["cv_folds"], cfg["cv_seed"])
            res["E_length_only_A"][0].append(m); res["E_length_only_A"][1].append(s)
            # 4-way emotion category
            y_cat = np.array([CATEGORIES.index(c) for c in cats])
            m, s = cv_probe(X[imp], y_cat[imp], groups[imp], cfg["cv_folds"], cfg["cv_seed"]); res["F_4way_implicit"][0].append(m); res["F_4way_implicit"][1].append(s)
            m, s = cv_probe(X[exp], y_cat[exp], groups[exp], cfg["cv_folds"], cfg["cv_seed"]); res["F_4way_explicit"][0].append(m); res["F_4way_explicit"][1].append(s)
            g_ids = sorted(set(groups[imp])); perm = dict(zip(g_ids, rng.permutation([int(y_cat[groups == g][0]) for g in g_ids])))
            y_sh = np.array([perm[g] for g in groups[imp]])
            m, s = cv_probe(X[imp], y_sh, groups[imp], cfg["cv_folds"], cfg["cv_seed"]); res["F_4way_shuffled_implicit"][0].append(m); res["F_4way_shuffled_implicit"][1].append(s)
            print(f"[{pooling}] layer {layer:2d}  A={res['A_implicit_vs_neutral'][0][-1]:.3f}  B={res['B_explicit_vs_neutral'][0][-1]:.3f}  "
                  f"C={res['C_transfer_explicit_to_implicit'][0][-1]:.3f}  D={res['D_shuffled_control_A'][0][-1]:.3f}  F4={res['F_4way_implicit'][0][-1]:.3f}")
        results[pooling] = {k: {"mean": [round(x, 4) for x in v[0]], "std": [round(x, 4) for x in v[1]]} for k, v in res.items()}

    # --- figures -----------------------------------------------------------------
    run.save_figure(pca_figure(feats["mean"], items, "PCA of mean-pooled residual stream (GPT-2 small, emotion_v1)"), "fig1_pca_mean_pooled")
    for pooling in ("mean", "last"):
        r = results[pooling]
        run.save_figure(line_figure(layers, {
            "A implicit vs neutral": (r["A_implicit_vs_neutral"]["mean"], r["A_implicit_vs_neutral"]["std"]),
            "B explicit vs neutral": (r["B_explicit_vs_neutral"]["mean"], r["B_explicit_vs_neutral"]["std"]),
            "C transfer explicit→implicit": (r["C_transfer_explicit_to_implicit"]["mean"], r["C_transfer_explicit_to_implicit"]["std"]),
            "C transfer implicit→explicit": (r["C_transfer_implicit_to_explicit"]["mean"], r["C_transfer_implicit_to_explicit"]["std"]),
            "D shuffled labels (control)": (r["D_shuffled_control_A"]["mean"], r["D_shuffled_control_A"]["std"]),
            "E token count only (baseline)": (r["E_length_only_A"]["mean"], r["E_length_only_A"]["std"]),
        }, f"Emotional vs neutral: probe balanced accuracy by layer ({pooling}-pooled)", 0.5, "balanced accuracy"), f"fig2_probe_binary_{pooling}")
        run.save_figure(line_figure(layers, {
            "F implicit only": (r["F_4way_implicit"]["mean"], r["F_4way_implicit"]["std"]),
            "F explicit only": (r["F_4way_explicit"]["mean"], r["F_4way_explicit"]["std"]),
            "shuffled labels (control)": (r["F_4way_shuffled_implicit"]["mean"], r["F_4way_shuffled_implicit"]["std"]),
        }, f"4-way emotion category (joy/sadness/anger/fear): probe balanced accuracy by layer ({pooling}-pooled)", 0.25, "balanced accuracy"), f"fig3_probe_4way_{pooling}")

    # --- observations --------------------------------------------------------------
    def best(key, pooling="mean"):
        m = results[pooling][key]["mean"]; i = int(np.argmax(m)); return {"layer": i, "balanced_acc": m[i], "std": results[pooling][key]["std"][i]}
    obs = {
        "n_items": len(items), "length_by_class": length_by_class,
        "best_A_implicit_vs_neutral": best("A_implicit_vs_neutral"),
        "best_B_explicit_vs_neutral": best("B_explicit_vs_neutral"),
        "best_C_transfer_explicit_to_implicit": best("C_transfer_explicit_to_implicit"),
        "best_C_transfer_implicit_to_explicit": best("C_transfer_implicit_to_explicit"),
        "D_shuffled_control_range": [round(min(results["mean"]["D_shuffled_control_A"]["mean"]), 3), round(max(results["mean"]["D_shuffled_control_A"]["mean"]), 3)],
        "E_length_only_A": round(results["mean"]["E_length_only_A"]["mean"][0], 3),
        "best_F_4way_implicit": best("F_4way_implicit"),
        "best_F_4way_explicit": best("F_4way_explicit"),
        "best_A_last_token": best("A_implicit_vs_neutral", "last"),
        "A_implicit_vs_neutral_by_layer_mean_pooled": results["mean"]["A_implicit_vs_neutral"]["mean"],
    }
    run.save_json("results_all", results)
    run.log(**obs)
    run.finish(obs)
    print(json.dumps(obs, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
