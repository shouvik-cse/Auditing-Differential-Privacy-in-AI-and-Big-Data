"""Write LaTeX tables for the paper from results/*.csv -> paper/tables.tex"""
import pandas as pd
m = pd.read_csv("results/main.csv"); sc = pd.read_csv("results/scale.csv")
DS = {"breast_cancer": "Breast Cancer", "digits": "Digits", "synthetic": "Synthetic"}
SET = [("non-private", r"Non-private"), ("weight-decay", r"Weight decay"),
       ("clip-only", r"Clip only ($\sigma{=}0$)"), ("dp-eps16", r"DP-SGD $\varepsilon{=}16$"),
       ("dp-eps4", r"DP-SGD $\varepsilon{=}4$"), ("dp-eps1", r"DP-SGD $\varepsilon{=}1$")]
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Utility and membership leakage (mean over $K{=}16$ target models). AUC, TPR@1\% and TPR@0.1\% FPR are for online LiRA; Loss AUC is the threshold attack of Yeom et al.; $\hat\varepsilon$ is the largest mean empirical leakage estimate over the three attacks ($\delta{=}10^{-5}$, 95\% confidence). Random guessing gives AUC 0.5 and TPR@$x$ = $x$.}",
     r"\label{tab:main}", r"\small", r"\begin{tabular}{llcccccc}", r"\toprule",
     r"Dataset & Training & Test acc. & Loss AUC & LiRA AUC & TPR@1\% & TPR@0.1\% & $\hat\varepsilon$ \\", r"\midrule"]
for ds, dl in DS.items():
    for i, (s, sl) in enumerate(SET):
        r = m[(m.dataset == ds) & (m.setting == s)]
        li, lo = r[r.attack == "lira"].iloc[0], r[r.attack == "loss"].iloc[0]
        e = r.eps_emp.max()
        L.append(f"{dl if i == 0 else ''} & {sl} & {li.test_acc*100:.1f} & {lo.auc:.3f} & {li.auc:.3f} & "
                 f"{li.tpr1*100:.2f}\\% & {li.tpr01*100:.2f}\\% & {e:.2f} \\\\")
    L.append(r"\midrule" if ds != "synthetic" else r"\bottomrule")
L += [r"\end{tabular}", r"\end{table*}", ""]
L += [r"\begin{table}[t]", r"\centering",
      r"\caption{Effect of training-set size on the synthetic task (LiRA, $K{=}8$). $\sigma$ is the noise multiplier needed for the stated $\varepsilon$.}",
      r"\label{tab:scale}", r"\small", r"\begin{tabular}{rlccc}", r"\toprule",
      r"$n$ & Training & $\sigma$ & Test acc. & LiRA AUC \\", r"\midrule"]
names = {"non-private": "Non-private", "dp-eps4": r"DP $\varepsilon{=}4$", "dp-eps1": r"DP $\varepsilon{=}1$"}
for n in sc.n_train.unique():
    for i, (_, r) in enumerate(sc[sc.n_train == n].iterrows()):
        sg = "--" if r.sigma == 0 else f"{r.sigma:.2f}"
        L.append(f"{n if i == 0 else ''} & {names[r.setting]} & {sg} & {r.test_acc*100:.1f} & {r.auc:.3f} \\\\")
    L.append(r"\midrule" if n != sc.n_train.max() else r"\bottomrule")
L += [r"\end{tabular}", r"\end{table}"]
open("paper/tables.tex", "w").write("\n".join(L))
print("\n".join(L))
