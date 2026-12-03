# -*- coding: utf-8 -*-
"""Publication-style English figures for the revised HESS manuscript.

Uses an Okabe-Ito-inspired blue/orange/purple/grey palette; no red-green pair
is used. Every figure is saved as vector PDF and 600 dpi PNG.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import gumbel_r

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures_hess_final"
FORMAL = ROOT / "outputs" / "Formal_comparison_B200_K3000_frozen_quadratic_lambda095"
TRAIN = ROOT / "outputs" / "Hybrid_SR_training_extended_B200_K3000"
REAL = ROOT / "outputs" / "Observed_cases_B200_K3000_quadratic_lambda095"
DATA = ROOT / "data" / "EightCasesRawData.csv"
LINEAR = ROOT / "data" / "linearDemo.csv"
sys.path.insert(0, str(ROOT / "tcev_benchmark_v4"))
from estimators import cdf, ppf, rvs
from tcev_revision_simulation import SCENARIO_SETS

plt.rcParams.update({"font.family": "Arial", "font.size": 8,
                     "axes.labelsize": 8.5, "axes.titlesize": 9,
                     "legend.fontsize": 7, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.grid": False})

COL = {"IML": "#0072B2", "MOF": "#E69F00", "H": "#CC79A7", "Gumbel": "#4D4D4D",
       "Uniform": "#0072B2", "Linear": "#56B4E9", "Quadratic": "#CC79A7", "Exponential": "#E69F00",
       "Truth": "#202020", "Empirical": "#202020"}
PERIODS = np.array([5, 10, 20, 50, 100, 200.0])
PALE_BLUE = LinearSegmentedColormap.from_list(
    "pale_blue", ["#FFFFFF", "#F7FAFC", "#EFF6FA", "#E2EEF5", "#C9DFEC"])


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=.7, colors="#222222")
    ax.grid(False)


def panel(ax, label):
    # Put the panel tag outside the plotting field, at the upper-left corner,
    # so it never hides a heatmap cell value or a plotted observation.
    ax.text(-.012, 1.015, f"({label})", transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold", zorder=20, clip_on=False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def load_cases():
    primary = pd.read_csv(DATA); linear = pd.read_csv(LINEAR, header=None)
    cases = {c: primary[str(c)].dropna().to_numpy(float) for c in range(1, 7)}
    cases.update({7: linear.iloc[:, 0].dropna().to_numpy(float), 8: linear.iloc[:, 1].dropna().to_numpy(float),
                  9: primary["7"].dropna().to_numpy(float), 10: primary["8"].dropna().to_numpy(float)})
    return cases


def fig01_workflow():
    # Journal figure: the caption carries the explanation; the drawing itself
    # shows only the essential, reproducible sequence of operations.
    fig, ax = plt.subplots(figsize=(7.15, 1.85))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")

    def box(x, y, w, h, title, detail):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.004",
                               linewidth=.7, edgecolor="#3A3A3A", facecolor="#F7F8F8")
        ax.add_patch(patch)
        ax.text(x+w/2, y+h*.62, title, ha="center", va="center", fontsize=7.3,
                color="#1F1F1F", fontweight="bold")
        ax.text(x+w/2, y+h*.31, detail, ha="center", va="center", fontsize=5.7,
                color="#303030", linespacing=1.14)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=.85, color="#3A3A3A"))

    box(.025, .27, .212, .46, "Data preparation",
        "Annual maxima\nWeibull positions")
    box(.275, .27, .212, .46, "Initialization",
        "Two-segment probability fit\nTCEV starting vector")
    box(.525, .27, .212, .46, "TCEV estimation",
        "TCEV-IML; TCEV-MOF\nSR-MWS-H")
    box(.775, .27, .200, .46, "Evaluation",
        "Independent configuration\nReturn levels and bootstrap")
    arr(.237, .50, .275, .50); arr(.487, .50, .525, .50); arr(.737, .50, .775, .50)
    save(fig, "Fig01_workflow")


def fig02_weights():
    p = np.linspace(.01, .99, 200)
    weights = {"Uniform": np.ones_like(p), "Linear": p, "Quadratic": p**2, "Exponential": np.exp(3*p)}
    fig, ax = plt.subplots(figsize=(3.55, 2.65))
    for name, values in weights.items():
        values = values / np.mean(values)
        ax.plot(p, values, lw=2, label=name, color=COL[name])
    style(ax); ax.set(xlabel="Empirical non-exceedance probability", ylabel="Normalized weight", xlim=(0,1))
    ax.legend(frameon=False, ncol=2, loc="upper left"); save(fig, "Fig02_weighting_schemes")


def fig03_training():
    d = pd.read_csv(TRAIN / "configuration_selection_summary.csv")
    weights = ["uniform", "linear", "quadratic", "exponential"]; lams = [.25,.5,.75]
    z = d.pivot(index="weighting", columns="lambda_value", values="selection_score_mean_Q10_Q100_RRMSE").reindex(index=weights, columns=lams)
    fail = d.pivot(index="weighting", columns="lambda_value", values="failure_rate").reindex(index=weights, columns=lams)
    fig, ax = plt.subplots(figsize=(4.25, 3.15)); im=ax.imshow(z, cmap=PALE_BLUE, aspect="auto")
    ax.set(xticks=range(3), xticklabels=["0.25","0.50","0.75"], yticks=range(4), yticklabels=[x.title() for x in weights], xlabel="Likelihood weight, λ", ylabel="Weighting scheme")
    for i in range(4):
        for j in range(3):
            mark=" *" if (weights[i]=="quadratic" and lams[j]==.75) else ""
            ax.text(j,i,f"{z.iloc[i,j]:.3f}\n({fail.iloc[i,j]:.1%}){mark}",ha="center",va="center",
                    color="#222222",fontsize=7, fontweight="bold" if mark else "normal")
    cb=fig.colorbar(im, ax=ax, fraction=.048,pad=.04); cb.set_label("Mean Q10–Q100 RRMSE")
    # The caption in the manuscript supplies the figure title and explains the
    # cell labels; keeping the panel title out of the artwork avoids duplicate
    # title text above the final journal figure.
    save(fig, "Fig03_independent_configuration_training")


def fig04_truth_scenarios():
    truths = SCENARIO_SETS["method_independent_factorial_v1"]
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.1), constrained_layout=True)
    for ax, (label, par) in zip(axes.flat, truths.items()):
        grid=np.linspace(0,330,500); F=cdf(grid,par); qs=ppf(1-1/PERIODS,par)
        ax.plot(grid,F,color=COL["Truth"],lw=2); ax.scatter(qs,1-1/PERIODS,color=COL["H"],s=22,zorder=3)
        style(ax); ax.set(title=label.replace("_"," "),xlabel="Annual maximum",ylabel="Non-exceedance probability",ylim=(0,1.02))
    # Figure-level titles are intentionally omitted: HESS captions carry that
    # information outside the artwork.
    save(fig,"Fig04_known_truth_TCEV_scenarios")


def fig05_simulation_examples():
    attempts=pd.read_csv(FORMAL / "formal_simulation_attempts.csv",low_memory=False)
    truths=SCENARIO_SETS["method_independent_factorial_v1"]; names=list(truths)
    methods={"TCEV-IML":("IML",COL["IML"]),"TCEV-MOF":("MOF",COL["MOF"]),"SR-MWS-H":("SR-MWS-H–Quadratic",COL["H"])}
    fig, axes=plt.subplots(2,2,figsize=(7.15,5.2),constrained_layout=True)
    for ii,(ax,sc) in enumerate(zip(axes.flat,names)):
        n,rep=100,0; truth=truths[sc]; rng=np.random.default_rng(np.random.SeedSequence([20261129,ii,n,rep])); x=np.sort(rvs(truth,n,rng)); p=np.arange(1,n+1)/(n+1); grid=np.linspace(x.min()-.05*np.ptp(x),x.max()+.1*np.ptp(x),450)
        ax.scatter(x,p,c="black",s=10,label="Weibull positions",zorder=4)
        ax.plot(grid,cdf(grid,truth),color=COL["Truth"],lw=1.9,ls="--",label="True TCEV")
        subset=attempts[(attempts.scenario==sc)&(attempts.n==n)&(attempts.replicate==rep)]
        for method,(lab,color) in methods.items():
            row=subset[(subset.method==method)&(subset.usable==True)]
            if len(row):
                r=row.iloc[0]; par=np.array([r.alpha1_hat,r.beta1_hat,r.alpha2_hat,r.beta2_hat],float); ax.plot(grid,cdf(grid,par),lw=1.5,color=color,label=lab)
        style(ax); panel(ax,chr(97+ii)); ax.set(title=sc.replace("_"," "),xlabel="Annual maximum",ylabel="F(x)",ylim=(-.02,1.02))
        if ii==0: ax.legend(frameon=False,fontsize=6.3,loc="lower right")
    save(fig,"Fig05_representative_simulated_CDF_fits")


def heatmap(data, value, title, filename, formatter):
    # TCEV-L-moments is not part of the revised manuscript experiment and is
    # therefore deliberately excluded from every final performance figure.
    methods=["TCEV-IML","TCEV-MOF","SR-MWS-unweighted","SR-MWS-linear",
             "SR-MWS-quadratic","SR-MWS-exponential",
             "SR-MWS-H"]
    method_labels=["TCEV–IML", "TCEV–MOF", "SR-MWS-H–Uniform", "SR-MWS-H–Linear",
                   "SR-MWS-H–Quadratic", "SR-MWS-H–Exponential",
                   "SR-MWS-H–Quadratic (λ = 0.75)"]
    scenarios=list(SCENARIO_SETS["method_independent_factorial_v1"]); ns=[30,50,100,200]
    relevant=data[data.method.isin(methods)][value].to_numpy(float)
    vmin, vmax=np.nanmin(relevant),np.nanmax(relevant)
    # A deliberately pale sequential scale keeps every cell label readable.
    margin=(vmax-vmin)*.04 if vmax>vmin else .01
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.1),constrained_layout=True)
    for ax,sc,label in zip(axes.flat,scenarios,"abcd"):
        z=data[data.scenario==sc].pivot(index="method",columns="n",values=value).reindex(index=methods,columns=ns)
        im=ax.imshow(z,cmap=PALE_BLUE,aspect="auto",vmin=vmin-margin,vmax=vmax+margin)
        ax.set(xticks=range(4),xticklabels=ns,yticks=range(7),yticklabels=method_labels,xlabel="Sample size, n")
        ax.tick_params(axis="y", labelsize=5.5)
        panel(ax,label); ax.set_title(sc.replace("_"," "))
        for i in range(7):
            for j in range(4):
                v=z.iloc[i,j]; ax.text(j,i,"–" if not np.isfinite(v) else formatter(v),ha="center",va="center",fontsize=5.7,color="#1F2933")
    cb=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.025,pad=.02); cb.set_label(title); save(fig,filename)


def fig06_07_performance():
    d=pd.read_csv(FORMAL / "formal_simulation_return_level_metrics.csv")
    heatmap(d,"Q100_RRMSE","Q100 relative RMSE (method-specific usable fits)","Fig06_Q100_RRMSE_heatmap",lambda x:f"{x:.2f}")
    heatmap(d,"failure_rate","Numerical failure rate","Fig07_failure_rate_heatmap",lambda x:f"{x:.0%}")


def fig08_real_cdf():
    cases=load_cases(); fits=pd.read_csv(REAL/"real_case_original_refits.csv")
    fig,axes=plt.subplots(5,2,figsize=(7.15,12.3),constrained_layout=True)
    for ax,case,label in zip(axes.flat,range(1,11),list("abcdefghij")):
        x=np.sort(cases[case]); p=np.arange(1,len(x)+1)/(len(x)+1); grid=np.linspace(x.min()-.05*np.ptp(x),x.max()+.15*np.ptp(x),500)
        ax.scatter(x,p,c="black",s=7,zorder=4,label="Weibull positions")
        subset=fits[(fits.case==case)&(fits.usable==True)]
        for _,r in subset.iterrows():
            if r.method=="TCEV-IML": color,lab=COL["IML"],"TCEV–IML"
            elif r.method=="TCEV-MOF": color,lab=COL["MOF"],"TCEV–MOF"
            elif r.method=="SR-MWS-H": color,lab=COL["H"],"SR-MWS-H–Quadratic"
            else: color,lab=COL["Gumbel"],"Gumbel MLE"
            curve=gumbel_r.cdf(grid,loc=r["loc"],scale=r["scale"]) if r.method=="Gumbel-MLE" else cdf(grid,np.array([r.alpha1,r.beta1,r.alpha2,r.beta2],float))
            ax.plot(grid,curve,color=color,lw=1.4,label=lab)
        style(ax); panel(ax,label); name=f"Case {case}" + (" (Espumoso)" if case==7 else " (Passo Bela Vista)" if case==8 else "")
        ax.set(title=f"{name}, n={len(x)}",xlabel="Annual maximum",ylabel="F(x)",ylim=(-.02,1.02))
        ax.legend(frameon=False,fontsize=5.5,loc="lower right")
    save(fig,"Fig08_observed_case_empirical_CDF_fits")


def fig09_bootstrap_q100():
    d=pd.read_csv(REAL/"bootstrap_return_level_intervals.csv")
    fig,axes=plt.subplots(5,2,figsize=(7.15,9.5),constrained_layout=True)
    for ax,case,label in zip(axes.flat,range(1,11),list("abcdefghij")):
        s=d[d.case==case].copy(); y=np.arange(len(s))
        for yy,(_,r) in zip(y,s.iterrows()):
            method=r.method; color=COL["H"] if method=="SR-MWS-H" else COL["MOF"] if method=="TCEV-MOF" else COL["IML"] if method=="TCEV-IML" else COL["Gumbel"]
            if not np.all(np.isfinite([r.Q100_original, r.Q100_CI95_lower, r.Q100_CI95_upper])):
                continue
            ax.errorbar(r.Q100_original,yy,xerr=[[r.Q100_original-r.Q100_CI95_lower],[r.Q100_CI95_upper-r.Q100_original]],fmt="o",ms=4,color=color,capsize=2)
        labels=[]
        for method in s.method:
            labels.append({"TCEV-IML":"TCEV–IML", "TCEV-MOF":"TCEV–MOF", "SR-MWS-H":"SR-MWS-H–Q", "Gumbel-MLE":"Gumbel MLE"}.get(method, method))
        style(ax); panel(ax,label); ax.set(yticks=y,yticklabels=labels,xlabel="Q100 estimate with bootstrap 95% interval",title=f"Case {case}")
        ax.tick_params(axis="y", labelsize=5.8)
    save(fig,"Fig09_observed_Q100_bootstrap_intervals")


def fig10_cases78():
    cases=load_cases(); fits=pd.read_csv(REAL/"real_case_original_refits.csv"); boot=pd.read_csv(REAL/"bootstrap_return_level_intervals.csv")
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.4),constrained_layout=True)
    for row,case in enumerate((7,8)):
        x=np.sort(cases[case]); p=np.arange(1,len(x)+1)/(len(x)+1); grid=np.linspace(x.min()-.05*np.ptp(x),x.max()+.15*np.ptp(x),500)
        ax=axes[row,0]; ax.scatter(x,p,c="black",s=12,zorder=4,label="Weibull positions")
        for _,r in fits[(fits.case==case)&(fits.usable==True)].iterrows():
            color=COL["Gumbel"] if r.method=="Gumbel-MLE" else COL["MOF"] if r.method=="TCEV-MOF" else COL["H"] if r.method=="SR-MWS-H" else COL["IML"]
            curve=gumbel_r.cdf(grid,loc=r["loc"],scale=r["scale"]) if r.method=="Gumbel-MLE" else cdf(grid,np.array([r.alpha1,r.beta1,r.alpha2,r.beta2],float))
            ax.plot(grid,curve,lw=1.6,color=color,label=r.method.replace("SR-MWS-H","SR-MWS-H–Q"))
        style(ax); panel(ax,"ac"[row]); ax.set(title=f"Case {case}: empirical CDF",xlabel="Annual maximum",ylabel="F(x)",ylim=(-.02,1.02)); ax.legend(frameon=False,fontsize=5.7,loc="lower right")
        ax=axes[row,1]
        for _,r in boot[boot.case==case].iterrows():
            color=COL["Gumbel"] if r.method=="Gumbel-MLE" else COL["MOF"] if r.method=="TCEV-MOF" else COL["H"] if r.method=="SR-MWS-H" else COL["IML"]
            q=np.array([r[f"Q{int(t)}_original"] for t in PERIODS]); lo=np.array([r[f"Q{int(t)}_CI95_lower"] for t in PERIODS]); hi=np.array([r[f"Q{int(t)}_CI95_upper"] for t in PERIODS])
            ax.plot(PERIODS,q,lw=1.5,marker="o",ms=3,color=color,label=r.method.replace("SR-MWS-H","SR-MWS-H–Q")); ax.fill_between(PERIODS,lo,hi,color=color,alpha=.12)
        style(ax); panel(ax,"bd"[row]); ax.set_xscale("log"); ax.set_xticks(PERIODS); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.set(title=f"Case {case}: return levels",xlabel="Return period, T (years)",ylabel="Annual maximum"); ax.legend(frameon=False,fontsize=5.7,loc="lower right")
    save(fig,"Fig10_cases7_8_Gumbel_TCEV_comparison")


def fig11_case1_audit():
    cases=load_cases(); x=np.sort(cases[1]); p=np.arange(1,len(x)+1)/(len(x)+1); archived=np.array([.063,39.419,.0216,-11.291]); fits=pd.read_csv(REAL/"real_case_original_refits.csv")
    grid=np.linspace(x.min()-.05*np.ptp(x),x.max()+.2*np.ptp(x),500); y=-np.log(-np.log(p)); line=np.polyfit(x,y,1)
    fig,axes=plt.subplots(1,2,figsize=(7.15,3.0),constrained_layout=True)
    axes[0].scatter(x,y,c="black",s=15,label="Weibull positions"); axes[0].plot(grid,np.polyval(line,grid),color=COL["Gumbel"],lw=1.8,label="Single linear regression"); style(axes[0]); panel(axes[0],"a"); axes[0].set(xlabel="Annual maximum",ylabel="−ln[−ln(F̂)]",title="Transformed empirical positions"); axes[0].legend(frameon=False,loc="lower right")
    ax=axes[1]; ax.scatter(x,p,c="black",s=15,zorder=4,label="Weibull positions"); ax.plot(grid,cdf(grid,archived),color=COL["Gumbel"],lw=1.8,label="Archived Table 1 parameters")
    for method,color,lab in [("TCEV-MOF",COL["MOF"],"TCEV–MOF refit"),("SR-MWS-H",COL["H"],"SR-MWS-H–Quadratic refit")]:
        r=fits[(fits.case==1)&(fits.method==method)&(fits.usable==True)].iloc[0]; ax.plot(grid,cdf(grid,np.array([r.alpha1,r.beta1,r.alpha2,r.beta2],float)),color=color,lw=1.8,label=lab)
    style(ax); panel(ax,"b"); ax.set(xlabel="Annual maximum",ylabel="F(x)",ylim=(-.02,1.02),title="Parameter–curve consistency audit"); ax.legend(frameon=False,fontsize=6.1,loc="lower right")
    save(fig,"Fig11_case1_parameter_curve_audit")


if __name__ == "__main__":
    fig01_workflow(); fig02_weights(); fig03_training(); fig04_truth_scenarios(); fig05_simulation_examples(); fig06_07_performance(); fig08_real_cdf(); fig09_bootstrap_q100(); fig10_cases78(); fig11_case1_audit()
    print(f"Saved HESS-style figures to {OUT}")
