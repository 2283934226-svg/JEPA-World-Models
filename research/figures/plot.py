"""Rebuild the README's 4B, 4C and 4F-2 figures with python3 research/figures/plot.py."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parent
EXP = OUT.parents[1] / "experiments"
FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
BOLD = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
NAVY, TEAL, RUST, MUTED = "#12354c", "#007e71", "#bc512b", "#53748c"
plt.rcParams.update({"text.color": NAVY, "xtick.color": MUTED, "ytick.color": NAVY,
                     "font.size": 11, "figure.facecolor": "white"})

def load(path):
    with (EXP / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def chart(title, models, headings, note, widths=(1,1)):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.55), gridspec_kw={"width_ratios":widths})
    fig.subplots_adjust(left=.14, right=.954, top=.725, bottom=.214, wspace=.37)
    fig.text(.042,.877,title,fontproperties=BOLD,fontsize=18)
    fig.text(.042,.055,note,color=MUTED,fontproperties=FONT,fontsize=11)
    for ax, heading in zip(axes, headings):
        ax.set_title(heading, loc="left", fontproperties=FONT, fontsize=13.5,pad=13)
        ax.set_yticks(range(len(models)),models,fontproperties=FONT,fontsize=11.5)
        ax.set_ylim(len(models)-.48,-.52)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce7ed",linewidth=.8)
        ax.spines[:].set_visible(False)
    return fig, axes

def bars(ax, values, colors, max_x, digits, suffix=""):
    ax.set_xlim(0,max_x)
    for i,(x,c) in enumerate(zip(values,colors)):
        ax.barh(i,x,color=c,height=.54)
        ax.text(x+max_x*.018,i,f"{x:.{digits}f}"+suffix,va="center",color=c,fontsize=11,weight="bold")

def intervals(ax, data, low, high, digits, by_sign=False):
    ax.set_xlim(low,high)
    ax.axvline(0,color=MUTED,lw=1.2)
    for i,(v,l,h) in enumerate(data):
        assert l<=v<=h
        color=(TEAL if v>0 else RUST) if by_sign else NAVY
        ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt="o",color=color,lw=1.9,capsize=4,ms=7)
        ax.text(v,i-.245,f"{v:+.{digits}f}" if v else f"{v:.{digits}f}",ha="center",va="center",color=color,fontsize=10.5,
                bbox={"facecolor":"white","edgecolor":"none","pad":.4})

def finish(fig,name):
    fig.savefig(OUT / (name+".png"),dpi=150)
    plt.close(fig)

def active():
    rows=load("04b_active/scores.csv")
    keys=["farthest","JEPA","MLP","GRU","fixed5","unchanged"]
    def avg(k):
        return [mean(float(r[k]) for r in rows if r["model"]==m) for m in keys]
    fig,(a,b)=chart("4B    /    相同运动历史下，怎样让两个滑块分得最开？",
        ["最大力变化","JEPA","MLP","GRU","固定 5 N","保持原力"],
        ["选中最优外力的比例（%）","实际平均间距（mm）"],
        "留出 120 对滑块   ·   网络取三个种子的均值   ·   最大力变化规则选择与初始外力相差最大的候选力。")
    colors=[TEAL,NAVY,NAVY,NAVY,RUST,MUTED]
    bars(a,[x*100 for x in avg("optimal")],colors,121,2,"%")
    bars(b,avg("gap_mm"),colors,15.6,3)
    a.set_xticks(range(0,101,20));b.set_xticks(range(0,15,2))
    finish(fig,"4b")

def factorial():
    rows=load("04c_factorial/effects.csv")
    def values(metric,scale):
        data=[]
        for m in ["MLP","GRU"]:
            r,=[r for r in rows if r["metric"]==metric and r["contrast"]==f"{m}+JEPA minus {m}"]
            data.append([float(r[k])*scale for k in ("mean","pair_lo","pair_hi")])
        return data
    fig,(a,b)=chart("4C    /    加入 JEPA 辅助目标后，选力和预测怎样变化？",
        ["MLP","GRU"],["最优命中率变化（百分点）   正值更好","位移差平均绝对误差变化（mm）   负值更好"],
        "同一骨干下，加入 JEPA 后减去加入前   ·   120 对滑块，三个种子   ·   横线为按场景配对重采样的 95% 区间。")
    intervals(a,values("optimal",100),-1.2,2.85,2)
    intervals(b,values("gap_mae",1),-.02,.09,4)
    finish(fig,"4c")

def diagnosis():
    rows=[r for r in load("04f2_diagnosis/summary.csv") if r["arm"]=="std"]
    assert [r["model"] for r in rows]==["MLP","MLP-JEPA","GRU","GRU-JEPA","10NN"]
    fig,(a,b)=chart("4F-2    /    试探响应与当前世界匹配，模型就能选得更好吗？",
        [r["model"] for r in rows],
        ["匹配响应时的选力损失（mm）   越低越好","互换响应的损失 − 匹配响应的损失（mm）"],
        "200 组开发场景   ·   使用标准化输入   ·   右图正值表示匹配有益，横线为按孪生组配对重采样的 95% 区间。",(.91,1.09))
    bars(a,[float(r["P"]) for r in rows],[NAVY]*4+[TEAL],.65,4)
    intervals(b,[[float(r[k]) for k in ("U","U_low","U_high")] for r in rows],-.10,.28,4,True)
    finish(fig,"4f2")

if __name__=="__main__":
    active()
    factorial()
    diagnosis()
