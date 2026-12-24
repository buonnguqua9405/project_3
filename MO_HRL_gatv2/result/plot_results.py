"""Rebuild the v8 test figures from the six saved reports. No inference."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
navy, teal, blue, gray, red = "#142F47", "#00776E", "#425D96", "#506780", "#B44227"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":navy,
                     "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":navy,
                     "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False})
names = ["cogent_hard_r30","cogent_hard_r50","cogent_hard_r70",
         "cogent_normal_r50","conus_hard_r50","nsf_hard_r50"]
labels = ["Cogent Hard · 30","Cogent Hard · 50","Cogent Hard · 70",
          "Cogent Normal · 50","CONUS Hard · 50","NSF Hard · 50"]
keys = ["fifo-delay","fifo-balance","small-delay","small-balance",
        "small-delay-stop","small-balance-stop","v8"]
methods = ["FIFO + Min Delay","FIFO + Load Balancing","Small-first + Min Delay",
           "Small-first + Load Balancing","Small-first + Min Delay + STOP",
           "Small-first + Load Balancing + STOP","HRL-GATv2 v8"]
manifest = json.loads((ROOT/"datasets/v1/manifest.json").read_text())["splits"]
data = []
for name in names:
    r = json.loads((ROOT/f"runs/report-v8-ep96-test_{name}.json").read_text())
    model, = r["runs"]
    split = manifest["test_"+name]
    assert model["dataset_sha256"] == r["dataset_sha256"] == split["sha256"]
    assert (model["version"],model["seed"],model["gamma"]) == (8,1,1)
    row = {**r["baselines"],"v8":model}
    for k in keys:
        a = row[k]
        assert [e["seed"] for e in a["episodes"]] == split["seeds"]
        for suffix in ("","_from_20"):
            total = lambda field: sum(e[field+suffix] for e in a["episodes"])
            assert total("requests") == model["requests"+suffix]
            assert np.isclose(total("accepted")/total("requests"),a["ar"+suffix])
    data.append(row)

def page(i,title,subtitle):
    fig = plt.figure(figsize=(12.8,7.5),facecolor="white")
    fig.text(.046,.927,f"TEST   /   {i:02}     •     SFC ADMISSION",color=teal,weight="bold",size=10)
    fig.text(.954,.927,"HRL-GATv2 v8    /    Seed 1    /    Episode 96",ha="right",size=10,color=gray)
    fig.text(.045,.843,title,weight="bold",size=23)
    fig.text(.046,.792,subtitle,color=gray,size=12)
    return fig

def save(fig,name,note):
    fig.add_artist(mpl.lines.Line2D([.046,.954],[.108,.108],color="#D4DFE7",lw=1))
    fig.text(.046,.055,note,size=10,color=gray)
    fig.savefig(OUT/(name+".png"),dpi=300)
    fig.savefig(OUT/(name+".pdf"))
    book.savefig(fig)
    plt.close(fig)

with PdfPages(OUT/"v8_test_figures.pdf") as book:
    main = data[1]
    fig = page(1,"Acceptance ratio on Cogent Hard at rate 50",
               "30 paired test traces   ·   74,947 requests   ·   All 50 slots")
    ax = fig.add_axes([.322,.204,.607,.536])
    order = sorted(range(7),key=lambda i:main[keys[i]]["ar"],reverse=True)
    for y,i in enumerate(order):
        val = 100*main[keys[i]]["ar"]
        color = teal if i==6 else blue if i==5 else "#A7BCCE"
        ax.barh(y,val,height=.62,color=color)
        ax.text(-1,y,methods[i],ha="right",va="center",weight="bold" if i==6 else "normal")
        ax.text(val+.6,y,f"{val:.2f}%",va="center",color=teal if i==6 else navy,weight="bold")
    ax.set(yticks=[],xlim=(0,59),ylim=(6.6,-.6),xlabel="Acceptance ratio (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#E4EBF1")
    ax.tick_params(length=0,pad=6)
    gain = main["v8"]["accepted"]-main["small-balance-stop"]["accepted"]
    save(fig,"01_cogent_hard_r50",f"HRL-GATv2 accepted {gain:,} more requests than Small-first + Load Balancing + STOP across the same 30 traces.")

    for j,metric in enumerate(["ar","ar_from_20"]):
        mat = 100*np.array([[row[k][metric] for row in data] for k in keys])
        fig = page(j+2,"Acceptance ratio across test scenarios" if not j else "Acceptance ratio from slot 20 onward",
                   ("All 50 slots" if not j else "Slots 20–49, retaining allocations from earlier slots")+
                   "   ·   Pooled acceptance ratio (%)   ·   Best in each column outlined")
        ax = fig.add_axes([.315,.17,.64,.5])
        ax.imshow(mat,aspect="auto",cmap=mpl.colors.LinearSegmentedColormap.from_list(
                  "ar",["#F0F5FA","#ACD9D6","#318681","#07424B"]),vmin=15,vmax=85)
        for (i,c),v in np.ndenumerate(mat):
            best = i==mat[:,c].argmax()
            if best:
                ax.add_patch(plt.Rectangle((c-.46,i-.425),.92,.85,fill=False,ec="#ED9D21",lw=2.4))
            ax.text(c,i,f"{v:.2f}",ha="center",va="center",color="white" if v>=57 else "#0B2539",
                    size=12,weight="bold" if best else "normal")
        ax.set_yticks(range(7),methods)
        ax.set_xticks(range(6),[x.replace(" · ","\nRate ") for x in labels],fontsize=9.4)
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=9)
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_minor_locator(mpl.ticker.MultipleLocator(.5))
        ax.tick_params(which="minor",length=0)
        ax.grid(which="minor",color="white",lw=2)
        ax.get_yticklabels()[-1].set_weight("bold")
        ax.get_yticklabels()[-1].set_color(teal)
        save(fig,["02_all_scenarios","03_slots_20_49"][j],
             "Training scenario: Cogent Hard at rate 50. Test size: 30 traces for that scenario and 20 for each other scenario.")

    fig = page(4,"Paired AR gain over the best baseline",
               "Mean within-trace difference in percentage points   ·   95% paired t intervals   ·   Positive values favor HRL-GATv2")
    ax = fig.add_axes([.225,.192,.56,.51])
    ax.axvline(0,color=navy,ls="--",lw=1)
    for i,row in enumerate(data):
        if i%2==0:
            ax.axhspan(i-.47,i+.47,color="#F2F6FA",zorder=-1)
        for j,(metric,color,marker,title) in enumerate([
                ("ar",teal,"o","All slots"),("ar_from_20",blue,"s","Slots 20–49")]):
            ref = max(keys[:-1],key=lambda k:row[k][metric])
            assert ref==("small-balance" if i==5 else "small-balance-stop")
            diff = np.array([100*(a[metric]-b[metric]) for a,b in
                             zip(row["v8"]["episodes"],row[ref]["episodes"])])
            avg = diff.mean()
            ci = t.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
            y = i+.15*(2*j-1)
            ax.errorbar(avg,y,xerr=ci,fmt=marker,color=color,ms=6,capsize=4,lw=2,
                        label=title if not i else None)
            ax.text(4.63,y,f"{avg:+.2f}   [{avg-ci:+.2f}, {avg+ci:+.2f}]",
                    va="center",size=9.5,color=color,clip_on=False)
    ax.set(yticks=range(6),yticklabels=labels,ylim=(5.55,-.55),xlim=(-1.3,4.45))
    ax.tick_params(length=0,pad=9)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
    save(fig,"04_paired_gain","Reference: Small-first + Load Balancing with STOP, except NSF without STOP. Intervals reflect trace variation for one trained seed.")
