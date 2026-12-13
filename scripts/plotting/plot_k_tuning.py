# Data transcribed from appendixB_k_tuning_2x2_600dpi.png (original supplement).
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv
import argparse
from pathlib import Path
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':8.5,'pdf.fonttype':42,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8})
parser=argparse.ArgumentParser(description='Redraw Fig. 7 from values transcribed from the original figure.')
parser.add_argument('--output',default='outputs/k_tuning.pdf')
args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
D={}
with (root/'results/k_tuning_transcribed.csv').open(newline='',encoding='utf-8') as handle:
    rows=list(csv.DictReader(handle))
for lang in ('bn','hi','ml','ha'):
    selected=sorted((r for r in rows if r['language']==lang),key=lambda r:int(r['k']))
    assert [int(r['k']) for r in selected]==[1,4,8,16]
    D[lang]=([float(r['Fusion']) for r in selected],[float(r['VISTA']) for r in selected])
fig,axs=plt.subplots(1,4,figsize=(6.5,1.55)); x=np.arange(4)
for ax,(lang,(f,v)) in zip(axs.flat,D.items()):
    lo=min(f+v)-.22;hi=max(f+v)+.22
    for y,col,mark,label in [(f,'#527e79','o','Fusion'),(v,'#78934e','s','VISTA')]:
        ax.plot(x,y,marker=mark,ms=3.5,lw=1.1,color=col,label=label)
    ax.set_title(lang,fontsize=9,pad=2); ax.locator_params(axis='y',nbins=4); ax.set_xticks(x,['1','4','8','16']);ax.set_xlim(-.24,3.24);ax.set_ylim(lo,hi);ax.grid(axis='y',alpha=.23);ax.spines[['top','right']].set_visible(False);ax.set_ylabel('Avg' if lang=='bn' else '');ax.tick_params(length=2,pad=2)
for ax in axs: ax.set_xlabel('$k$',labelpad=1)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.01),fontsize=9)
fig.subplots_adjust(left=.075,right=.985,bottom=.24,top=.72,wspace=.48)
output=Path(args.output)
output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(output)
