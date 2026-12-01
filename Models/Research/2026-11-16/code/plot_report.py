import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import final_report

def main():
    report=json.loads((final_report.OUT/'evaluation.json').read_text());seasons=report['evaluation_seasons']
    baseline=report['metrics'][report['baseline']];primary=report['metrics'][report['primary_strategy']]
    x=np.arange(len(seasons))
    fig,ax=plt.subplots(figsize=(11,5.4),dpi=150)
    fig.patch.set_facecolor('white');ax.set_facecolor('white')
    ax.plot(x,[100*baseline['per_season'][s]['accuracy'] for s in seasons],marker='o',linewidth=2.2,color='#17324D',label=f'Original ratings + form ({baseline["accuracy"]:.1%} overall)')
    ax.plot(x,[100*primary['per_season'][s]['accuracy'] for s in seasons],marker='o',linewidth=2.2,color='#268B8A',label=f'Frozen research strategy ({primary["accuracy"]:.1%} overall)')
    ax.axhline(60,color='#8B9298',linestyle='--',linewidth=1.3,label='60% target')
    ax.set_xticks(x,seasons);ax.set_ylim(44,63);ax.set_ylabel('Accuracy (%)');ax.set_title('Same matches, six later evaluation seasons',loc='left',fontsize=15,pad=18,color='#17324D')
    ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color('#CDD6DF')
    ax.grid(axis='y',alpha=.22);ax.legend(loc='lower left',frameon=False,fontsize=9)
    for i,s in enumerate(seasons):
        a=100*baseline['per_season'][s]['accuracy'];b=100*primary['per_season'][s]['accuracy']
        ax.annotate(f'{a:.1f}',(i,a),xytext=(0,-16 if a<b else 9),textcoords='offset points',ha='center',fontsize=8,color='#17324D')
        ax.annotate(f'{b:.1f}',(i,b),xytext=(0,9 if b>=a else -16),textcoords='offset points',ha='center',fontsize=8,color='#268B8A')
    fig.text(.085,.015,'All 380 matches per season. Research strategy fixed before this session’s evaluation. Historical rating dates remain unverified.',fontsize=8,color='#586875')
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(final_report.OUT/'accuracy_by_season.png',bbox_inches='tight');plt.close(fig)
    print('Saved accuracy_by_season.png')

if __name__=='__main__':main()
