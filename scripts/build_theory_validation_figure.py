from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/paper_b_theory'
def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    OUT=args.output_dir
    OUT.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(ROOT/'results/paper_b/soltrace/Table_03_soltrace_validation.csv')
    new=pd.read_csv(ROOT/'results/paper_b_theory/soltrace/summary.csv')
    residual=np.r_[old.residual_soltrace_minus_analytical,new.residual]
    ci=np.r_[(old.ci95_high-old.ci95_low)/2,new.ci_halfwidth]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8,3.4))
    ax.errorbar(range(1,13),residual[:12],yerr=ci[:12],fmt='o',ms=4,label='Baseline cases')
    ax.errorbar(range(13,19),residual[12:],yerr=ci[12:],fmt='s',ms=4,label='Targeted paired cases')
    ax.axhline(.002,color='gray',ls='--');ax.axhline(-.002,color='gray',ls='--');ax.axhline(0,color='gray',lw=.6)
    ax.set(xlabel='Registered case number',ylabel='SolTrace minus analytical',xticks=range(1,19),ylim=(-.0025,.0029))
    ax.legend(ncol=2,loc='upper center');fig.tight_layout()
    fig.savefig(OUT/'Figure_02_validation.pdf');fig.savefig(OUT/'Figure_02_validation.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
