"""Reproduce prescribed-slope maps, inverse tables, and theory figures."""
from pathlib import Path
import json,math
import argparse
import numpy as np
import pandas as pd
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from msptc.optics.theory_response import *
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/paper_b_theory'
def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--plots-only',action='store_true',help='Render from existing tables without overwriting numerical records.')
    args=parser.parse_args()
    OUT=args.output_dir
    OUT.mkdir(parents=True,exist_ok=True)
    if args.plots_only:
        plot_figures(pd.read_csv(OUT/'static-map.csv'),pd.read_csv(OUT/'correlation-map.csv'),pd.read_csv(OUT/'inverse-limits.csv'))
        return
    widths=np.unique(np.r_[np.linspace(5.77,8.6,61),7.5]);slopes=np.linspace(0,.008,401)
    rows=[];inverse=[];static=[]
    for w in widths:
        for d in [.07,.08,.09]:
            for sg in [.002,.0025,.003]:
                low,high,gain=response(slopes,static=sg,aperture=w,diameter=d)
                rows.extend({'aperture_m':w,'diameter_mm':d*1000,'static_mrad':sg*1000,'sea_wind_mrad':s*1000,'gamma_sea':lo,'gamma_high':hi,'gain':g} for s,lo,hi,g in zip(slopes,low,high,gain))
                static.append({'aperture_m':w,'diameter_mm':d*1000,'static_mrad':sg*1000,'gamma':float(low[0])})
                for target in [.90,.95,.98]:
                    inv=inverse_limit(target,w,d,sg)
                    lim=inv['local_slope_rad']
                    inverse.append({'aperture_m':w,'diameter_mm':d*1000,'static_mrad':sg*1000,'target':target,**inv,'local_slope_mrad':None if lim is None else lim*1000,'sea_reference_at_high_mrad':None if lim is None else lim/BETA*1000,'compliance_high_rad_pa':None if lim is None else lim/(BETA*Q_SEA)})
    pd.DataFrame(rows).to_csv(OUT/'response-map.csv',index=False)
    inv=pd.DataFrame(inverse);inv.to_csv(OUT/'inverse-limits.csv',index=False)
    st=pd.DataFrame(static);st.to_csv(OUT/'static-map.csv',index=False)
    corr=[]
    for w in [5.77,7.5,8.6]:
        for r in np.linspace(-1,1,81):
            lo,hi,delta=response(slopes,r,aperture=w)
            corr.extend({'aperture_m':w,'r':r,'sea_wind_mrad':s*1000,'gamma_sea':a,'gamma_high':b,'gain':g} for s,a,b,g in zip(slopes,lo,hi,delta))
    cor=pd.DataFrame(corr);cor.to_csv(OUT/'correlation-map.csv',index=False)
    checks=[]
    for w in [5.77,7.5,8.6]:
        f=w/(4*math.tan(math.radians(40)))
        for sg in [.002,.0025,.003]:
            base=float(ray_sigma(sg,0))
            for sw in [0,.001,.008]:
                sig=float(ray_sigma(sg,sw));direct=float(intercept(sig,w))
                adaptive=2/w*quad(lambda x:math.erf(.04/(f+x*x/(4*f))/(math.sqrt(2)*sig)),0,w/2,epsabs=1e-12)[0]
                dim=float(dimensionless(.04/(math.sqrt(2)*f*base),2*sw/base))
                checks.append(max(abs(direct-adaptive),abs(direct-dim)))
    report={'response_rows':len(rows),'width_count':len(widths),'correlation_rows':len(corr),'inverse_rows':len(inv),'infeasible_inverse_rows':int((~inv.feasible).sum()),'equivalence_max_error':max(checks),'beta':BETA,'gain_upper_bound_r_nonnegative':gaussian_gain_bound(BETA),'inverse_95':inverse_limit(.95),'baseline_sigma_rad':float(ray_sigma(.0025,0)),'negative_example':list(map(float,response(.0018623960657382836,-1))),'scope':'Conditional optical response; no structural calibration'}
    (OUT/'theory-checks.json').write_text(json.dumps(report,indent=2))
    plot_figures(st,cor,inv)
    print(json.dumps(report,indent=2))

def plot_figures(st,cor,inv):
    slopes=np.linspace(0,.008,401)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.5,3.5))
    for d,style in zip([70,80,90],['-','--','-.']):
        subset=st[(st.diameter_mm==d)&(st.static_mrad==2.5)]
        ax.plot(subset.aperture_m,subset.gamma,label=f'{d} mm',ls=style)
    ax.set(xlabel=r'Aperture width, $W$ (m)',ylabel=r'Geometric intercept factor, $\gamma$');ax.legend();fig.tight_layout();save(fig,'Figure_01_static')
    fig,axes=plt.subplots(2,3,figsize=(10,6.8),sharey='row')
    for j,w in enumerate([5.77,7.5,8.6]):
        for d,style in zip([.07,.08,.09],['-','--','-.']):
            axes[0,j].plot(slopes*1000,response(slopes,aperture=w,diameter=d)[2],label=f'{d*1000:.0f} mm',ls=style)
        axes[0,j].set(xlabel=r'$s_0$ (mrad)')
        axes[0,j].legend(fontsize=10,loc='lower right')
        sub=cor[cor.aperture_m==w];data=sub.gain.to_numpy().reshape(81,401)
        assert data.min()>=-.02 and data.max()<=.20
        im=axes[1,j].pcolormesh(slopes*1000,np.linspace(-1,1,81),data,shading='auto',cmap='coolwarm',norm=matplotlib.colors.TwoSlopeNorm(vmin=-.02,vcenter=0.,vmax=.20))
        axes[1,j].plot(slopes*1000,-slopes*(1+BETA)/(.005),'k--',lw=1)
        axes[1,j].set(ylim=(-1,1),xlabel=r'$s_0$ (mrad)')
        axes[0,j].text(.04,.92,f'({chr(97+j)})',transform=axes[0,j].transAxes)
        axes[1,j].text(.04,.92,f'({chr(100+j)})',transform=axes[1,j].transAxes)
    axes[0,0].set_ylabel(r'$\Delta\gamma$')
    axes[1,0].set_ylabel(r'Correlation, $r$',labelpad=4)
    fig.subplots_adjust(hspace=.35,wspace=.18,top=.96,bottom=.09,left=.08,right=.85)
    color_axis=fig.add_axes([.90,.12,.013,.30])
    fig.colorbar(im,cax=color_axis,label=r'Signed intercept change, $\Delta\gamma$',ticks=[-.02,0,.05,.10,.15,.20])
    save(fig,'Figure_03_response_correlation')
    fig,axes=plt.subplots(1,3,figsize=(10,3.7),sharey=False)
    for i,(ax,d) in enumerate(zip(axes,[70,80,90])):
        for target,style in zip([.9,.95,.98],['-','--','-.']):
            sub=inv[(inv.diameter_mm==d)&(inv.static_mrad==2.5)&(inv.target==target)]
            ax.plot(sub.aperture_m,sub.local_slope_mrad,label=f'Target {target:.2f}',ls=style)
        ax.set(xlabel=r'Aperture width, $W$ (m)')
        ax.legend(fontsize=10,loc='upper right')
        ax.text(.04,.08,f'({chr(97+i)})',transform=ax.transAxes)
        if i==0:
            ax.set_ylabel(r'Allowable wind-slope SD, $s_{\rm allow}$ (mrad)',labelpad=4)
    fig.tight_layout();save(fig,'Figure_04_inverse')
def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf');fig.savefig(OUT/f'{name}.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
