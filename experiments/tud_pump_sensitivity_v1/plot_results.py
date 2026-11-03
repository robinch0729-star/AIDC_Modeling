"""Scientific figures for the isolated TUD-informed pump sensitivity."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs'/'tud_pump_sensitivity_v1'
COLORS={'baseline':'#7d8c99','tud_shape_low':'#1d68a8','tud_shape_central':'#008878','tud_shape_high':'#df8429'}
LABELS={'baseline':'Original cubic pump model','tud_shape_low':'TUD-informed: fit 1–24 Mar','tud_shape_central':'TUD-informed: fit 1–18 Mar','tud_shape_high':'TUD-informed: fit 1–12 Mar'}


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.labelsize':11,
        'axes.titleweight':'bold','axes.labelcolor':'#203d4d','text.color':'#203d4d','xtick.color':'#526977',
        'ytick.color':'#526977','axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#91a1aa','grid.color':'#e1e8ed','grid.linewidth':.7,'legend.frameon':False,
        'savefig.facecolor':'white','figure.facecolor':'white','svg.fonttype':'none'})


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=200,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight')
    plt.close(fig)


def shapes():
    definitions=json.loads((OUT/'scenario_definitions.json').read_text(encoding='utf-8'))
    params=pd.read_csv(OUT/'group_shape_parameters.csv')
    a=definitions['anchor']; x=np.linspace(.90,1.18,400)
    qref=a['coil_reference_mw_th']; pref=a['pump_reference_mw']
    original=(.05+.1*(x*qref/25)**3)/pref
    fig,axes=plt.subplots(2,1,figsize=(11.8,8.0),gridspec_kw={'height_ratios':[2.2,1]})
    fig.subplots_adjust(top=.84,bottom=.13,hspace=.44)
    fig.text(.08,.965,'Pump response: original assumption vs TUD-informed shapes',fontsize=17,fontweight='bold')
    fig.text(.08,.928,'Same AIDC reference point; only relative load response is changed',fontsize=11,color='#607582')
    ax=axes[0]
    ax.plot(x,original,lw=2.4,color=COLORS['baseline'],label=LABELS['baseline'])
    for s in definitions['scenarios'][1:]:
        ax.plot(x,1+s['beta']*(x-1),lw=2,color=COLORS[s['id']],
                label=f"{LABELS[s['id']]} (β={s['beta']:.3f})")
    highs=[]
    for s in definitions['scenarios'][1:]:
        sub=params[params.fold==s['source_fold']]
        highs.append(sub.relative_load_max.min())
    ax.axvspan(max(highs),1.18,color='#f1e6de',alpha=.8,zorder=0)
    ax.text(1.132,1.205,'Outside every fit’s\ncommon input range',ha='center',fontsize=10,color='#8a5a37')
    ax.scatter([1],[1],s=35,color='#193f50',zorder=6)
    ax.set(xlim=(.90,1.18),ylim=(.87,1.29),xlabel='Relative cooling load  Q / Qref',ylabel='Relative pump power  P / Pref')
    ax.grid(axis='both'); ax.legend(loc='upper left',fontsize=9)
    ax.set_title('(a) Curves meet at Qref = 18.522 MWth, Pref = 90.664 kW',loc='left',pad=12)
    ax=axes[1]
    for i,s in enumerate(definitions['scenarios'][1:]):
        sub=params[params.fold==s['source_fold']]
        low,high=float(sub.relative_load_min.max()),float(sub.relative_load_max.min())
        ax.plot([low,high],[i,i],lw=8,solid_capstyle='butt',color=COLORS[s['id']])
        ax.text(high+.006,i,f'{high:.3f}',va='center',fontsize=9)
    ax.axvline(a['relative_coil_min'],ls='--',lw=1.3,color='#253f4e')
    ax.axvline(a['relative_coil_max'],ls='--',lw=1.3,color='#253f4e')
    ax.axvspan(a['relative_coil_min'],a['relative_coil_max'],color='#dce5ec',alpha=.35,zorder=0)
    ax.set_yticks(range(3),['Fit 1–24 Mar','Fit 1–18 Mar','Fit 1–12 Mar'])
    ax.set(xlim=(.80,1.20),ylim=(-.6,2.6),xlabel='Relative load (dimensionless)')
    ax.set_title('(b) Common TUD input range across all three loop groups',loc='left',pad=12)
    ax.grid(axis='x')
    fig.text(.08,.035,'Shaded vertical band in (b): AIDC simulated range, 0.917–1.168. About 21–23% of samples exceed a group’s TUD range.\nPeriod-to-period sensitivity cases are not confidence bounds. Normalization does not validate transfer between facilities.',fontsize=9,color='#607582')
    save(fig,'pump_shape_comparison')


def impact():
    definitions=json.loads((OUT/'scenario_definitions.json').read_text(encoding='utf-8'))
    frames={s['id']:pd.read_csv(OUT/f"baseline_{s['id']}.csv") for s in definitions['scenarios']}
    base=frames['baseline']; hours=base.time_h
    fig,axes=plt.subplots(2,1,figsize=(12,8.5),sharex=True)
    fig.subplots_adjust(top=.77,bottom=.16,hspace=.34)
    fig.text(.08,.96,'Effect of pump-shape assumptions on the AIDC baseline',fontsize=17,fontweight='bold')
    fig.text(.08,.923,'Identical IT demand, fan model, COP and storage ratings; no PCC rescaling',fontsize=11,color='#607582')
    handles=[]
    for key,frame in frames.items():
        line,=axes[0].plot(hours,1000*frame.water_pump_mw,color=COLORS[key],lw=1.3,label=LABELS[key])
        handles.append(line)
        if key!='baseline':
            axes[1].plot(hours,1000*(frame.pcc_mw-base.pcc_mw),color=COLORS[key],lw=1.3)
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.08,.903),ncol=2,fontsize=9)
    axes[0].set_title('(a) Chilled-water pump electricity',loc='left',pad=10)
    axes[0].set_ylabel('Pump power (kW)')
    axes[1].set_title('(b) Change in no-storage PCC power',loc='left',pad=10)
    axes[1].axhline(0,color='#80909a',lw=.9)
    axes[1].set(ylabel='Alternative − original (kW)',xlabel='Elapsed AIDC simulation time (h)',xlim=(0,120))
    axes[1].set_xticks(np.arange(0,121,24))
    for ax in axes: ax.grid(axis='both')
    fig.text(.08,.035,'Five-minute simulated averages. TUD’s hourly waveform is not pasted onto the AIDC trace.\nPump heat, chiller electricity, heat-rejection auxiliaries and transformer losses are recalculated consistently.',fontsize=9,color='#607582')
    save(fig,'aidc_pump_pcc_impact')


def diagnostic():
    scores=pd.read_csv(OUT/'thermal_diagnostic_metrics.csv')
    cancellation=pd.read_csv(OUT/'thermal_diagnostic_cancellation.csv')
    folds=['early','middle','late']
    models=['assigned_it','assigned_it_temperature','assigned_it_temperature_heat']
    names=['Assigned IT','Assigned IT + loop temperature','Assigned IT + temperature + heat transfer']
    colors=['#7d8c99','#1d68a8','#008878']
    fig,axes=plt.subplots(2,1,figsize=(11.8,9.0),sharex=True)
    fig.subplots_adjust(top=.75,bottom=.16,hspace=.32)
    fig.text(.08,.96,'Does measured heat-recovery transfer help explain TUD pumps?',fontsize=17,fontweight='bold')
    fig.text(.08,.923,'Same-time explanatory models. Existing March data reused for exploratory forward-time comparisons.',fontsize=10.5,color='#607582')
    x=np.arange(3); width=.23; bars=[]
    for i,(model,label,color) in enumerate(zip(models,names,colors)):
        y=[float(scores[(scores.fold==f)&(scores.model==model)&(scores.group=='total')].mae_kw.iloc[0]) for f in folds]
        z=[float(cancellation[(cancellation.fold==f)&(cancellation.model==model)].sum_group_mae_kw.iloc[0]) for f in folds]
        bc=axes[0].bar(x+(i-1)*width,y,width,label=label,color=color); bars.append(bc)
        axes[1].bar(x+(i-1)*width,z,width,color=color)
        for ax,values in ((axes[0],y),(axes[1],z)):
            for pos,value in zip(x+(i-1)*width,values):
                ax.text(pos,value+.012,f'{value:.3f}',ha='center',fontsize=10)
    fig.legend(handles=bars,labels=names,loc='upper left',bbox_to_anchor=(.08,.901),ncol=1,fontsize=9)
    axes[0].set_title('(a) Error in the sum of pump power',loc='left',pad=10)
    axes[1].set_title('(b) Sum of separate loop-group errors',loc='left',pad=10)
    axes[0].set_ylim(0,.46); axes[1].set_ylim(0,.80)
    for ax in axes:
        ax.set_ylabel('Mean absolute error (kW)'); ax.grid(axis='y'); ax.set_axisbelow(True)
    axes[1].set_xticks(x,['Evaluate 13–18 Mar\nFit 1–12 Mar','Evaluate 19–24 Mar\nFit 1–18 Mar','Evaluate 25–31 Mar\nFit 1–24 Mar'])
    fig.text(.08,.035,'Heat-transfer data improve the middle period, but not the final aggregate error. No causal effect or future-forecast claim.\nHeat recovery is a TUD diagnostic input only: it is not subtracted from AIDC cooling demand or added as a new AIDC plant.',fontsize=9,color='#607582')
    save(fig,'tud_heat_diagnostic')


def main():
    style(); shapes(); impact(); diagnostic()
    print('Saved three scientific figures as PNG and SVG.')


if __name__=='__main__': main()
