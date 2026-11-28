"""Package the exact IT inputs used by the five dispatch scenarios, not net imports."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]/'outputs'
OUT=ROOT/'workload_flex_114_v1'
SOURCES=[('S0','fixed_instance_profiles_v1','baseline','Original','#172f43'),
         ('S1','fixed_instance_profiles_v1','low','Requests -20%','#077e8a'),
         ('S2','fixed_instance_profiles_v1','high','Requests +20%','#c34537'),
         ('S3','time_weighted_profiles_v1','peak_emphasis','Afternoon concentration','#9f4c88'),
         ('S4','time_weighted_profiles_v1','peak_attenuation','Afternoon dispersion','#3865a3')]


def main():
    base=pd.read_csv(OUT/'S0/baseline/schedule_and_ac_5min.csv')
    pack=base[['timestamp_utc','tariff_timestamp_kst']].copy()
    pack.columns=['source_interval_start_utc','simulated_interval_start_kst']
    pack['interval_minutes']=5
    metrics=[]
    for s,folder,name,label,color in SOURCES:
        raw=pd.read_csv(ROOT/folder/'profiles_5min.csv'); raw=raw[raw.scenario==name].reset_index(drop=True)
        assert len(raw)==1438 and raw.interval_s.eq(300).all()
        assert pd.to_datetime(pack.source_interval_start_utc,utc=True).equals(pd.to_datetime(raw.interval_start_utc,utc=True))
        f=(ROOT/'cooling_operating_sensitivity_v1/baseline' if s=='S0' else OUT/s/'physics')/'baseline_5min.csv'
        np.testing.assert_allclose(raw.it_power_mw,pd.read_csv(f).it_mw,rtol=0,atol=1e-8)
        pack[s+'_it_mw']=raw.it_power_mw
        metrics.append(dict(scenario=s,mean_mw=raw.it_power_mw.mean(),peak_mw=raw.it_power_mw.max(),
            it_energy_mwh=raw.it_power_mw.sum()/12,code_requests=int(raw.code_offered_requests.sum()),
            chat_requests=int(raw.conversation_offered_requests.sum())))
    df=pd.DataFrame(metrics)
    for s in ('S3','S4'):
        for k in ('code_requests','chat_requests'):
            assert int(df.loc[df.scenario==s,k].iloc[0])==int(df.loc[df.scenario=='S0',k].iloc[0])
    pack.to_csv(OUT/'it_profiles_5min.csv',index=False,encoding='utf-8-sig');df.to_csv(OUT/'it_profiles_summary.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(2,2,figsize=(10.7,5.55),gridspec_kw={'width_ratios':[2,1]},layout='constrained')
    h=np.arange(len(pack))/12; times=pd.to_datetime(pack.simulated_interval_start_kst)
    mask=(times.dt.day==14)&(times.dt.hour>=13)&(times.dt.hour<21); x=times[mask].dt.hour+times[mask].dt.minute/60
    for ri,group in enumerate(([0,1,2],[0,3,4])):
        for j in group:
            s,_,_,label,color=SOURCES[j]; v=pack[s+'_it_mw']
            for c,ax in enumerate(axes[ri]):
                ax.plot(h if c==0 else x,v if c==0 else v[mask],lw=1.35 if j else 1.85, label=f'{s}  {label}',color=color,zorder=3 if j==0 else 2)
        for c,ax in enumerate(axes[ri]):
            ax.grid(axis='y',color='#e2e8ec');ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False);ax.set_ylim(15.4,21.25)
            if c==0:ax.set_xlim(0,120);ax.set_xticks(range(0,121,24));ax.set_ylabel('IT power (MW)');ax.legend(loc='upper left',frameon=False,ncol=3,fontsize=8)
            else:ax.set_xlim(13,21);ax.set_xticks([13,14,16,18,20,21]);ax.axvspan(14,20,color='#dfe7ec',alpha=.42,zorder=0)
    axes[0,0].set_title('Five-day profile | request volume',loc='left',weight='bold');axes[1,0].set_title('Five-day profile | same total requests, different timing',loc='left',weight='bold')
    axes[0,1].set_title('May 14 | request window shaded',loc='left',weight='bold');axes[1,1].set_title('May 14 | request window shaded',loc='left',weight='bold')
    axes[1,0].set_xlabel('Elapsed hours');axes[1,1].set_xlabel('Simulated local hour');fig.savefig(OUT/'it_profiles.png',dpi=190);plt.close(fig)
    print(df.to_string(index=False))


if __name__=='__main__': main()
