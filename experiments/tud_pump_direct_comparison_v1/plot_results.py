"""Measured-pump comparisons. Figures do not imply AIDC transfer validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/tud_pump_direct_comparison_v1'
FOLDS = ('early', 'middle', 'late')
MODELS = ('constant', 'cubic_fit', 'linear_fit')
COLORS = {'original_fixed':'#7e8d99', 'constant':'#b68b49', 'cubic_fit':'#2369ac', 'linear_fit':'#008978'}
LABELS = {'original_fixed':'Original coefficients (unscaled)', 'constant':'Training-mean constant',
          'cubic_fit':'Refitted cubic form', 'linear_fit':'Refitted linear form'}
PERIODS = {'early':'Evaluate 13–18 Mar\nFit 1–12 Mar', 'middle':'Evaluate 19–24 Mar\nFit 1–18 Mar',
           'late':'Evaluate 25–31 Mar\nFit 1–24 Mar'}
CUTOFF = {'early':'2025-03-13','middle':'2025-03-19','late':'2025-03-25'}
END = {'early':'2025-03-19','middle':'2025-03-25','late':'2025-04-01'}


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
        'axes.labelsize':11,'axes.titleweight':'bold','axes.labelcolor':'#203d4d','text.color':'#203d4d',
        'xtick.color':'#526977','ytick.color':'#526977','axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#91a1aa','grid.color':'#e1e8ed','grid.linewidth':.7,'legend.frameon':False,
        'savefig.facecolor':'white','figure.facecolor':'white','svg.fonttype':'none'})


def save(fig, name):
    for extension in ('png','svg'):
        fig.savefig(OUT/f'{name}.{extension}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def errors(metrics):
    data=metrics[(metrics.scope=='aggregate') & (metrics.group=='total')]
    fig,axes=plt.subplots(2,1,figsize=(11.8,8.4),sharex=True,
                          gridspec_kw={'height_ratios':[1.,2.]})
    fig.subplots_adjust(top=.79,bottom=.17,hspace=.46)
    fig.text(.08,.965,'Measured TUD pump power: model error comparison',fontsize=18,fontweight='bold')
    fig.text(.08,.925,'Same evaluation periods. IT power is the explicit cooling-load proxy.',fontsize=11,color='#607582')
    x=np.arange(3)
    values=[data[(data.fold==f)&(data.model=='original_fixed')].nmae_pct.iloc[0] for f in FOLDS]
    axes[0].bar(x,values,.42,color=COLORS['original_fixed'])
    for xi,yi in zip(x,values): axes[0].text(xi,yi+max(values)*.025,f'{yi:.1f}%',ha='center',fontsize=11)
    axes[0].set_ylim(0,max(values)*1.22)
    axes[0].set_title('(a) Unscaled original coefficients: transfer-mismatch diagnostic',loc='left',pad=10)
    axes[0].set_ylabel('NMAE (%)')
    axes[0].grid(axis='y'); axes[0].set_axisbelow(True)
    bars=[]; maximum=0
    width=.23
    for i,model in enumerate(MODELS):
        values=[data[(data.fold==f)&(data.model==model)].nmae_pct.iloc[0] for f in FOLDS]
        b=axes[1].bar(x+(i-1)*width,values,width,color=COLORS[model],label=LABELS[model]); bars.append(b)
        maximum=max(maximum,max(values))
        for xi,yi in zip(x+(i-1)*width,values):
            axes[1].annotate(f'{yi:.2f}%',(xi,yi),xytext=(0,5),textcoords='offset points',ha='center',fontsize=10)
    fig.legend(handles=bars,labels=[LABELS[m] for m in MODELS],loc='upper left',bbox_to_anchor=(.08,.891),ncol=3,fontsize=10)
    axes[1].set_title('(b) TUD-fitted models: matching inputs, target and fit periods',loc='left',pad=10)
    axes[1].set_ylim(0,maximum*1.28)
    axes[1].set_ylabel('NMAE (%)')
    axes[1].set_xticks(x,[PERIODS[f] for f in FOLDS])
    axes[1].grid(axis='y'); axes[1].set_axisbelow(True)
    fig.text(.08,.035,'NMAE = mean absolute error / mean measured pump power × 100; it is not MAPE. Note the different panel scales.\nOriginal coefficients also differ in facility size and measurement scope. Reused March 2025 data: exploratory evaluation.',fontsize=9,color='#607582')
    save(fig,'measured_pump_error_comparison')


def time_series(predictions):
    data=predictions[(predictions.scope=='aggregate')&(predictions.group=='total')].copy()
    data.time=pd.to_datetime(data.time)
    fig,axes=plt.subplots(3,1,figsize=(12,10.1),sharey=True)
    fig.subplots_adjust(top=.83,bottom=.12,hspace=.45)
    fig.text(.08,.965,'TUD measured and estimated pump power',fontsize=18,fontweight='bold')
    fig.text(.08,.928,'Models fitted before each displayed period. Original hourly records; no smoothing or clipping.',fontsize=10.5,color='#607582')
    handles=[]
    for j,(ax,fold) in enumerate(zip(axes,FOLDS)):
        sub=data[data.fold==fold]
        measured=sub[sub.model=='constant'].sort_values('time')
        line,=ax.plot(measured.time,measured.observed_kw,color='#243d4c',lw=1.5,label='Measured')
        if j==0: handles.append(line)
        for model in MODELS:
            p=sub[sub.model==model].sort_values('time')
            line,=ax.plot(p.time,p.predicted_kw,color=COLORS[model],lw=1.4,
                          ls='--' if model=='constant' else '-',label=LABELS[model])
            if j==0: handles.append(line)
        ax.set_title(PERIODS[fold].replace('\n','; '),loc='left',pad=8)
        ax.set_ylabel('Pump power (kW)')
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.grid(axis='both'); ax.margins(x=.01)
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.08,.902),ncol=4,fontsize=9.5)
    fig.text(.08,.035,'Target: the same eight measured IT-loop pump channels, summed once. Dates are the workbook’s March 2025 labels.\nThe original ~50 kW transfer is shown in the separate error comparison; this view resolves differences among fitted models.',fontsize=9,color='#607582')
    save(fig,'measured_pump_timeseries')


def relationships(data, coefficients):
    data=data.copy(); data.time=pd.to_datetime(data.time)
    fig,axes=plt.subplots(1,3,figsize=(13.2,6.0),sharey=True)
    fig.subplots_adjust(top=.71,bottom=.20,wspace=.23)
    fig.text(.08,.96,'IT-to-pump relationships fitted on TUD observations',fontsize=17,fontweight='bold')
    fig.text(.08,.916,'Two fitted coefficients for both the cubic and linear forms; no evaluation targets used to fit the curves.',fontsize=10.5,color='#607582')
    handles=[]
    for j,(ax,fold) in enumerate(zip(axes,FOLDS)):
        train=data[data.time<pd.Timestamp(CUTOFF[fold])]
        test=data[(data.time>=pd.Timestamp(CUTOFF[fold]))&(data.time<pd.Timestamp(END[fold]))]
        h1=ax.scatter(train.total_it_mw,train.total_pump_kw,s=9,alpha=.25,color='#7f8e9a',label='Fit observations')
        h2=ax.scatter(test.total_it_mw,test.total_pump_kw,s=12,alpha=.55,color='#1e3645',label='Later observations')
        if j==0: handles.extend([h1,h2])
        xmin=min(train.total_it_mw.min(),test.total_it_mw.min()); xmax=max(train.total_it_mw.max(),test.total_it_mw.max())
        ax.axvspan(train.total_it_mw.min(),train.total_it_mw.max(),color='#edf2f5',alpha=.75,zorder=-2)
        x=np.linspace(xmin,xmax,300)
        for model in MODELS:
            c=coefficients[f'{fold}/aggregate/{model}/total']
            y=c['a_kw']+c['b_kw']*(x/c['x_ref_mw'])**c['exponent']
            inside=(x>=train.total_it_mw.min())&(x<=train.total_it_mw.max())
            line,=ax.plot(x,np.where(inside,y,np.nan),color=COLORS[model],lw=2,label=LABELS[model])
            ax.plot(x,np.where(~inside,y,np.nan),color=COLORS[model],lw=2,ls='--')
            if j==0: handles.append(line)
        ax.set_title(PERIODS[fold].replace('\n','\n'),loc='left',fontsize=11,pad=10)
        ax.set_xlabel('IT power (MW)'); ax.grid(axis='both')
    axes[0].set_ylabel('Pump power (kW)')
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.08,.865),ncol=5,fontsize=8.6)
    fig.text(.08,.055,'Grey vertical bands: training input ranges. Dashed curve portions: input extrapolation.\nThese are empirical IT-proxy relationships, not measured pump-flow laws or a validation of the complete AIDC cooling model.',fontsize=9,color='#607582')
    save(fig,'it_pump_relationships')


def main():
    style()
    metrics=pd.read_csv(OUT/'metrics.csv')
    predictions=pd.read_csv(OUT/'predictions.csv')
    data=pd.read_csv(OUT/'analysis_data.csv')
    coefficients=json.loads((OUT/'coefficients.json').read_text(encoding='utf-8'))
    errors(metrics); time_series(predictions); relationships(data,coefficients)
    print('Created three PNG/SVG measured-pump comparison figures.')


if __name__=='__main__': main()
