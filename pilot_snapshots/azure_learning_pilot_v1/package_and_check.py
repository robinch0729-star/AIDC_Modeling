"""Independent pilot data/replay checks and portable tables/figure.

Run after build_sets.py and train_forecast.py. With --zip after dispatch_eval.py
it also packages the engineering outputs and their readme.
"""
from pathlib import Path
import argparse
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

P = Path(__file__).resolve().parent


def qtl(a, t):
    return np.quantile(a, t, axis=0)


def economic_qa():
    df=pd.read_csv(P/"dispatch_results.csv")
    assert set(df.hour)=={16,19} and set(df.model)=={"a","b"} and len(df)==68
    assert not df.duplicated(["episode_id","hour","model"]).any()
    dx=df.loc[df.forecast_plan_feasible.eq(True)].copy()
    np.testing.assert_allclose(dx.requested_kwh,1000*dx.q_mw,rtol=0,atol=1e-4)
    np.testing.assert_allclose(dx.shortfall_kwh+dx.credited_kwh,dx.requested_kwh,atol=1e-4,rtol=0)
    np.testing.assert_allclose(dx.operating_krw,dx.energy_krw+dx.conditional_demand_krw+dx.wear_krw,atol=1e-3,rtol=0)
    np.testing.assert_allclose(dx.prorata_net_cost_krw,dx.operating_krw-114*dx.credited_kwh,atol=1e-3,rtol=0)
    # Non-participation is N/A for the 12/12 success flag, not a successful delivery.
    assert dx.loc[dx.firm_all_12.isna(),"q_mw"].abs().le(1e-7).all()
    np.testing.assert_allclose(dx.strict_payment_krw,114*dx.requested_kwh*dx.firm_all_12.eq(True),atol=.02,rtol=0)
    assert dx.q_mw.between(-1e-6,1+1e-6).all()
    assert ((dx[["service_ac_bad_bins","baseline_ac_bad_bins","service_cap_bad_bins","baseline_cap_bad_bins","service_thermal_bad_bins","baseline_thermal_bad_bins"]].max(axis=1)==0) == dx.executable_pair).all()
    rows=[]
    for g,sg in df.groupby("group"):
        for h,sh in sg.groupby("hour"):
            ps=sh.pivot(index="episode_id",columns="model",values="executable_pair").eq(True).all(axis=1)
            for model,sm in sh.groupby("model"):
                common=sm.loc[sm.episode_id.isin(ps.index[ps])]; placed=sm.loc[sm.forecast_plan_feasible.eq(True)]
                if len(placed): assert placed.nomination_sha256.notna().all()
                taken=common.loc[common.q_mw>1e-7]
                rows.append(dict(group=g,event_start=h,model=model,n_requested_cases=len(sm),n_forecast_planned=len(placed),
                  n_own_executable=int(sm.executable_pair.eq(True).sum()),n_common_executable=len(common),
                  n_participating_common=len(taken),n_12_of_12_positive=int(taken.firm_all_12.sum()),
                  mean_offer_kw_common=common.q_mw.mean()*1000,mean_miss_kwh_common=common.shortfall_kwh.mean(),
                  mean_response_kwh_common=common.actual_storage_response_kwh.mean(),mean_nomination_bias_kwh_common=common.nomination_bias_kwh.mean(),
                  mean_operating_cost_krw_common=common.operating_krw.mean(),mean_strict_net_cost_krw_common=common.strict_net_cost_krw.mean(),
                  mean_prorata_net_cost_krw_common=common.prorata_net_cost_krw.mean(),
                  mean_prorata_service_profit_krw_common=common.prorata_profit_vs_no_service_krw.mean()))
    ed=pd.DataFrame(rows)
    ed.to_csv(P/"qa_decision_comparison.csv",index=False,encoding="utf-8-sig")
    return ed


def clock_figure(its, ids, folds, kinds, in_a, in_b, fids, fgroups, actual, naive, a, b, threshold):
    for font in ("malgun.ttf","malgunbd.ttf"):
        pf = Path("C:/Windows/Fonts") / font
        if pf.exists(): font_manager.fontManager.addfont(pf)
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#b6c5cb","font.size":10,"text.color":"#173748",
                         "axes.labelcolor":"#173748","xtick.color":"#3e5764","ytick.color":"#3e5764"})
    fig,ax=plt.subplots(2,1,figsize=(11.5,7.9),sharex=True)
    fig.subplots_adjust(left=.09,right=.974,top=.82,bottom=.13,hspace=.53)
    fig.text(.053,.954,"학습 프로파일 구성과 5월 14일 예측",fontsize=19,weight="bold")
    fig.text(.053,.906,"5분 IT 부하를 15분 평균으로 표시   |   전날 정오에 이후 36시간을 예측한 결과 중 이행일 24시간",fontsize=10,color="#45616f")
    x=np.arange(96)/4+.125
    colors=("#2678a4","#bf5b2b","#173748")
    getq=lambda v: v.reshape(-1,96,3).mean(-1)
    curves=[(its[(folds=="train") & in_a,288+144:],"일반형 (학습 A)",colors[0]),
            (its[(folds=="train") & in_b & (kinds=="stress"),288+144:],"고부하형 (학습 B에 추가)",colors[1])]
    for seq,label,c in curves:
        qs=getq(seq)
        ax[0].fill_between(x,qtl(qs,.1),qtl(qs,.9),color=c,alpha=.16,linewidth=0)
        ax[0].plot(x,qs.mean(0),c=c,lw=2,label=label)
    ax[0].set_title("(a) 학습 데이터의 이행일 부하  ·  선은 평균, 음영은 10–90% 범위",loc="left",weight="bold",fontsize=11.5)
    w=np.flatnonzero(fgroups=="may14"); assert len(w)==1
    j=w[0]
    for series,label,c,ls in [(actual,"원본 요청 기반 IT",colors[2],"-"),(a,"일반형만 학습 (A)",colors[0],"--"),(b,"혼합 학습 (B)",colors[1],"-")]:
        ax[1].plot(x,getq(series[j,144:])[0],lw=2 if series is not actual else 2.3,c=c,ls=ls,label=label)
    ax[1].set_title("(b) 5월 14일 원본 요청 사례  ·  평가에만 사용, 독립적인 미래 시험은 아님",loc="left",weight="bold",fontsize=11.5)
    for k,axes in enumerate(ax):
        axes.axhline(threshold,c="#829099",lw=.9,ls=":",label="공통 고부하 기준")
        axes.grid(axis="y",c="#dce6ea",linewidth=.7); axes.set_axisbelow(True); axes.set_ylabel("IT 전력 (MW)")
        axes.set_xlim(0,24); axes.tick_params(length=0,pad=4); axes.legend(ncol=2,loc="upper left",framealpha=.92,
             edgecolor="none",fontsize=9,handlelength=2.3,columnspacing=1.1)
        axes.set_xticks([0,3,6,9,12,15,18,21,24])
    ax[1].set_xlabel("이행일 시각 (시)")
    fig.text(.056,.034,"가상 고부하형의 구성 비율은 실제 발생 확률이 아닙니다. 모든 전력은 동일 NLR 부하생성기의 모델 출력입니다.",fontsize=9,color="#506977")
    fig.savefig(P/"learning_pilot.png",dpi=170);fig.savefig(P/"learning_pilot.pdf");plt.close(fig)


def run(makezip):
    with np.load(P/"episodes.npz",allow_pickle=False) as z:
        its=z["it_mw"].copy(); ids=z["id"].astype(str);folds=z["split"].astype(str);kinds=z["kind"].astype(str)
        ina=z["in_a"].astype(bool);inb=z["in_b"].astype(bool); pid=z["pair_id"].copy()
    with np.load(P/"forecast_predictions.npz", allow_pickle=False) as z:
        fi=z["episode_id"].astype(str); fg=z["group"].astype(str)
        true=z["actual"].copy();hist=z["history"].copy();nv=z["forecast_naive"].copy();a=z["forecast_a"].copy();b=z["forecast_b"].copy()
        threshold=float(np.asarray(z["high_threshold_mw"]).item())
    assert its.shape==(len(ids),720) and (its>0).all() and np.isfinite(its).all() and len(np.unique(ids))==len(ids)
    assert ina.sum()==inb.sum()==24 and np.all(folds[ina|inb]=="train") and np.sum(ina&inb)==12
    assert np.sum(kinds[ina]=="normal")==24 and np.sum(kinds[inb]=="stress")==12
    assert not set(ids[ina|inb]) & set(fi)
    assert {i for i in ids[np.isin(folds,["test","diagnostic"])]} == set(fi)
    for l,r in [("train","val"),("train","test"),("val","test")]:
        assert not set(pid[folds==l]) & set(pid[folds==r]), ("base family crosses splits",l,r)
    idx = pd.Index(ids).get_indexer(fi); assert np.all(idx>=0)
    np.testing.assert_allclose(its[idx,:288],hist,rtol=0,atol=1e-7)
    np.testing.assert_allclose(its[idx,288:],true,rtol=0,atol=1e-7)
    z0=P.parent/"azure_nlr_it_b_v1"/"it_profiles_5min.npz"
    with np.load(z0,allow_pickle=False) as z:
        t=pd.DatetimeIndex(pd.to_datetime(z["timestamps"].astype(str)))
        start=t.get_loc("2024-05-12 12:00")
        obs_ref=z["ref_mw"][start:start+720].copy()
    assert len(obs_ref)==720 and np.sum(fg=="may14")==1
    np.testing.assert_allclose(its[idx[fg=="may14"][0]],obs_ref,rtol=0,atol=1e-7)
    audits=[];tw=[]
    for j,k in enumerate(fi):
        for label,vec in [("naive",nv),("A",a),("B",b)]:
            t= true[j,144:].reshape(96,3).mean(1); p=vec[j,144:].reshape(96,3).mean(1)
            audits.append(dict(episode_id=k,group=fg[j],model=label,mae36=float(abs(true[j]-vec[j]).mean()),
                peak_true_mw=t.max(),peak_pred_mw=p.max(),peak_abs_err_mw=abs(t.max()-p.max()),
                high_true_min=15*np.sum(t>=threshold),high_pred_min=15*np.sum(p>=threshold),
                high_duration_abs_err_min=15*abs(int(np.sum(p>=threshold))-int(np.sum(t>=threshold)))))
    for group in np.unique(pid[folds=="test"]):
        jj=np.flatnonzero((pid[idx]==group) & (folds[idx]=="test"))
        assert len(jj)==2 and set(kinds[idx[jj]])=={"normal","stress"}
        x,y=jj
        np.testing.assert_allclose(hist[x],hist[y],atol=1e-9,rtol=0)
        for v in (a,b,nv): np.testing.assert_allclose(v[x],v[y],atol=1e-9,rtol=0)
        s=x if kinds[idx[x]]=="stress" else y
        h=x+y-s
        tw.append(dict(pair_id=str(group),normal_id=fi[h],stress_id=fi[s],
                 delta_truth_peak_mw=true[s,144:].reshape(-1,3).mean(1).max()-true[h,144:].reshape(-1,3).mean(1).max(),
                 max_forecast_change_given_identical_history=float(max(np.abs(a[x]-a[y]).max(),np.abs(b[x]-b[y]).max()))))
    audit=pd.DataFrame(audits);audit.to_csv(P/"qa_forecast_by_path.csv",index=False,encoding="utf-8-sig")
    genstats=[]
    for spl,mask in [("train_A",ina),("train_B",inb),("validation",folds=="val"),("test",folds=="test"),("diagnostic",folds=="diagnostic")]:
        for typ in np.unique(kinds[mask]):
            ss=mask & (kinds==typ)
            daily=its[ss,432:].reshape(-1,96,3).mean(axis=2)
            highs=daily>=threshold
            longest=np.zeros(len(daily),int); cur=longest.copy()
            for col in highs.T:
                cur=np.where(col,cur+15,0);longest=np.maximum(longest,cur)
            genstats.append(dict(split=spl,kind=typ,episodes=int(ss.sum()),p90_cut_mw=threshold,
                mean_peak_mw=daily.max(axis=1).mean(),mean_high_min=15*highs.sum(axis=1).mean(),
                mean_longest_high_min=longest.mean()))
    pd.DataFrame(genstats).to_csv(P/"profile_quality.csv",index=False,encoding="utf-8-sig")
    avg=audit.groupby(["group","model"])[["mae36","peak_true_mw","peak_pred_mw","peak_abs_err_mw","high_true_min","high_pred_min","high_duration_abs_err_min"]].mean()
    avg.to_csv(P/"qa_aggregates.csv",encoding="utf-8-sig")
    pd.DataFrame(tw).to_csv(P/"qa_paired_cases.csv",index=False,encoding="utf-8-sig")
    # Excel-friendly per-episode columns. Timing relative to the same simulated clock.
    wide=pd.DataFrame(its.T,columns=ids)
    t0=pd.Timestamp("2024-05-12 12:00")
    wide.insert(0,"scenario_clock",pd.date_range(t0,periods=720,freq="5min").strftime("%Y-%m-%dT%H:%M"))
    wide.insert(1,"known_at_noon_bid",np.arange(720)<288)
    wide.to_csv(P/"it_profiles_5min.csv",index=False,float_format="%.8f",encoding="utf-8-sig")
    meta=pd.DataFrame(dict(episode_id=ids,split=folds,profile=kinds,base_pair=pid,train_A=ina,train_B=inb))
    meta.to_csv(P/"profile_index.csv",index=False,encoding="utf-8-sig")
    clock_figure(its,ids,folds,kinds,ina,inb,fi,fg,true,nv,a,b,threshold)
    print(avg.round(3).to_string())
    if makezip:
        print(economic_qa().round(1).to_string(index=False))
        files=[P/x for x in ("README_pilot.txt","profile_index.csv","it_profiles_5min.csv","episodes.npz","generation_metadata.json",
               "forecast_predictions.npz","forecast_report.json","profile_quality.csv","qa_aggregates.csv","qa_forecast_by_path.csv","qa_paired_cases.csv",
               "learning_pilot.pdf","learning_pilot.png","dispatch_summary.csv","dispatch_results.csv","dispatch_metadata.json","qa_decision_comparison.csv",
               "build_sets.py","train_forecast.py","dispatch_eval.py","package_and_check.py")]
        for name in ("request_paths_1min.npy","episode_manifest.csv","ridge_models.npz","forecast_summary.csv",
                     "forecast_by_episode.csv","paired_error_floors.csv","dispatch_event_qa.json","pilot_results_ko.txt"):
            if (P/name).is_file(): files.append(P/name)
        missing=[p for p in files if not p.is_file()]
        if missing: raise FileNotFoundError(str(missing))
        with ZipFile(P/"azure_learning_pilot.zip","w",ZIP_DEFLATED,compresslevel=6) as out:
            for p in files: out.write(p,arcname=p.name)
        with ZipFile(P/"azure_learning_pilot.zip") as out: assert out.testzip() is None


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--zip",action="store_true");run(ap.parse_args().zip)
