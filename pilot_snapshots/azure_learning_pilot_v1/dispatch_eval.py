"""Predeclared two 1-hour events in the 33-MVA IEEE33 testbed, fixed-action replay.

Use aidc-dfl-doe-research/.venv-grid/Scripts/python.exe. Decisions use only the IT
prediction, fixed calendar and common external load. Each 36h run starts/ends at
50% storage SOC. Costs use only these 36h and a conditional F=0 demand charge.
Power within each reported 5min bin is held constant; this is NOT sub-bin validation.
"""
from __future__ import annotations
import argparse, os, sys, json, hashlib, time, importlib.util
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]/"aidc-dfl-doe-research"
sys.path.insert(0,str(ROOT/"src"))
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients
from aidc.facility import pcc_cooling_tes as cooling
from aidc.coordination.interface.storage_pq import facility_tangent

HOURS=(16,19)
F=0.
RATE=9810.
WEAR=21.
REWARD=114.
STEP=1/12
HEAD=33.
TOL=1e-6
FIELDS=("it_mw","fan_mw","water_pump_mw","chiller_mw_th")
PORTS=("ess_charge_mw","ess_discharge_mw","tes_charge_mw_th","tes_discharge_mw_th")
def module(rel,tag):
    s=importlib.util.spec_from_file_location(tag,ROOT/rel);m=importlib.util.module_from_spec(s);sys.modules[tag]=m
    s.loader.exec_module(m);return m
def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))
class Testbed:
    def __init__(self):
        cfg=read(ROOT/"experiments/cooling_pcc_limits_v1/config.json"); self.cfg=cfg
        folder=ROOT/cfg["baseline_dir"]
        self.model,self.st,self.tc=(read(folder/(nm+"_config_snapshot.json")) for nm in ("model","storage","tes"))
        self.pq=module("experiments/cooling_pcc_limits_v1/run.py","_studycap")
        self.bill=module("experiments/cooling_billing_peak_wear21_v1/run.py","_studybill")
        self.peak=module("experiments/cooling_billing_peak_wear21_v1/peak_solver.py","_studypeak")
        self.firm=module("experiments/cooling_flex_voluntary_heatmap_114_v1/firm_solver.py","_studyfirm")
        tf=module("experiments/cooling_economic_dispatch_wallclock_v1/tariff.py","_studytariff")
        self.times=pd.date_range("2024-05-13T12:00:00Z",periods=432,freq="5min")
        self.tar=tf.tariff_frame(self.times)
        self.prices=self.tar.price_krw_per_kwh.to_numpy()
        self.blocks,self.allblocks,_=self.bill.billing_intervals(self.tar)
        bg=pd.read_csv(ROOT/cfg["background_profiles"])
        bg.index=pd.to_datetime(bg.aidc_timestamp_utc,utc=True)
        self.alpha=bg.loc[self.times,cfg["background_scenario"]+"_scale"].to_numpy()
        self.pf=cfg["facility_lagging_pf"]; self.tangent=facility_tangent(self.pf)
        self.helpers,study=self.pq.load_helpers()
        self.trusted=study.make_evaluator(read(ROOT/cfg["network_reference"]),HEAD)
        self.grid=self.helpers.FixedPQNetwork(self.trusted)
        coeff=marginal_pcc_coefficients(self.model,self.st["cop"],self.tc["pump_mw_per_mw_th"])
        self.up,self.dn=coeff["increase_mwe_per_mwth"],coeff["reduction_mwe_per_mwth"]
        assert self.tar.tariff_timestamp_kst.iloc[0].hour==12 and self.tar.tariff_timestamp_kst.iloc[0].weekday()==0
    def ac(self,p,q,alpha=None):
        """Vectorize exactly the frozen nodal AC evaluator over independent rows."""
        g=self.grid;alpha=self.alpha if alpha is None else np.asarray(alpha)
        p,q=np.asarray(p),np.asarray(q)
        s=alpha[:,None]*g.background_s[None,:];s[:,g.aidc_bus]+=(p+1j*q)/g.sbase
        u=g.non_slack;v=np.full(s.shape,g.vs,complex)
        for _ in range(200):
            nxt=g.free-np.conj(s[:,u]/v[:,u])@g.zll.T
            err=np.max(np.abs(nxt-v[:,u]));v[:,u]=nxt
            if err<1e-12:break
        else:raise ArithmeticError("AC nonconvergence")
        vf,vt=v[:,g.f],v[:,g.t];am=np.abs(v)
        loading=np.maximum(np.abs((vf-vt)*g.ys+vf*g.ysh/2),
                 np.abs((vt-vf)*g.ys+vt*g.ysh/2))*g.abase/g.allowed_ka*100
        head=np.abs(g.vs*np.conj(v@g.y[g.slack])*g.sbase+s[:,g.slack]*g.sbase)
        ok=(am>=g.vmin-1e-7).all(1)&(am<=g.vmax+1e-7).all(1)&(loading.max(1)<=100+1e-7)&(head<=HEAD+1e-7)
        return ok,head,am.min(1),loading.max(1)
    def facility(self,it,check=False):
        """Constant IT between 5 min observations; solve at room setpoint.
        This is an exact steady solution to the project's native thermal equation
        while cooling requests stay within both coil/chiller ratings; do not use
        this reduction when those conditions fail.
        """
        m=self.model;e,r,p=(m[z] for z in ("electrical","room","plant"))
        assert r["initial_c"]==r["setpoint_c"] and p["equipment_model"]=="literature_v1"
        it=np.asarray(it,dtype=float);assert it.shape==(432,) and np.isfinite(it).all() and min(it)>0
        ups=it*(1/e["ups_efficiency"]-1)
        fixed=it+ups*e["ups_heat_to_room_fraction"]+e["auxiliary_mw"]+r["ua_mw_per_k"]*(r["ambient_c"]-r["setpoint_c"])
        fan=lambda x:p["fan_variable_mw"]*(x/p["design_cooling_mw_th"])**3
        lo=it*0;hi=np.full_like(it,r["coil_capacity_mw_th"])
        if np.any(hi-fan(hi)<fixed):raise ValueError("Coil exceeds setpoint thermal range")
        for _ in range(45):
            md=(lo+hi)/2; sh=md-fan(md)>fixed
            hi=np.where(sh,md,hi);lo=np.where(sh,lo,md)
        coil=(lo+hi)/2;pfan=fan(coil);water=p["water_pump_mw_per_mw_heat"]*coil
        qch=coil+water
        if qch.max()>p["chiller_capacity_mw_th"]+1e-8:raise ValueError("Chiller exceeds setpoint thermal range")
        ch=qch/p["cop"];cond=p["condenser_pump_mw_per_mw_heat"]*(qch+ch)
        tower=p["tower_fan_mw_per_mw_heat"]*(qch+ch+cond)
        pcc=(it+ups+e["auxiliary_mw"]+pfan+water+ch+cond+tower)/e["transformer_efficiency"]
        frame=pd.DataFrame(dict(it_mw=it,fan_mw=pfan,water_pump_mw=water,chiller_mw_th=qch,
                     chiller_min_mw_th=qch,chiller_max_mw_th=qch,pcc_mw=pcc))
        if check:
            for i in (0,int(np.argmax(it)),int(np.argmin(it))):
                native=cooling.simulate(np.repeat(it[i],30),m,False)
                for col in (*FIELDS,"pcc_mw"):
                    np.testing.assert_allclose(native[col].mean(),frame[col].iat[i],atol=2e-7,rtol=0)
        return frame
    def case(self,it,check=False):
        f=self.facility(it,check);tc=self.tc;p=self.model["plant"];k=tc["pump_mw_per_mw_th"]
        cmax=np.minimum(tc["charge_limit_mw_th"],(p["chiller_capacity_mw_th"]-f.chiller_mw_th)/ (1+k)).to_numpy()
        dmax=np.minimum(tc["discharge_limit_mw_th"],f.chiller_mw_th/(1-k)).to_numpy()
        p0=f.pcc_mw.to_numpy()
        qhi=(p0+self.up*cmax)*self.tangent;qlo=(p0-self.dn*dmax)*self.tangent
        assert min(cmax)>=0 and min(dmax)>=0
        # Reproduce the archived 0...50 MW, step 5 MW coarse scan and dyadic refinement.
        coarse=np.stack([self.ac(np.full_like(p0,k*5.),qhi)[0] for k in range(11)])
        assert coarse[0].all() and not coarse[-1].any() and not np.any(np.diff(coarse.astype(int),axis=0)>0)
        hi=np.argmax(~coarse,axis=0)*5.;lo=hi-5
        for _ in range(13): # 5/2**13 < .001 MW
            mid=(lo+hi)/2;yes=self.ac(mid,qhi)[0]
            lo=np.where(yes,mid,lo);hi=np.where(yes,hi,mid)
        cap=lo-self.cfg["numerical_margin_mw"]
        pmin=np.maximum(0,p0-self.dn*dmax-self.st["ess"]["discharge_limit_mw"])
        pmax=p0+self.up*cmax+self.st["ess"]["charge_limit_mw"]
        for qq in (qlo,(qlo+qhi)/2,qhi):
            for pp in (cap*0,cap/2,cap,np.minimum(pmin,cap),np.minimum((pmin+pmax)/2,cap),np.minimum(pmax,cap)):
                if not self.ac(pp,qq)[0].all():raise ArithmeticError("P/Q sample infeasible")
        if check:
            for i in (int(cap.argmin()),int(cap.argmax())):
                for pp,expect in ((cap[i],True),(hi[i],False)):
                    chk,aa=self.helpers.compare_points(self.grid,self.trusted,self.alpha[i],pp,qhi[i])
                    assert chk["passed"] and aa["feasible"]==expect
        return dict(f=f,p0=p0,cap=cap,cmax=cmax,dmax=dmax)
    def plan(self,case):
        f,p0,cap,cm,dm=(case[k] for k in ("f","p0","cap","cmax","dmax"))
        inp=f.loc[:,FIELDS].to_dict("records")
        def solve(ctx,limit=None):
            lim=cap if limit is None else limit
            with ctx as cert:
                sol=solve_economic_schedule(inp,lim,self.tc,self.model,self.st["ess"],dt_h=STEP,cop=self.st["cop"],
                    initial_ess_soc=.5,terminal_ess_soc=.5,initial_tes_soc=.5,terminal_tes_soc=.5,
                    use_ess=True,use_tes=True,prices_krw_per_kwh=self.prices,degradation_krw_per_kwh=WEAR,
                    tes_charge_upper_mw_th=cm,tes_discharge_upper_mw_th=dm,time_limit_s=120)
            if not sol["optimal"] or not all(sol["checks"].values()) or cert["absolute_gap_krw"]>.020001:
                raise ArithmeticError("Uncertified solver result")
            fr=pd.DataFrame(sol["rows"]);p=fr.pcc_mw.to_numpy()
            if np.max(p-lim)>TOL:raise ArithmeticError("forecast exceeds forecast cap")
            np.testing.assert_allclose(p,p0+fr.ess_charge_mw-fr.ess_discharge_mw+self.up*fr.tes_charge_mw_th-self.dn*fr.tes_discharge_mw_th,atol=TOL,rtol=0)
            basic=1000*RATE*max(F,p[self.blocks].mean(1).max())
            total=basic+1000*STEP*(np.dot(p,self.prices)+WEAR*fr.ess_discharge_mw.sum())
            return dict(ports=fr.loc[:,PORTS].to_numpy(),p=p,q=float(cert.get("accepted_mw",0)),gap=float(cert["absolute_gap_krw"]),
                        planned_cost=total,planned_basic=basic)
        base=solve(self.peak.billing_peak(self.blocks,F,RATE));plans={0:base}
        immediate_room=base["p"]-(p0-self.st["ess"]["discharge_limit_mw"]-self.dn*dm)
        for h in HOURS:
            j=144+12*h
            trial=solve(self.firm.billing_firm_service(self.blocks,F,RATE,base["p"],cap,j,j+12,0.,1.,REWARD,STEP))
            q=trial["q"]
            if q<1e-7:trial=base.copy();q=0.;trial["q"]=0.
            assert (base["p"][j:j+12]-trial["p"][j:j+12]).min()>=q-TOL
            trial["instant_room_min_mw"]=float(immediate_room[j:j+12].min())
            trial["exhausted_bins"]=int((immediate_room[j:j+12]<TOL).sum())
            assert q<=trial["instant_room_min_mw"]+TOL
            # Diagnostic only: freeze that same nomination, test a small positive
            # constant bid at minimum cost with NO reward. Never affects the offer.
            trial["probe_q"]=.1
            trial["probe_feasible"]=False if trial["instant_room_min_mw"]<.1-TOL else None
            trial["probe_unit"],trial["probe_basic"]=np.nan,np.nan
            if q==0 and trial["probe_feasible"] is None:
                tmp=cap.copy();tmp[j:j+12]=np.minimum(tmp[j:j+12],base["p"][j:j+12]-.1)
                try:
                    alt=solve(self.peak.billing_peak(self.blocks,F,RATE),tmp)
                    trial["probe_feasible"]=True
                    trial["probe_unit"]=(alt["planned_cost"]-base["planned_cost"])/100.
                    trial["probe_basic"]=alt["planned_basic"]-base["planned_basic"]
                    assert trial["probe_unit"]>=REWARD-.02
                except RuntimeError as ex:
                    if "infeasible" not in str(ex).lower():raise
                    trial["probe_feasible"]=False
            plans[h]=trial
        return plans
    def replay(self,actual,decision,check=False):
        ec,ed,tc,td=decision["ports"].T
        fac=actual["p0"]+self.up*tc-self.dn*td;p=fac+ec-ed;q=fac*self.tangent
        ac,head,voltage,line=self.ac(p,q)
        if check:
            i=int(head.argmax());chk,aa=self.helpers.compare_points(self.grid,self.trusted,self.alpha[i],p[i],q[i])
            assert chk["passed"] and aa["feasible"]==ac[i] and abs(aa["head_s_mva"]-head[i])<1e-6
        sg=self.st["ess"];tg=self.tc
        E=.5*sg["energy_capacity_mwh"]+np.cumsum(STEP*(sg["charge_efficiency"]*ec-ed/sg["discharge_efficiency"]))
        T=.5*tg["energy_capacity_mwh_th"]+np.cumsum(STEP*(tg["charge_efficiency"]*tc-td/tg["discharge_efficiency"]-tg["capacity_loss_fraction_per_hour"]*tg["energy_capacity_mwh_th"]))
        assert abs(E[-1]-2)<TOL and abs(T[-1]-5)<TOL and E.min()>=.4-TOL and E.max()<=3.6+TOL and T.min()>=1-TOL and T.max()<=10+TOL
        assert max((tc*td).max(),(ec*ed).max())<TOL
        tv=(tc>actual["cmax"]+TOL)|(td>actual["dmax"]+TOL)
        capv=p>actual["cap"]+TOL
        pk=p[self.blocks].mean(1).max()
        en=1000*STEP*np.dot(p,self.prices);wear=1000*STEP*WEAR*ed.sum()
        return dict(p=p,ac=ac,thermal=tv,capv=capv,headmax=head.max(),basic=1000*RATE*max(F,pk),
                    energy=en,wear=wear,total=en+wear+1000*RATE*max(F,pk),peak=pk)

def evaluate(tb,case,truth,model,key,which,check=False,store=None):
    keyp=hashlib.sha256(np.asarray(case).tobytes()).hexdigest()
    rows=[]
    try:
        if store is not None and keyp in store:plans=store[keyp]
        else:
            fc=tb.case(case,check);plans=tb.plan(fc)
            if store is not None:store[keyp]=plans
    except RuntimeError as ex:
        if "infeasible" not in str(ex).lower():raise
        return [dict(episode_id=key,group=which,model=model,hour=h,forecast_plan_feasible=False,solver_note=str(ex)) for h in HOURS]
    ac=tb.case(truth,check)
    b=tb.replay(ac,plans[0],check);p0=plans[0]["p"]
    for hour in HOURS:
        s=tb.replay(ac,plans[hour],check);j=144+12*hour
        q=plans[hour]["q"];ss=slice(j,j+12)
        raw=p0[ss]-s["p"][ss];cred=1000*STEP*np.clip(raw,0,q).sum()
        miss=max(0,1000*q-cred);inc=s["total"]-b["total"]
        executable=not (s["capv"]|~s["ac"]|s["thermal"]|b["capv"]|~b["ac"]|b["thermal"]).any()
        ok=np.all(raw>=q-TOL);strict=REWARD*1000*q if ok else 0.
        rows.append(dict(episode_id=key,group=which,model=model,hour=hour,forecast_plan_feasible=True,q_mw=q,
                requested_kwh=q*1000,credited_kwh=cred,shortfall_kwh=miss,participated=bool(q>TOL),
                firm_all_12=(float(ok) if q>TOL else np.nan),met_bins=(int((raw>=q-TOL).sum()) if q>TOL else np.nan),
                energy_krw=s["energy"],conditional_demand_krw=s["basic"],wear_krw=s["wear"],operating_krw=s["total"],
                no_service_operating_krw=b["total"],operating_increment_krw=inc,peak_mw=s["peak"],
                strict_payment_krw=strict,prorata_payment_krw=REWARD*cred,strict_net_cost_krw=s["total"]-strict,
                prorata_net_cost_krw=s["total"]-REWARD*cred,strict_profit_vs_no_service_krw=strict-inc,
                prorata_profit_vs_no_service_krw=REWARD*cred-inc,
                forecast_min_instant_firm_room_mw=plans[hour]["instant_room_min_mw"],forecast_instant_room_exhausted_bins=plans[hour]["exhausted_bins"],
                diagnostic_force_0p1_mw_feasible=plans[hour]["probe_feasible"],diagnostic_force_0p1_cost_krw_per_kwh=plans[hour]["probe_unit"],
                diagnostic_force_0p1_increment_basic_krw=plans[hour]["probe_basic"],
                actual_storage_response_kwh=1000*STEP*(b["p"][ss]-s["p"][ss]).sum(),
                nomination_bias_kwh=1000*STEP*(p0[ss]-b["p"][ss]).sum(),
                service_ac_bad_bins=int((~s["ac"]).sum()),service_event_ac_bad_bins=int((~s["ac"][ss]).sum()),
                service_cap_bad_bins=int(s["capv"].sum()),service_thermal_bad_bins=int(s["thermal"].sum()),
                baseline_ac_bad_bins=int((~b["ac"]).sum()),baseline_cap_bad_bins=int(b["capv"].sum()),
                baseline_thermal_bad_bins=int(b["thermal"].sum()),service_max_head_mva=s["headmax"],
                executable_pair=bool(executable),nomination_sha256=hashlib.sha256(p0.tobytes()).hexdigest(),
                max_solver_gap_krw=max(plans[hour]["gap"],plans[0]["gap"])))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");p.add_argument("--jobs",type=int,default=1)
    args=p.parse_args()
    if args.smoke:
        tb=Testbed()
        t=np.arange(432)/12;obs=17.4+1.7*np.sin((t-1)*2*np.pi/24)
        print("smoke checking original cooling and AC/MILP/settlement",flush=True)
        a=evaluate(tb,obs,obs,"A","t","smoke",True)
        assert len(a)==2 and all(r["forecast_plan_feasible"] and r["executable_pair"] and r["shortfall_kwh"]<1e-3 for r in a)
        print(a,flush=True);return
    file=OUT/"forecast_predictions.npz"
    with np.load(file,allow_pickle=False) as z:
        jobs=[(z["forecast_"+m][i],z["actual"][i],m,str(k),str(z["group"][i]),i==0 or str(z["group"][i])=="may14")
              for i,k in enumerate(z["episode_id"]) for m in ("a","b")]
    groups={}
    for x in jobs:groups.setdefault(hashlib.sha256(x[0].tobytes()).hexdigest(),[]).append(x)
    clusters=list(groups.values())
    if args.jobs>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.jobs,initializer=initworker) as pool:
            values=list(pool.map(cluster_job,clusters))
    else:
        initworker();values=[cluster_job(xs) for xs in clusters]
    df=pd.DataFrame([r for v in values for r in v]);df.to_csv(OUT/"dispatch_results.csv",index=False,encoding="utf-8-sig")
    out=[]
    for (k,h,m),v in df.groupby(["group","hour","model"]):
        ok=v.loc[v.forecast_plan_feasible].copy()
        admiss=ok.loc[ok.executable_pair.eq(True)]
        mate=df[(df.group==k)&(df.hour==h)&(df.model!=m)&(df.executable_pair.eq(True))]
        both=admiss[admiss.episode_id.isin(mate.episode_id)]
        d=dict(group=k,hour=h,model=m,n=len(v),n_planned=len(ok),n_executable=len(admiss),n_paired_executable=len(both),
               n_participated=int(ok.participated.sum()),n_fully_delivered_positive_bids=int(ok.firm_all_12.sum()))
        for col in ("q_mw","credited_kwh","shortfall_kwh","firm_all_12","service_ac_bad_bins","service_cap_bad_bins","service_thermal_bad_bins","operating_krw","strict_net_cost_krw","prorata_net_cost_krw","actual_storage_response_kwh","nomination_bias_kwh"):
            d["diagnostic_"+col]=ok[col].mean()
            d["paired_executable_"+col]=both[col].mean()
        out.append(d)
    pd.DataFrame(out).to_csv(OUT/"dispatch_summary.csv",index=False,encoding="utf-8-sig")
    meta=dict(method="2 independent one-hour scenarios, prior pilot event choices 16-17 and 19-20. Each starts at the same specific calendar origin 2024-05-13 Monday 12:00 Azure wall clock mapped by archived tariff classifier to 2026 Monday noon. Never add both event payments. Forecast planning is separate from replay; no actual observations reoptimize fixed ports. Each model nominates its own no-service forecast baseline frozen before the offer. Method is NOT DFL training.",
        horizon="36h 432 five-minute bins. Standalone conditional peak F=0, without earlier consumption/billing demand. Both initial/end SOC 50%; no historical 5-day costs implied.",
        grid="Modified IEEE 33 bus, frozen 33 MVA external capacity, forecast-specific conservative scalar P limit with upper Q at PF=.98 before battery; signed DOE verified with exact vectorized nodal AC over coarse and 18-point P/Q mesh. Realized storage controls replay all bins thermally and with nodal AC. Independent pandapower/cooling checks at first and May14 paths.",
        facility="Modeled 5min IT means are held constant within the meter interval for both forecast and actual; no claims about sub-5-minute thermal variability. Setpoint reduction is exact for this frozen cooling scenario if coil/chiller not saturated; range enforced. No IT curtailment.",
        price_krw_per_kwh=REWARD,wear_krw_per_kwh=WEAR,demand_krw_per_kw=RATE,
        settlement="credited each 5 min = clip(nominated no-service PCC minus realized service PCC, 0, q). Strict fee paid for 12/12, prorata fee also shown. Neither added twice nor calibrated to actual Korean market. Positive nomination_bias_kwh indicates a high model nomination relative to realized no-service replay; it can inflate credit.",
        zero_offer_diagnostics="forecast_min_instant_firm_room_mw ignores SOC and takes the minimum, across the 12 event bins, of forecast nomination minus PCC at maximum simultaneous discharge. For zero bids, test a fixed 0.1 MW against the same nomination, DOE, SOC and demand-fee objective. If feasible, report incremental minimum forecast operating cost (per 100 kWh) and demand-charge component. Never change the voluntary award or actual replay.",
        cautions="Both no-service and service replays must satisfy 33MVA AC, scalar cap and thermal constraints to claim an executable incremental profit. Conditional costs of unsafe schedules ARE diagnostics only. Common paired comparison restricts to episode IDs admissible for both A and B. Diagnostic coverage is separately shown; only comparing survivors is biased.",
        forecasts_file_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (OUT/"dispatch_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
def initworker():
    global TB;TB=Testbed()
def cluster_job(xs):
    t=time.monotonic();cache={};rs=[]
    for x in xs:rs.extend(evaluate(TB,*x,store=cache))
    print([x[3] for x in xs],xs[0][2],round(time.monotonic()-t,1),flush=True);return rs
if __name__=="__main__":main()
