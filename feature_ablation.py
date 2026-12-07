"""Ablation: does the gain come from the features or from the model?"""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

HORIZON, MIN_TRAIN, REFIT, RS = 7, 200, 7, 42
raw = pd.read_csv('/home/claude/data_ori/online_retail_II.csv', encoding="ISO-8859-1")
raw.columns=[c.strip() for c in raw.columns]
df=raw.copy(); df["InvoiceDate"]=pd.to_datetime(df.InvoiceDate,errors="coerce")
df["Invoice"]=df.Invoice.astype(str); df=df[~df.Invoice.str.startswith("C")]
df=df.dropna(subset=["InvoiceDate"]); df=df[(df.Quantity>0)&(df.Price>0)]
df["LineTotal"]=df.Quantity*df.Price
daily=(df.set_index("InvoiceDate").resample("D")
       .agg(revenue=("LineTotal","sum"),orders=("Invoice","nunique"),units=("Quantity","sum"))
       .reset_index().rename(columns={"InvoiceDate":"date"}))
daily["dow"]=daily.date.dt.dayofweek
ts=daily[daily.dow!=5].reset_index(drop=True)

def make(frame,h=HORIZON):
    f=frame.copy(); f["y"]=f.revenue.shift(-h); base=f.revenue
    for L in [1,2,3,6,12,18,24,30]: f[f"lag_{L}"]=base.shift(L)
    for w in [6,12,24,60]:
        f[f"roll_mean_{w}"]=base.shift(1).rolling(w).mean()
        f[f"roll_std_{w}"]=base.shift(1).rolling(w).std()
    f["trend_6_over_60"]=f.roll_mean_6/f.roll_mean_60
    f["orders_lag_1"]=f.orders.shift(1); f["units_lag_1"]=f.units.shift(1)
    tgt=f.date+pd.Timedelta(days=h)
    f["tgt_dow"]=tgt.dt.dayofweek; f["tgt_month"]=tgt.dt.month
    f["tgt_doy_sin"]=np.sin(2*np.pi*tgt.dt.dayofyear/365)
    f["tgt_doy_cos"]=np.cos(2*np.pi*tgt.dt.dayofyear/365)
    f["tgt_is_q4"]=(tgt.dt.month>=10).astype(int)
    f["tgt_is_monday"]=(tgt.dt.dayofweek==0).astype(int)
    f["tgt_is_sunday"]=(tgt.dt.dayofweek==6).astype(int)
    f["target_date"]=tgt
    return f

feat=make(ts)
ALL=[c for c in feat.columns if c.startswith(("lag_","roll_","trend_","orders_lag","units_lag","tgt_")) and c!="target_date"]
BASIC=["lag_1","tgt_dow"]                      # the naive feature set
LAGS_ONLY=[c for c in ALL if c.startswith("lag_")]
rev_by_date=ts.set_index("date").revenue.to_dict()

def sn(d,k=7):
    for b in range(k,k*6,k):
        v=rev_by_date.get(d-pd.Timedelta(days=b))
        if v is not None: return v
    return np.nan

ARMS=[("Seasonal naive",None,None),
      ("Ridge, lag_1 + weekday",Ridge(alpha=1.0),BASIC),
      ("Ridge, lags only",Ridge(alpha=1.0),LAGS_ONLY),
      ("Ridge, full features",Ridge(alpha=1.0),ALL),
      ("LightGBM, lag_1 + weekday",lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,random_state=RS,verbose=-1),BASIC),
      ("LightGBM, full features",lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,random_state=RS,verbose=-1),ALL)]

usable=feat.dropna(subset=ALL+["y"]).reset_index(drop=True)
rows=[]; fitted={}
for i in range(MIN_TRAIN,len(usable)):
    tr,te=usable.iloc[:i],usable.iloc[i]
    if (i-MIN_TRAIN)%REFIT==0 or not fitted:
        fitted={}
        for name,mdl,cols in ARMS:
            if mdl is None: continue
            from sklearn.base import clone
            fitted[name]=clone(mdl).fit(tr[cols],tr.y)
    r={"actual":te.y,"Seasonal naive":sn(te.target_date)}
    for name,mdl,cols in ARMS:
        if mdl is None: continue
        r[name]=float(fitted[name].predict(te[cols].to_frame().T.astype(float))[0])
    rows.append(r)
bt=pd.DataFrame(rows).dropna(subset=["Seasonal naive"]).reset_index(drop=True)

print("="*72); print(f"ABLATION  ({len(bt)} rolling origins)"); print("="*72)
sn_mae=mean_absolute_error(bt.actual,bt["Seasonal naive"])
out=[]
for name,_,_ in ARMS:
    mae=mean_absolute_error(bt.actual,bt[name])
    wape=np.abs(bt.actual-bt[name]).sum()/bt.actual.sum()
    out.append({"Arm":name,"WAPE":wape,"MAE":mae,"MASE":mae/sn_mae})
res=pd.DataFrame(out)
print(res.round({"WAPE":4,"MAE":0,"MASE":3}).to_string(index=False))

r_basic=res.loc[res.Arm=="Ridge, lag_1 + weekday","WAPE"].iat[0]
r_full =res.loc[res.Arm=="Ridge, full features","WAPE"].iat[0]
l_basic=res.loc[res.Arm=="LightGBM, lag_1 + weekday","WAPE"].iat[0]
l_full =res.loc[res.Arm=="LightGBM, full features","WAPE"].iat[0]
snw    =res.loc[res.Arm=="Seasonal naive","WAPE"].iat[0]
print(f"\nFeature contribution (Ridge basic -> full)  : {r_basic:.4f} -> {r_full:.4f}  ({r_basic-r_full:+.4f})")
print(f"Model contribution   (Ridge full -> LGBM full): {r_full:.4f} -> {l_full:.4f}  ({r_full-l_full:+.4f})")
total = snw - l_full
print(f"Total gain over seasonal naive               : {total:.4f}")
if total>0:
    print(f"  attributable to features (within Ridge)    : {(r_basic-r_full)/total:.0%}")
    print(f"  attributable to the nonlinear model        : {(r_full-l_full)/total:.0%}")
print("\nVERDICT:", "features dominate - claim holds" if (r_basic-r_full) > (r_full-l_full)
      else "the model contributes more than the features - the claim needs rewording")
