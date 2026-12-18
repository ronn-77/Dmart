import pandas as pd, numpy as np, json
from scipy.stats import pearsonr, ttest_ind, f_oneway, gaussian_kde
import warnings; warnings.filterwarnings('ignore')

RAW = pd.read_csv('DMart_South_India_Sales_Data.csv', parse_dates=['Order Date'])
RAW['Year'] = RAW['Order Date'].dt.year.astype(int)
NUMERIC_COLS = ['Sales','Discount','Profit','Quantity','Profit Margin (%)']
DF = RAW[NUMERIC_COLS + ['Year']].dropna(subset=NUMERIC_COLS).reset_index(drop=True)

out = {}

# Descriptive stats
stats = {}
for c in NUMERIC_COLS:
    s = DF[c]
    key = c.replace(' ','_').replace('(','').replace(')','').replace('%','pct')
    stats[key] = {'mean':round(float(s.mean()),3),'median':round(float(s.median()),3),'std':round(float(s.std()),3),
                  'min':round(float(s.min()),3),'max':round(float(s.max()),3),'skew':round(float(s.skew()),3),
                  'kurt':round(float(s.kurt()),3),'q1':round(float(s.quantile(.25)),3),'q3':round(float(s.quantile(.75)),3),'n':len(s)}
out['stats'] = stats

# KDE
kdes = {}
for c in NUMERIC_COLS:
    s = DF[c].dropna()
    kde = gaussian_kde(s)
    x = np.linspace(float(s.min()), float(s.max()), 60)
    y = kde(x)
    key = c.replace(' ','_').replace('(','').replace(')','').replace('%','pct')
    kdes[key] = {'x':[round(v,4) for v in x.tolist()],'y':[round(v,8) for v in y.tolist()]}
out['kdes'] = kdes

# Pearson/Spearman correlation
pc = DF[NUMERIC_COLS].corr(method='pearson').round(3)
sc = DF[NUMERIC_COLS].corr(method='spearman').round(3)
out['pearson'] = pc.values.tolist()
out['spearman'] = sc.values.tolist()
out['corr_cols'] = NUMERIC_COLS

# Pairs
pairs = []
for i,c1 in enumerate(NUMERIC_COLS):
    for c2 in NUMERIC_COLS[i+1:]:
        r,p = pearsonr(DF[c1], DF[c2])
        pairs.append({'c1':c1,'c2':c2,'r':round(float(r),3),'p':round(float(p),5),'sig':bool(p<0.05)})
pairs.sort(key=lambda x: abs(x['r']), reverse=True)
out['pairs'] = pairs

# Discount band
DISC_BINS=[0.10,0.15,0.20,0.25,0.30,0.35]
DISC_LABELS=['10-15%','15-20%','20-25%','25-30%','30-35%']
DF['Band'] = pd.cut(DF['Discount'],bins=DISC_BINS,labels=DISC_LABELS,include_lowest=True)
bs = DF.groupby('Band',observed=True).agg(Avg_Qty=('Quantity','mean'),Avg_Sales=('Sales','mean'),
     Avg_Profit=('Profit','mean'),Avg_Margin=('Profit Margin (%)','mean'),Orders=('Sales','count')).reset_index()
bs['Band'] = bs['Band'].astype(str)
out['disc_bands'] = bs.to_dict('records')

# Hypothesis tests
disc = DF['Discount'].values; qty = DF['Quantity'].values; profit = DF['Profit'].values; margin = DF['Profit Margin (%)'].values
hi = DF[DF['Discount']>=0.25]; lo = DF[DF['Discount']<0.25]

def eff_r(r): return 'Weak' if abs(r)<0.3 else ('Moderate' if abs(r)<0.6 else 'Strong')
def cd(a,b):
    d = np.sqrt((np.std(a,ddof=1)**2+np.std(b,ddof=1)**2)/2)
    return float((np.mean(a)-np.mean(b))/(d if d!=0 else 1))
def eta(f,k,n): return float((f*(k-1))/((f*(k-1))+(n-k)))

r1,p1 = pearsonr(disc,qty); r2,p2 = pearsonr(disc,margin)
t3,p3 = ttest_ind(hi['Quantity'],lo['Quantity'],equal_var=False)
t4,p4 = ttest_ind(hi['Profit'],lo['Profit'],equal_var=False)
bgs = [DF[DF['Band']==b]['Quantity'].dropna().values for b in DISC_LABELS if len(DF[DF['Band']==b])>1]
f5,pf5 = f_oneway(*bgs)
yg = [DF[DF['Year']==yr]['Sales'].dropna().values for yr in sorted(DF['Year'].unique())]
f6,pf6 = f_oneway(*yg)
n5 = sum(len(g) for g in bgs)

out['hyp'] = [
  {'n':1,'stat':f'r = {r1:.4f}','p':round(float(p1),5),'dof':len(DF)-2,'effect':f'r={r1:.4f} ({eff_r(r1)})','ok':bool(p1<0.05),'q':'Discount vs Quantity (Pearson)','h0':'Discount and Quantity are uncorrelated (r=0)','h1':'There is a significant linear correlation'},
  {'n':2,'stat':f'r = {r2:.4f}','p':round(float(p2),5),'dof':len(DF)-2,'effect':f'r={r2:.4f} ({eff_r(r2)})','ok':bool(p2<0.05),'q':'Discount vs Profit Margin (Pearson)','h0':'Discount and Profit Margin are uncorrelated','h1':'There is a significant correlation'},
  {'n':3,'stat':f't = {t3:.4f}','p':round(float(p3),5),'dof':len(hi)+len(lo)-2,'effect':f'd={cd(hi["Quantity"].values,lo["Quantity"].values):.4f}','ok':bool(p3<0.05),'q':'High vs Low Discount: Quantity (Welch t)','h0':'Mean Quantity is the same in both groups','h1':'High-discount orders differ in Quantity','hi_mean':round(float(hi["Quantity"].mean()),2),'lo_mean':round(float(lo["Quantity"].mean()),2)},
  {'n':4,'stat':f't = {t4:.4f}','p':round(float(p4),5),'dof':len(hi)+len(lo)-2,'effect':f'd={cd(hi["Profit"].values,lo["Profit"].values):.4f}','ok':bool(p4<0.05),'q':'High vs Low Discount: Profit (Welch t)','h0':'Mean Profit is the same in both groups','h1':'Profit differs between discount groups','hi_mean':round(float(hi["Profit"].mean()),2),'lo_mean':round(float(lo["Profit"].mean()),2)},
  {'n':5,'stat':f'F = {f5:.4f}','p':round(float(pf5),5),'dof':len(bgs)-1,'effect':f'eta2={eta(f5,len(bgs),n5):.4f}','ok':bool(pf5<0.05),'q':'ANOVA: Quantity across Discount Bands','h0':'Mean Quantity is equal across all discount bands','h1':'At least one band has a different mean Quantity'},
  {'n':6,'stat':f'F = {f6:.4f}','p':round(float(pf6),5),'dof':len(yg)-1,'effect':f'eta2={eta(f6,len(yg),len(DF)):.4f}','ok':bool(pf6<0.05),'q':'ANOVA: Sales across Years (2015-2018)','h0':'Mean Sales is equal across all years','h1':'At least one year has a different mean Sales'},
]

# scatter sample
samp = DF.sample(min(1500,len(DF)),random_state=42)[['Discount','Profit Margin (%)','Quantity','Sales']].copy()
out['scatter'] = {'disc':samp['Discount'].round(4).tolist(),'margin':samp['Profit Margin (%)'].round(2).tolist(),'qty':samp['Quantity'].tolist(),'sales':samp['Sales'].round(0).tolist()}

# year stats for dist
out['years'] = sorted(DF['Year'].unique().tolist())

with open('outputs/stats_data.json','w') as f:
    json.dump(out, f)
print('Done: outputs/stats_data.json')
