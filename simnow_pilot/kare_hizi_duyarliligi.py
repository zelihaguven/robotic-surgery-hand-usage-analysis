"""Kare hızının ve yumuşatmanın yol uzunluğuna etkisi (SimNow 2 pilotu).

M4'ün uç izlerini seyreltir, yolu yeniden hesaplar ve M5'teki gibi her seferinde bir katılımcıyı
dışarıda bırakarak metreye çevirir. Seyreltmede bütün başlangıç kaydırmalarının ortalaması alınır.
Çalıştırma: python3 kare_hizi_duyarliligi.py sonuclar
"""
import pandas as pd,numpy as np,sys
D=sys.argv[1]
def blok(b):
    i=np.flatnonzero(b);k=np.flatnonzero(np.diff(i)>1);return [(i[s],i[e]) for s,e in zip(np.r_[0,k+1],np.r_[k,len(i)-1])]
def yum(xy):
    s=pd.DataFrame(xy).rolling(3,center=True,min_periods=1).median().to_numpy(copy=True);s[np.isnan(xy).any(1)]=np.nan;return s
def yol(xy,k,w,ad,med,off):
    T=0
    for b,s in blok(k):
        z=xy[b:s+1][off::ad]
        if len(z)<2: continue
        z=(yum(z) if med else z)/w;v=np.flatnonzero(~np.isnan(z[:,0]))
        for i,j in zip(v[:-1],v[1:]):
            if (j-i-1)*ad<=25: T+=np.hypot(*(z[j]-z[i]))
    return T
M=pd.read_csv(D+'/m4_metrikler.csv');M=M[M.nokta=='uc'].set_index('anahtar');R=pd.read_csv(D+'/m4_referans_yan_yana.csv').set_index('anahtar')
HIZ={1:'5',2:'2,5',3:'1,67',5:'1'};out=[]
for a in M.index:
    t=pd.read_csv(f'{D}/{a}_iz.csv');w=round(M.sol_yol_px[a]/M.sol_yol_gw[a])
    for el,ref in(('sol','simnow_cadiere_yol_m'),('sag','simnow_fenestrated_yol_m')):
        k=t.kullan.astype(bool).values.copy()
        if f'{el}_disla' in t:k&=~t[f'{el}_disla'].astype(bool).values
        xy=t[[f'{el}_uc_x',f'{el}_uc_y']].values
        r={'a':a[:5],'el':el,'ref':R.loc[a,ref],'kontrol':M.loc[a,f'{el}_yol_gw']}
        for ad in HIZ:
            for med in(1,0): r[(ad,med)]=np.mean([yol(xy,k,w,ad,med,o) for o in range(ad)])
        out.append(r)
d=pd.DataFrame(out);assert (abs(d[(1,1)]-d.kontrol)<.01).all()
S=[]
for ad in HIZ:
    for med in(1,0):
        c=(ad,med);or_=d[c]/d[(1,1)];e=[]
        for a in d.a.unique():
            tr,te=d[d.a!=a],d[d.a==a];kt=(tr.ref*tr[c]).sum()/(tr[c]**2).sum();e+=list(abs(kt*te[c]-te.ref))
        S.append({'kare_hizi_fps':round(5/ad,2),'medyan':'3 kare' if med else 'yok','yol_orani_ort':or_.mean(),'yol_orani_min':or_.min(),'yol_orani_max':or_.max(),'MAE_m':np.mean(e)})
S=pd.DataFrame(S).round(3);S.to_csv(D+'/kare_hizi_duyarliligi.csv',index=False);print(S.to_string(index=False))
