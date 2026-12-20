from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

NAVY, TEAL, GOLD, GREY = '#143453','#007C78','#E99E40','#50647A'
ORIGINS = [NAVY, TEAL, GOLD]
SHORT = ['Administrim publik','Akomodim','Ekonomi familjare','Patundshmëri','Shëndetësi','Shërbime të tjera','Organizata ndërkombëtare','Financa','Profesionale','Arsim','Arte','Bujqësi','Energji','Ujë dhe mbetje','Industri nxjerrëse','Industri përpunuese','Informim','Aktivitet i munguar','Ndërtim','Person fizik','Shërbime administrative','Transport','Tregti']

def render(d, out, links, root):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':NAVY,
        'axes.labelcolor':NAVY,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
        'xtick.color':GREY,'ytick.color':GREY})
    t='total_investment'
    dic=pd.read_csv(root/'sector_dictionary.csv')
    dic['short']=SHORT
    short=dic.set_index('sector_code').short
    d=d.assign(Code=d.primary_sector.map(dic.set_index('primary_sector').sector_code))
    h=d[d.month<=6].groupby('year')[t].sum()/1e6
    monthly=d.groupby('Period')[t].sum()/1e6
    towns=d.groupby('municipality')[t].sum().sort_values(ascending=False)
    share=towns/towns.sum()
    hhi=(share**2).sum()
    mat=d[d.Code.isin(dic.loc[dic.sector_eligible,'sector_code'])].pivot_table(index='municipality',columns='Code',values=t,aggfunc='sum',fill_value=0).reindex(index=sorted(towns.index))
    assert not (mat<0).any().any()
    lq=mat.div(mat.sum(axis=1).replace(0,np.nan),axis=0).div((mat.sum()/mat.sum().sum()).replace(0,np.nan))
    origin=d[['Domestic','Imports','Mixed']].sum()
    annual=d[d.month<=6].groupby('year')[['Domestic','Imports','Mixed']].sum()
    sector=d.groupby('Code')[['Domestic','Imports','Mixed',t]].sum()
    sector['coverage']=(sector.Domestic+sector.Imports)/sector[t].where(sector[t]>0)
    sector['ratio']=sector.Imports/(sector.Domestic+sector.Imports).where(sector.Domestic+sector.Imports>0)
    sector.loc[(sector.Domestic<0)|(sector.Imports<0),'ratio']=np.nan
    sector.loc[(sector[['Domestic','Imports','Mixed']]<0).any(axis=1),'coverage']=np.nan
    reviews=pd.read_csv(root/'monthly_review.csv')
    reviews=reviews[reviews.measure.eq(t)].assign(Period=lambda x:x.year.astype(str)+'-'+x.month.astype(str).str.zfill(2))
    palette={'uncertain':GOLD,'genuine_event':TEAL,'false_signal':GREY}
    figures=out/'figures'
    figures.mkdir(exist_ok=True)
    def page(title,note):
        f=plt.figure(figsize=(14,8),facecolor='white')
        f.text(.045,.94,'KOSOVË  /  INVESTIMET E DEKLARUARA  •  FAZA III',color=TEAL,weight='bold',fontsize=11)
        f.text(.045,.865,title,fontsize=22,weight='bold')
        f.text(.045,.815,note,fontsize=11,color=GREY)
        f.text(.045,.035,'Burimi  •  ATK, Faza I dhe Faza II  |  2019 – qershor 2026',color=GREY,fontsize=9)
        for j,(k,url) in enumerate(links.items()):
            f.text(.58+.10*j,.035,k,url=url,color=TEAL,weight='bold',fontsize=10)
        return f
    def finish(f,name,pdf):
        pdf.savefig(f)
        f.savefig(figures/(name+'.png'),dpi=145)
        plt.close(f)
    def panel(f,x,y,w,h,title):
        ax=f.add_axes([x,y,w,h]); ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=12)
        ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
        return ax
    with PdfPages(out/'Investimet.pdf') as pdf:
        f=page('Pasqyra e investimeve','Krahasimi i viteve përdor të njëjtën periudhë janar–qershor.')
        for x,v,n in zip([.05,.31,.56,.79],[f'{d[t].sum()/1e9:.2f} miliardë €',f'{len(d):,}',f'{d.outlier_decision.eq("flag").sum():,}',f'{origin.Imports/(origin.Imports+origin.Domestic):.2%}'],['Investime totale','Rreshta burimorë','Për shqyrtim','Pesha e importit']):
            f.text(x,.72,v,fontsize=21,weight='bold',color=TEAL); f.text(x,.68,n,fontsize=10)
        ax=panel(f,.07,.19,.51,.38,'Janar–qershor • milionë €')
        bars=ax.bar(h.index,h,color=[NAVY]*7+[TEAL]); ax.bar_label(bars,fmt='%.0f',fontsize=10); ax.set_ylim(0,h.max()*1.18)
        ax=panel(f,.60,.18,.35,.42,'Origjina • përqindje ndaj totalit')
        ax.pie(origin,colors=ORIGINS,wedgeprops={'width':.40,'edgecolor':'white'},startangle=90,autopct='%1.1f%%',pctdistance=.77,textprops={'color':'white','weight':'bold','fontsize':10})
        ax.legend([f'{n}: {v/1e9:.2f} mld €' for n,v in zip(['Vendore','Import','E përzier'],origin)],loc='lower center',bbox_to_anchor=(.5,-.22),ncol=1,frameon=False,fontsize=10)
        finish(f,'01_overview',pdf)
        f=page('A • Ecuria mujore dhe rastet e Fazës II','Sinjalet e pasigurta kërkojnë shqyrtim. Prilli 2020 është ngjarje reale; dhjetori 2025 është sinjal i shpjeguar.')
        ax=panel(f,.07,.18,.88,.53,'Investimet mujore • milionë €')
        x=np.arange(len(monthly)); ax.plot(x,monthly,color=NAVY,lw=1.8)
        for decision,g in reviews.groupby('decision'):
            periods=g.Period.unique(); pos=[monthly.index.get_loc(p) for p in periods]
            ax.scatter(pos,monthly.loc[periods],color=palette[decision],label={'uncertain':'Për shqyrtim','genuine_event':'Ngjarje reale','false_signal':'Sinjal i shpjeguar'}[decision],s=45,zorder=3)
        ax.set_xticks([0,12,24,36,48,60,72,89],['2019','2020','2021','2022','2023','2024','2025','Qer 2026']); ax.legend(loc='upper left',frameon=False,ncol=3)
        for p,offset in [('2024-09',(-90,14)),('2025-12',(-80,12)),('2020-04',(4,-23))]:
            ax.annotate(f'{p}: {monthly[p]:.1f}',(monthly.index.get_loc(p),monthly[p]),xytext=offset,textcoords='offset points',fontsize=10,weight='bold')
        finish(f,'02_monthly',pdf)
        f=page('A • Sezonaliteti dhe rritja vjetore','Qelizat e bardha në 2026 përfaqësojnë muajt pa të dhëna. Rritja krahason janar–qershor në çdo vit.')
        a=d.pivot_table(index='year',columns='month',values=t,aggfunc='sum')/1e6
        ax=panel(f,.07,.39,.80,.33,'Investime mujore • milionë €'); im=ax.imshow(a,aspect='auto',cmap='YlGnBu',vmin=0); ax.grid(False)
        ax.set_xticks(range(12),['Jan','Shk','Mar','Pri','Maj','Qer','Kor','Gus','Sht','Tet','Nën','Dhj']); ax.set_yticks(range(len(a)),a.index)
        for (r,c),v in np.ndenumerate(a.to_numpy()):
            if np.isfinite(v): ax.text(c,r,f'{v:.0f}',ha='center',va='center',fontsize=9,color='white' if v>140 else NAVY)
        f.colorbar(im,ax=ax,pad=.01,shrink=.9)
        ax=panel(f,.08,.13,.84,.18,'Ndryshimi ndaj janar–qershorit të vitit paraprak'); growth=h.pct_change().dropna()*100; bars=ax.bar(growth.index,growth,color=[TEAL if v>=0 else GOLD for v in growth]); ax.bar_label(bars,fmt='%.1f%%',fontsize=9,padding=2); ax.axhline(0,color=GREY,lw=.8); ax.set_ylim(min(-15,growth.min()*1.35),max(25,growth.max()*1.35))
        finish(f,'03_seasonality',pdf)
        f=page('B • Harta dhe përqendrimi gjeografik',f'HHI = {hhi:.4f} (shkalla 0–1). Prishtina përbën {share.iloc[0]:.2%} të totalit.')
        ax=f.add_axes([.055,.14,.40,.61]); geo=json.loads((root/'kosovo_municipalities.geojson').read_text(encoding='utf-8'))
        cross=pd.read_csv(root/'municipality_crosswalk.csv').set_index('boundary_name').municipality
        patches=[]; vals=[]; seen=set()
        for feature in geo['features']:
            name=feature['properties']['shapeName']; town=cross.loc[name]; seen.add(town)
            geom=feature['geometry']; polys=[geom['coordinates']] if geom['type']=='Polygon' else geom['coordinates']
            for poly in polys:
                patches.append(Polygon(poly[0],closed=True)); vals.append(100*share[town])
        assert seen==set(towns.index)
        pc=PatchCollection(patches,cmap='YlGnBu',norm=Normalize(0,share.max()*100),linewidth=.65,edgecolor='white'); pc.set_array(np.array(vals)); ax.add_collection(pc); ax.autoscale_view(); ax.set_aspect(1/np.cos(np.deg2rad(42.6))); ax.axis('off'); f.colorbar(pc,ax=ax,shrink=.65,label='Pesha kombëtare (%)')
        f.text(.06,.115,'Kufijtë: geoBoundaries ADM2 (burimi i Fazës I).',fontsize=9,color=GREY)
        ax=panel(f,.58,.23,.35,.44,'10 komunat me investimet më të larta'); b=towns.head(10)/1e6
        bars=ax.barh(range(len(b)),b,color=[TEAL]+[NAVY]*9); ax.set_yticks(range(len(b)),b.index.str.title()); ax.invert_yaxis(); ax.set_xlim(0,b.max()*1.18); ax.bar_label(bars,fmt='%.0f',padding=3,fontsize=9); ax.set_xlabel('Milionë €')
        finish(f,'04_map',pdf)
        f=page('B • Pareto dhe HHI',f'{(share.cumsum()<.8).sum()+1} komuna mbulojnë 80% të vlerës. HHI {hhi:.4f} përmbledh përqendrimin e të gjitha 38 komunave.')
        ax=panel(f,.07,.24,.84,.48,'Pesha e komunave dhe mbulimi kumulativ (%)'); xx=np.arange(len(share)); ax.bar(xx,share*100,color=TEAL); ax.set_xticks(xx,share.index.str.title(),rotation=75,ha='right',fontsize=7); ax.set_ylim(0,45); ax.set_ylabel('Pesha (%)')
        ax2=ax.twinx(); ax2.plot(xx,share.cumsum()*100,color=GOLD,lw=2.5); ax2.axhline(80,color=GREY,ls='--',lw=.8); ax2.set_ylim(0,105); ax2.set_ylabel('Kumulative (%)')
        finish(f,'05_pareto',pdf)
        for ii, part in enumerate([lq.iloc[:19], lq.iloc[19:]],1):
            f=page(f'B • Location Quotient (LQ)  |  {ii}/2','LQ > 1: specializim relativ. Pa vlerë: emërues zero. S18 dhe S20 përjashtohen sipas Fazës I.')
            ax=f.add_axes([.10,.20,.85,.54]); im=ax.imshow(part,cmap='BrBG',vmin=0,vmax=2,aspect='auto'); ax.set_xticks(range(len(part.columns)),part.columns,fontsize=9); ax.set_yticks(range(len(part)),part.index.str.title(),fontsize=8); ax.tick_params(length=0)
            for (r,c),v in np.ndenumerate(part.to_numpy()):
                ax.text(c,r,f'{v:.2f}' if np.isfinite(v) else '–',ha='center',va='center',fontsize=7.1,color='white' if np.isfinite(v) and abs(v-1)>.70 else NAVY)
            for p,chunk in enumerate(np.array_split(part.columns,3)):
                f.text(.06+.31*p,.16,'  •  '.join(f'{c} {short[c]}' for c in chunk[:2]),fontsize=8)
                f.text(.06+.31*p,.13,'  •  '.join(f'{c} {short[c]}' for c in chunk[2:4]),fontsize=8)
                f.text(.06+.31*p,.10,'  •  '.join(f'{c} {short[c]}' for c in chunk[4:6]),fontsize=8)
                f.text(.06+.31*p,.07,'  •  '.join(f'{c} {short[c]}' for c in chunk[6:]),fontsize=8)
            finish(f,f'06_lq_{ii}',pdf)
        f=page('C • Origjina e investimeve','Pesha e importit = import / (import + vendore). Kategoria e përzier përfshihet në total.')
        ax=panel(f,.07,.20,.47,.50,'Vlera sipas vitit • milionë €'); years=d.groupby('year')[['Domestic','Imports','Mixed']].sum()/1e6; years.plot.bar(stacked=True,color=ORIGINS,ax=ax,rot=0); ax.legend(['Vendore','Import','E përzier'],frameon=False,fontsize=9); ax.set_xlabel('2026: vetëm janar–qershor')
        ax=panel(f,.60,.20,.34,.50,'Pesha e importit • janar–qershor'); ratio=100*annual.Imports/(annual.Domestic+annual.Imports); ax.plot(ratio.index,ratio,'o-',color=TEAL,lw=2.5); ax.set_ylim(0,max(ratio)*1.30); ax.set_ylabel('%'); ax.set_xticks(ratio.index,ratio.index,rotation=45)
        for yr,v in ratio.items(): ax.annotate(f'{v:.1f}',(yr,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        finish(f,'07_origin',pdf)
        f=page('C • Mbulueshmëria dhe pesha e importit','Çdo pikë përfaqëson një sektor; madhësia e saj pasqyron investimet. Pesha interpretohet bashkë me mbulueshmërinë.')
        ax=panel(f,.075,.17,.60,.54,'Sektorët me raport të përcaktuar'); s=sector.dropna(subset=['ratio','coverage']); ax.scatter(s.coverage*100,s.ratio*100,s=30+500*s[t]/s[t].max(),c=[GOLD if k in ['S10','S22'] else TEAL for k in s.index],alpha=.75,edgecolor='white')
        ax.set_xlabel('Origjinë e identifikuar (%)'); ax.set_ylabel('Import ndaj origjinës së identifikuar (%)'); ax.set_xlim(0,105); ax.set_ylim(0,max(60,s.ratio.max()*115))
        for code in ['S10','S22']:
            row=s.loc[code]; ax.annotate(short[code],(row.coverage*100,row.ratio*100),xytext=(8,8),textcoords='offset points',weight='bold')
        for y,code in [(.59,'S22'),(.38,'S10')]:
            row=s.loc[code]; f.text(.72,y,short[code],fontsize=15,weight='bold',color=TEAL)
            f.text(.72,y-.055,f'{row.ratio:.2%} pesha e importit',fontsize=12)
            f.text(.72,y-.095,f'{row.coverage:.2%} mbulueshmëri',fontsize=12)
            f.text(.72,y-.135,f'{row[t]/1e6:.2f} milionë € total',fontsize=10,color=GREY)
        finish(f,'08_scatter',pdf)
    lq.to_csv(out/'LQ.csv',float_format='%.6f')
    summary={'rows':int(len(d)),'flagged':int(d.outlier_decision.eq('flag').sum()),'total':float(d[t].sum()),'months':int(len(monthly)),'hhi':float(hhi),'skenderaj_mining_lq':float(lq.loc['SKENDERAJ','S15']),'skenderaj_mining_local':float(mat.loc['SKENDERAJ','S15']/mat.loc['SKENDERAJ'].sum()),'mining_national':float(mat.S15.sum()/mat.sum().sum()),'jan_jun_2026':float(h.loc[2026]*1e6),'jan_jun_growth':float(h.pct_change().loc[2026]),'origin':origin.to_dict(),'top1':float(share.iloc[0]),'transport':sector.loc['S22'].to_dict(),'education':sector.loc['S10'].to_dict(),'negative_lq_cells':int((mat<0).sum().sum())}
    (out/'validation_numbers.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')


