"""Run with python phase_3/build_revision.py. All inputs stay local."""
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_ROOT = Path(__file__).resolve().parent / 'inputs'
OUT = ROOT / 'outputs/phase_3_regenerated'
OUT.mkdir(parents=True, exist_ok=True)
source = INPUT_ROOT
d = pd.read_csv(source/'phase2_dataset.csv.gz')
check = json.loads((source/'phase2_validation.json').read_text())
assert len(d) == check['records'] and d.outlier_decision.eq('flag').sum() == check['pending_review']
assert set(zip(d.year, d.month)) == {(t.year,t.month) for t in pd.period_range('2019-01','2026-06',freq='M')}
cols = d.columns[6:12]
assert d[list(cols)].notna().all().all()
for i, name in enumerate(['Mixed','Imports','Domestic']):
    d[name] = d[list(cols[2*i:2*i+2])].sum(axis=1)
assert np.allclose(d[['Mixed','Imports','Domestic']].sum(axis=1), d.total_investment, rtol=0, atol=.005)
d['Period'] = d.year.astype(str)+'-'+d.month.astype(str).str.zfill(2)
d['Half'] = np.where(d.month<=6,'H1','H2')
d['Review'] = d.outlier_decision.map({'keep':'Pa sinjal','flag':'Për shqyrtim'})
d['Rows'] = 1
keys = ['year','month','Period','Half','municipality','primary_sector','Review']
nums = ['Mixed','Imports','Domestic','Rows']
a = d.groupby(keys,dropna=False)[nums].sum().reset_index()
a.columns = ['Year','Month','Period','Half','Town','Sector','Review']+nums
dictionary = pd.read_csv(INPUT_ROOT/'sector_dictionary.csv').set_index('primary_sector')
a['SectorCode'] = a.Sector.map(dictionary.sector_code)
assert a.SectorCode.notna().all()
a.Year = a.Year.astype(str)
a.Month = a.Month.astype(str).str.zfill(2)
assert a.Rows.sum()==len(d) and abs(a[nums[:3]].sum().sum()-d.total_investment.sum())<.005
csv = a.to_csv(index=False,float_format='%.2f',lineterminator='\n').encode()
(OUT/'investments.csv').write_bytes(csv)
blob = base64.b64encode(gzip.compress(csv,mtime=0)).decode()
chunks = ',\n'.join('"'+blob[i:i+24000]+'"' for i in range(0,len(blob),24000))
types = ', '.join('{"'+c+'", '+('Int64.Type' if c=='Rows' else 'Currency.Type' if c in nums else 'type text')+'}' for c in a)
m = '''let
    Raw = Binary.Decompress(Binary.FromText(Text.Combine({'''+chunks+'''}), BinaryEncoding.Base64), Compression.GZip),
    Data = Table.PromoteHeaders(Csv.Document(Raw,[Delimiter=",",Encoding=65001,QuoteStyle=QuoteStyle.Csv]))
in
    Table.TransformColumnTypes(Data, {'''+types+'}, "en-US")'
measures = {
    'Import':'SUM(Fact[Imports])','Vendore':'SUM(Fact[Domestic])','E përzier':'SUM(Fact[Mixed])',
    'Investime':'[Import]+[Vendore]+[E përzier]',
    'Janar – qershor':'CALCULATE([Investime], KEEPFILTERS(Fact[Half]="H1"))',
    'Rreshta':'SUM(Fact[Rows])',
    'Për shqyrtim':'CALCULATE([Rreshta], KEEPFILTERS(Fact[Review]="Për shqyrtim"))',
    'Pesha e importit':'VAR b = [Import]+[Vendore] RETURN IF(b>0 && [Import]>=0 && [Vendore]>=0,DIVIDE([Import],b))',
    'Pesha kombëtare':'DIVIDE([Investime],CALCULATE([Investime],REMOVEFILTERS(Fact[Town])))',
    'Pesha lokale':'DIVIDE([Investime],CALCULATE([Investime],REMOVEFILTERS(Fact[Sector])))',
    'Investime (miliardë €)':'DIVIDE([Investime],1000000000)',
    'Rreshta të plotë':'FORMAT([Rreshta],"#,0")',
    'Investime (milionë €)':'DIVIDE([Investime],1000000)',
    'Ngjyra LQ':'VAR v=[LQ] RETURN IF(ISBLANK(v),"#FFFFFF",SWITCH(TRUE(),v>2,"#B8D9D5",v>1,"#D5EAE7",v>=0.5,"#FCF2DC","#F5D9AD"))',
    'Ngjyra sezonale':'VAR v=[Investime (milionë €)] RETURN IF(ISBLANK(v),"#FFFFFF",SWITCH(TRUE(),v>=200,"#7CBCB5",v>=150,"#A8D1CD",v>=100,"#D4E7E4",v>=50,"#E9F2F1","#F4F8F7"))',
    'Origjinë e identifikuar':'VAR t=[Investime] RETURN IF(t>0 && [Import]>=0 && [Vendore]>=0 && [E përzier]>=0,DIVIDE([Import]+[Vendore],t))',
    'Pesha e importit H1':'CALCULATE([Pesha e importit],KEEPFILTERS(Fact[Half]="H1"))',
    'Rritja H1':'VAR y=SELECTEDVALUE(Fact[Year]) VAR prev=CALCULATE([Janar – qershor],REMOVEFILTERS(Fact[Year],Fact[Period]),Fact[Year]=FORMAT(VALUE(y)-1,"0")) RETURN IF(HASONEVALUE(Fact[Year]) && prev>0,DIVIDE([Janar – qershor]-prev,prev))',
    'HHI':'VAR g=CALCULATETABLE(ADDCOLUMNS(VALUES(Fact[Town]),"amt",[Investime]),REMOVEFILTERS(Fact[Town])) VAR t=SUMX(g,[amt]) RETURN IF(t>0 && MINX(g,[amt])>=0,SUMX(g,POWER(DIVIDE([amt],t),2)))',
    'Pesha kumulative':'VAR v=[Investime] VAR g=CALCULATETABLE(ADDCOLUMNS(VALUES(Fact[Town]),"amt",[Investime]),REMOVEFILTERS(Fact[Town])) VAR t=SUMX(g,[amt]) VAR town=SELECTEDVALUE(Fact[Town]) RETURN IF(HASONEVALUE(Fact[Town]) && t>0 && MINX(g,[amt])>=0,DIVIDE(SUMX(FILTER(g,[amt]>v || ([amt]=v && Fact[Town]<=town)),[amt]),t))',
    'LQ':'VAR eligible=NOT (SELECTEDVALUE(Fact[SectorCode]) IN {"S18","S20"}) VAR localTotal=CALCULATE([Investime],REMOVEFILTERS(Fact[Sector],Fact[SectorCode]),Fact[SectorCode]<>"S18",Fact[SectorCode]<>"S20") VAR nationalSector=CALCULATE([Investime],REMOVEFILTERS(Fact[Town])) VAR nationalTotal=CALCULATE([Investime],REMOVEFILTERS(Fact[Town],Fact[Sector],Fact[SectorCode]),Fact[SectorCode]<>"S18",Fact[SectorCode]<>"S20") VAR eligibleCells=CALCULATETABLE(ADDCOLUMNS(SUMMARIZE(Fact,Fact[Town],Fact[SectorCode]),"amt",[Investime]),REMOVEFILTERS(Fact[Town],Fact[Sector],Fact[SectorCode]),Fact[SectorCode]<>"S18",Fact[SectorCode]<>"S20") RETURN IF(HASONEVALUE(Fact[Town]) && HASONEVALUE(Fact[SectorCode]) && eligible && localTotal>0 && nationalSector>0 && nationalTotal>0 && MINX(eligibleCells,[amt])>=0,DIVIDE(DIVIDE(COALESCE([Investime],0),localTotal),DIVIDE(nationalSector,nationalTotal)))',
    'Sinjal mujor – Faza II':'VAR p=SELECTEDVALUE(Fact[Period]) RETURN IF(NOT ISFILTERED(Fact[Town]) && NOT ISFILTERED(Fact[Sector]) && NOT ISFILTERED(Fact[SectorCode]) && NOT ISFILTERED(Fact[Review]) && p IN {"2019-01","2020-12","2021-01","2024-09","2024-11","2025-07"},[Investime])',
    'Ngjarje reale':'IF(SELECTEDVALUE(Fact[Period])="2020-04" && NOT ISFILTERED(Fact[Town]) && NOT ISFILTERED(Fact[Sector]) && NOT ISFILTERED(Fact[Review]),[Investime])',
    'Kulm i shpjeguar':'IF(SELECTEDVALUE(Fact[Period])="2025-12" && NOT ISFILTERED(Fact[Town]) && NOT ISFILTERED(Fact[Sector]) && NOT ISFILTERED(Fact[Review]),[Investime])'
}
def save(path, data):
    path = OUT/path
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')

report = Path('Kosova.Report')
model = Path('Kosova.SemanticModel')
save('Kosova.pbip',dict(version='1.0',artifacts=[dict(report=dict(path=str(report)))],settings=dict(enableAutoRecovery=True)))
save(report/'definition.pbir',dict(version='4.0',datasetReference=dict(byPath=dict(path='../'+str(model)))))
save(model/'definition.pbism',dict(version='1.0',settings={}))
table = dict(name='Fact',columns=[dict(name=c,sourceColumn=c,dataType='int64' if c=='Rows' else 'decimal' if c in nums else 'string',summarizeBy='none',isHidden=c in nums) for c in a],
    measures=[dict(name=k,expression=v,formatString='0.00%' if k.startswith('Pesha') or k in ('Rritja H1','Origjinë e identifikuar') else '0.0000' if k=='HHI' else '0.00' if k in ('LQ','Investime (miliardë €)') else '0.0' if k=='Investime (milionë €)' else '' if k.startswith('Ngjyra') or k=='Rreshta të plotë' else '#,0' if k in ('Rreshta','Për shqyrtim') else '€ #,0.00') for k,v in measures.items()],
    partitions=[dict(name='Fact',mode='import',source=dict(type='m',expression=m.splitlines()))])
table['columns'].append(dict(name='Data',dataType='dateTime',type='calculated',expression='DATE(VALUE(Fact[Year]),VALUE(Fact[Month]),1)',formatString='yyyy-MM',summarizeBy='none'))
table['annotations']=[dict(name='PBI_ResultType',value='Table')]
save(model/'model.bim',dict(compatibilityLevel=1600,model=dict(culture='en-US',sourceQueryCulture='en-US',defaultPowerBIDataSourceVersion='powerBI_V3',discourageImplicitMeasures=True,annotations=[dict(name='PBI_QueryOrder',value='["Fact"]'),dict(name='PBI_ProTooling',value='["DevMode"]')],tables=[table])))
base = report/'definition'
def definition(path, kind, version, **kw):
    url = f'https://developer.microsoft.com/json-schemas/fabric/item/report/definition/{kind}/{version}/schema.json'
    save(base/path,{'$schema':url,**kw})

save(base/'version.json',{'$schema':'https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json','version':'2.0.0'})
definition('report.json','report','2.0.0',themeCollection=dict(baseTheme=dict(name='CY24SU10',reportVersionAtImport='5.59',type='SharedResources')),resourcePackages=[dict(name='SharedResources',type='SharedResources',items=[dict(name='CY24SU10',path='BaseThemes/CY24SU10.json',type='BaseTheme')])])
pages = ['Pasqyra','A • Koha','A • Sezonaliteti','B • Komunat','B • Specializimi','C • Origjina','C • Sektorët']
ids = [f'{i+100:020x}' for i in range(len(pages))]
definition('pages/pages.json','pagesMetadata','1.0.0',pageOrder=ids,activePageName=ids[0])
links = {'ATK':'https://www.atk-ks.org/open-data/', 'Kodi':'https://github.com/mirgetagashi/Kosovo-Investment-Analysis-PVDH_2026_27','FIEK':'https://fiek.uni-pr.edu/','Universiteti':'https://uni-pr.edu/'}

def lit(v):
    return dict(expr=dict(Literal=dict(Value=v)))

def projection(c):
    prop = dict(Expression=dict(SourceRef=dict(Entity='Fact')),Property=c)
    return dict(field={'Measure' if c in measures else 'Column':prop},queryRef='Fact.'+c,nativeQueryRef=c)

def visual(kind,x,y,w,h,title='',**roles):
    global count
    count += 1
    name = f'{count:020x}'
    v = dict(visualType=kind)
    if roles:
        states = {k:dict(projections=[projection(c) for c in fields.split('|')]) for k,fields in roles.items()}
        v['query'] = dict(queryState=states)
        if kind=='slicer':
            v['objects']=dict(data=[dict(properties=dict(mode=lit("'Dropdown'")))])
        if kind in ('lineChart','clusteredColumnChart','barChart','columnChart','lineClusteredColumnComboChart'):
            field = roles['Category']
            rank = field in ('Town','Sector')
            sort = 'Investime' if kind=='lineClusteredColumnComboChart' else roles['Y'].split('|')[0] if rank else field
            v['query']['sortDefinition']=dict(sort=[dict(field=projection(sort)['field'],direction='Descending' if rank else 'Ascending')])
        if kind=='card':
            v['objects']=dict(labels=[dict(properties=dict(labelDisplayUnits=lit('0D'),labelPrecision=lit('2D' if roles['Values'] in ('Investime (miliardë €)','Pesha e importit') else '4D' if roles['Values']=='HHI' else '0D')))])
        if kind=='lineChart':
            v.setdefault('objects',{})['categoryAxis']=[dict(properties=dict(show=lit('true'),axisType=lit("'Continuous'" if roles.get('Category')=='Data' else "'Categorical'"),preferredCategoryWidth=lit('8D')))]
        if kind=='pivotTable':
            measure=roles['Values']
            color='Ngjyra LQ' if measure=='LQ' else 'Ngjyra sezonale'
            v['objects']={'values':[{'properties':{'backColor':{'solid':{'color':{'expr':projection(color)['field']}}}},'selector':{'data':[{'dataViewWildcard':{'matchingOption':1}}],'metadata':'Fact.'+measure}}]}
    else:
        runs = [dict(value=title,textStyle=dict(fontSize='17pt',fontWeight='bold',color='#103550'))]
        runs += [dict(value='     '+k,textStyle=dict(fontSize='11pt',color='#007D79',url=url)) for k,url in links.items()]
        v['objects']=dict(general=[dict(properties=dict(paragraphs=[dict(textRuns=runs)]))])
    if title and roles:
        v['visualContainerObjects']=dict(title=[dict(properties=dict(show=lit('true'),text=lit("'"+title+"'"),fontSize=lit('12D')))])
    definition(folder/'visuals'/name/'visual.json','visualContainer','2.1.0',name=name,position=dict(x=x,y=y,width=w,height=h,z=count,tabOrder=count),visual=v)

count = 0
for i,label in enumerate(pages):
    folder = Path('pages')/ids[i]
    definition(folder/'page.json','page','2.0.0',name=ids[i],displayName=label,displayOption='FitToPage',width=1320,height=790)
    visual('textbox',14,4,1290,50,'Kosovë   /   '+label+'      2019 – qershor 2026')
    for j,(key,title) in enumerate(zip(['Year','Town','Sector','Review'],['Viti','Komuna','Sektori','Kontrolli • Faza II'])):
        visual('slicer',16+324*j,56,312,86,title,Values=key)
    if i==0:
        for j,(c,title) in enumerate([('Investime (miliardë €)','Investime (miliardë €)'),('Rreshta të plotë','Rreshta burimorë'),('Për shqyrtim','Për shqyrtim'),('Pesha e importit','Pesha e importit')]):
            visual('card',16+324*j,150,312,120,title,Values=c)
        visual('clusteredColumnChart',16,285,730,465,'Janar – qershor çdo vit (€)',Category='Year',Y='Janar – qershor')
        visual('donutChart',760,285,540,465,'Përbërja e investimeve (€)',Y='Vendore|Import|E përzier')
    if i==1:
        visual('lineChart',16,153,1280,440,'Investimet mujore (€) • sinjalet e Fazës II në nivel kombëtar',Category='Data',Y='Investime|Sinjal mujor – Faza II|Ngjarje reale|Kulm i shpjeguar')
        visual('tableEx',16,610,1280,155,'Kontrolli i rreshtave sipas muajit',Values='Period|Investime|Rreshta|Për shqyrtim')
    if i==2:
        visual('pivotTable',16,150,1280,380,'Sezonaliteti • milionë €',Rows='Year',Columns='Month',Values='Investime (milionë €)')
        visual('clusteredColumnChart',16,550,1280,220,'Rritja janar–qershor ndaj vitit paraprak',Category='Year',Y='Rritja H1')
    if i==3:
        visual('barChart',16,150,640,610,'Renditja e komunave (€)',Category='Town',Y='Investime')
        visual('card',665,150,635,125,'HHI kombëtar (0–1)',Values='HHI')
        visual('lineClusteredColumnComboChart',665,290,635,475,'Pareto • pesha dhe pesha kumulative',Category='Town',Y='Pesha kombëtare',Y2='Pesha kumulative')
    if i==4:
        visual('pivotTable',16,150,1280,610,'LQ • sektorët e përshtatshëm sipas metodologjisë së Fazës I',Rows='Town',Columns='SectorCode',Values='LQ')
    if i==5:
        visual('columnChart',16,150,640,610,'Origjina sipas vitit (€) • 2026 vetëm H1',Category='Year',Y='Vendore|Import|E përzier')
        visual('lineChart',670,150,630,610,'Pesha e importit • janar–qershor çdo vit',Category='Year',Y='Pesha e importit H1')
    if i==6:
        visual('scatterChart',16,150,750,610,'Mbulueshmëria dhe pesha e importit sipas sektorit',Category='Sector',X='Origjinë e identifikuar',Y='Pesha e importit',Size='Investime',Tooltips='Import|Vendore|E përzier')
        visual('barChart',780,150,520,610,'Pesha e importit sipas sektorit',Category='Sector',Y='Pesha e importit')
from static_revision import render
render(d,OUT,links,INPUT_ROOT)
