"""Check report numbers against saved aggregate records; no prediction access."""
from pathlib import Path
import csv,hashlib,json,re
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parents[1]
def readcsv(path):
    with (ROOT/path).open() as f:return list(csv.DictReader(f))
source=(ROOT/'paper/main.tex').read_text()
checks=[]
def require(ok,description):
    if not ok:raise AssertionError(description)
    checks.append(description)
def table(label):
    for block in re.findall(r'\\begin\{table\*?\}.*?\\end\{table\*?\}',source,re.S):
        if '{'+label+'}' in block:return block
    raise AssertionError(label)
def row(block,label):
    return next(line for line in block.splitlines() if line.startswith(label+' &'))
def nums(line):return re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?',line.replace(',',''))
labels={'L1':'L1 lexical history','GRU':'GRU full prefix','Wh':'Wh selected history','Wh_schema':'Wh + schema','Wh_revision':'Wh + revision','Wh_both':'Wh + both','Wh_counts':'Wh + counts','Wh_capacity':'Wh + current capacity'}
three=readcsv('reference_results/final_consistency/pooled_summary.csv')
five=readcsv('reference_results/five_seed_robustness/pooled_summary.csv')
for r in [x for x in three if float(x['target'])==.1]:
    line=row(table('tab:final_oof'),labels[r['family']]);cells=line.split('&')[2:]
    metrics=[('macro_f1',1,4),('episode_detection_within_1',100,1),('clean_trajectory_far',100,1),('exit_false_alarm_rate',100,1)]
    for cell,(key,scale,digits) in zip(cells,metrics):
        actual=nums(cell);expected=[f"{float(r[key+'_mean'])*scale:.{digits}f}"]
        if r[key+'_sd']:expected.append(f"{float(r[key+'_sd'])*scale:.{digits}f}")
        require(actual==expected,f"three-seed {r['family']} {key}")
for r in [x for x in five if float(x['target'])==.1]:
    name=labels[r['family']].replace(' selected history','')
    actual=nums(row(table('tab:five_seed'),name).split('&')[1])
    require(actual==[f"{float(r[k]):.4f}" for k in ['macro_f1_mean','macro_f1_sd']],f"five-seed {r['family']} mean/sample SD")
for r in readcsv('reference_results/evidence_selection/development_summary.csv'):
    if r['model'] not in ['L0_C1','L1_C1','Wc_lr0.0003','Wh_lr0.0003']:continue
    label={'L0':'L0 current lexical','L1':'L1 lexical history','Wc':'Wc current evidence','Wh':'Wh selected history'}[r['family']]
    actual=nums(row(table('tab:archived_dev'),label).split('&')[2])
    expected=[f"{float(r['macro_f1_mean']):.4f}"]
    if r['macro_f1_sd']:expected.append(f"{float(r['macro_f1_sd']):.4f}")
    require(actual==expected,f"archived dev {r['family']}")
for family,label in labels.items():
    if family in ['L1','GRU']:continue
    display=row(table('tab:new_dev'),label.replace(' selected history','')).split('&')[1:]
    for rate,cell in zip([.0003,.001],display):
        score,epoch=nums(cell);bank=ROOT/f'reference_results/final_consistency/development_banks/screen__{family}__seed467__rate{rate:g}/complete.json'
        saved=json.loads(bank.read_text())['candidates'];r=next(x for x in saved if x['epoch']==int(epoch))
        require(f"{r['macro_f1']:.4f}"==score,f"saved development score {family}/{rate}/{epoch}")
# Use saved unrounded differences, never differences of rounded table entries.
for stage in ['final_consistency','five_seed_robustness']:
    records=json.loads((ROOT/f'reference_results/{stage}/paired_intervals.json').read_text())
    for r in records:
        if r['target']!=.1 or r['contrast'] not in ['Wh_both minus Wh','Wh_both minus Wh_counts','Wh_both minus Wh_capacity']:continue
        m=r['metrics']['macro_f1'];fmt=f"[{m['ci95'][0]:.4f},{m['ci95'][1]:.4f}]"
        require(fmt in source.replace(' ',''),f"saved paired CI {stage}/{r['contrast']}")
        require(f"{m['difference']:+.4f}" in source,f"saved paired contrast {stage}/{r['contrast']}")
# The extension's monitoring prose deliberately gives point estimates only.
for family in ['Wh','Wh_both']:
    r=next(x for x in five if x['family']==family and float(x['target'])==.1)
    for k in ['episode_detection_within_1_mean','clean_trajectory_far_mean']:
        require(f"{100*float(r[k]):.2f}\\%" in source,f"five-seed monitoring point {family}/{k}")
require(r'\icmlauthor{Ang Qi}{}' in source,'Ang Qi retained')
require(r'\usepackage[accepted]{icml2021}' in source,'ICML 2021 style retained')
for title in ['Introduction','Related Work','Dataset and Evaluation','Methods','Experiments','Discussion','Conclusion']:
    require('\\section{'+title+'}' in source,title)
require(r'\begin{abstract}' in source,'abstract')
refs=set(re.findall(r'@\w+\s*\{([^,]+),',(ROOT/'paper/main.bib').read_text()))
cited={x.strip() for match in re.findall(r'\\cite\w*\{([^}]+)\}',source) for x in match.split(',')}
require(cited<=refs,'all citation keys exist')
pdf=PdfReader(ROOT/'paper/final_report.pdf');texts=[p.extract_text() for p in pdf.pages]
require(len(texts)==7 and texts[6].lstrip().startswith('References'),'six content pages plus one reference page')
require(pdf.metadata.author=='Ang Qi','PDF author')
require(all('??' not in text for text in texts),'no unresolved PDF references')
scope=json.loads((ROOT/'docs/review_scope.json').read_text())
# Source scope file is immutable and contains no personal judgment strings.
require(scope['final_model_completed']==18 and scope['extraction_completed']==8 and scope['extraction_pending_blank_unreviewed']==12 and scope['reviewed_final_model_schema_available_cases']==[2] and scope['reviewed_final_model_revision_available_cases']==[],'review counts and availability retained')
report={'checks':checks,'count':len(checks),'content_pages':6,'reference_pages':1,'citations':len(cited),'metric_recomputation':False,'test_payload_access':False}
(ROOT/'build').mkdir(exist_ok=True)
(ROOT/'build/release_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
