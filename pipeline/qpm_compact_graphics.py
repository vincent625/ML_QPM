"""Offline compact report graphics, shared by the live plugin and fleet publisher."""
from pathlib import Path
from collections import defaultdict
from html import escape
from html.parser import HTMLParser
from itertools import groupby
from urllib.parse import quote
import csv,json,math,os,re
import xml.etree.ElementTree as ET

NAMES={'same_run':'Same run','same_instrument':'Same instrument','all_instruments':'All instruments'}
def read(p):return json.loads(p.read_text())
def h(x):return escape(str('' if x is None else x),quote=True)
def num(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None
def fi(x):
    v=num(x);return 'not recorded' if v is None else f'{v:,.0f}'
def ok(x):return str(x).strip().lower() in ('true','1','1.0')
def lane_text(v):
    s=str(v or '').strip()
    if not re.fullmatch(r'\d+(?:_\d+)*',s):return 'Lane '+(s or 'unrecorded')
    lanes=[int(x) for x in s.split('_')]
    if len(lanes)==1:return 'Lane '+str(lanes[0])
    if len(lanes)>2 and lanes==list(range(lanes[0],lanes[-1]+1)):return f'Lanes {lanes[0]}–{lanes[-1]}'
    return 'Lanes '+', '.join(map(str,lanes))
def link(d,p,s):
    if not p.is_file():raise FileNotFoundError(p)
    return '<a href="'+h(quote(os.path.relpath(p,d),safe='/'))+'">'+h(s)+'</a>'
def groups(src):
    out=defaultdict(list)
    with (src/'barcode_dropout_calls.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            m=r['material_type']
            if m in ('DNA','RNA') and (ok(r.get('is_planned')) or ok(r.get('is_control'))):out[m].append(r)
    for rs in out.values():rs.sort(key=lambda r:num(r.get('planned_order')) or 0)
    return out
def affected(g):
    result=[]
    for m,rs in sorted(g.items()):
        for label,text in [('low_yield_candidate','low yield'),('overrepresented_candidate','overrepresented')]:
            seq=sorted({int(float(r['planned_order'])) for r in rs if not ok(r['is_control']) and r.get('grouping_label')==label and num(r['planned_order']) is not None})
            spans=[]
            for _,gg in groupby(enumerate(seq),lambda t:t[1]-t[0]):
                v=[k for i,k in gg];spans.append(str(v[0]) if len(v)==1 else f'{v[0]}–{v[-1]}')
            if spans:result.append(m+' '+', '.join(spans)+' ('+text+')')
    return '; '.join(result)
def bars(g):
    if not g:return '<p>No recorded barcode counts.</p>'
    blocks=[]
    for mat,rs in sorted(g.items()):
        mx=max([num(r['read_count']) or 0 for r in rs]+[1]);height=6+len(rs)*18
        items=[]
        for i,r in enumerate(rs):
            v=num(r['read_count']);ctrl=ok(r['is_control']);lab=r.get('grouping_label')
            c='#889793' if ctrl else {'low_yield_candidate':'#b94b10','comparison_candidate':'#0875a6','overrepresented_candidate':'#76518c'}.get(lab,'#889793')
            name='BC '+fi(r['planned_order'])+(' · control' if ctrl else '');y=11+i*18
            items.append(f'<g><title>{h(name)}: {fi(v)} reads · {h(lab)}</title><text x="0" y="{y+3}" fill="#193737" font-size="11">{h(name)}</text><rect x="90" y="{y-5}" width="211" height="8" fill="#eef3ee"/>')
            if v is not None and v>=0:items.append(f'<rect x="90" y="{y-5}" width="{211*v/mx:.5f}" height="8" fill="{c}"/>')
            items.append(f'<text x="388" y="{y+3}" text-anchor="end" fill="{c}" font-size="11" font-weight="600">{fi(v)}</text></g>')
        blocks.append(f'<div class="bars" style="max-width:460px;margin:6px auto"><b>{mat} · final assigned reads</b><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 {height}" style="width:100%;height:auto;max-height:none;display:block" role="img" aria-label="{mat} barcode reads, linear from zero">{"".join(items)}</svg></div>')
    if sum(map(len,g.values()))>14:return '<div style="max-height:228px;overflow:auto" tabindex="0" aria-label="All barcode yields">'+''.join(blocks)+'</div><small>Scroll for all recorded barcodes.</small>'
    return ''.join(blocks)

class IndependentSVG(HTMLParser):
    """Extract the exact curve vector displayed on each independent comparison card."""
    def __init__(self):
        super().__init__(convert_charrefs=False);self.row=None;self.view=None;self.depth=0;self.buf=[];self.plots={}
    def handle_starttag(self,t,atts):
        a=dict(atts)
        if t=='div' and 'data-panel' in a:self.row=int(a['data-slot']) if a['data-panel']=='independent' else None
        if t=='article':self.view=a.get('data-view')
        if t=='svg' and self.row and self.view:self.depth+=1
        if self.depth:self.buf.append(self.get_starttag_text())
    def handle_startendtag(self,t,atts):
        if self.depth:self.buf.append(self.get_starttag_text())
    def handle_endtag(self,t):
        if self.depth:
            self.buf.append('</'+t+'>')
            if t=='svg':
                self.depth-=1
                if not self.depth:self.plots[self.row,self.view]=''.join(self.buf);self.buf=[]
        if t=='article':self.view=None
    def handle_data(self,data):
        if self.depth:self.buf.append(h(data))
    def handle_entityref(self,s):
        if self.depth:self.buf.append('&'+s+';')
    def handle_charref(self,s):
        if self.depth:self.buf.append('&#'+s+';')

def evidence_svg(browser,stat,case_title,case_label,low,*,assumed=False):
    parser=IndependentSVG();parser.feed(browser);modes=list(NAMES)[1:] if low else list(NAMES)
    stats={(int(s['position']),s['view']):s for s in stat if s['display']=='independent' and s.get('op') is not None}
    
    w=430*len(modes)+30;slots=sorted(set(k[0] for k in stats)) or [1];height=104+249*len(slots)+30
    root=ET.Element('svg',{'xmlns':'http://www.w3.org/2000/svg','viewBox':f'0 0 {w} {height}','width':str(w),'height':str(height),'font-family':'system-ui,sans-serif','role':'img','aria-label':'Independent waveform evidence by display position and comparison view'})
    def txt(x,y,t,size=13,weight='400'):
        el=ET.SubElement(root,'text',{'x':str(x),'y':str(y),'font-size':str(size),'font-weight':weight,'fill':'#1d393b'});el.text=str(t)
    ET.SubElement(root,'rect',{'width':'100%','height':'100%','fill':'#f6f7f3'})
    txt(18,27,case_title,20,'700');txt(18,49,case_label[:132]);txt(18,69,'Independent discovery · ordinal display positions, not workflow order. See report for path AUC, peer counts and full statistics.',12)
    for j,mode in enumerate(modes):txt(j*430+18,94,NAMES[mode],17,'700')
    for i,slot in enumerate(slots):
        for j,mode in enumerate(modes):
            key=(slot,mode);x=18+430*j;y=103+249*i;r=stats.get(key)
            ET.SubElement(root,'rect',{'x':str(x-4),'y':str(y),'width':'421','height':'238','fill':'white','stroke':'#ccdcd4','rx':'5'})
            if not r:txt(x+5,y+27,'No qualifying event at this position.');continue
            txt(x+5,y+24,(f'Waveform {r["waveform_number"]} of {r["waveform_total"]} · debug op {r["op"]}' if r.get("waveform_number") else f'Debug op {r["op"]} · waveform number unavailable')+(' · tie' if (num(r.get('tie_n')) or 0)>1 else ''),15,'700')
            name=str(r.get('display_step') or r.get('step') or '').replace('_',' ')
            txt(x+5,y+43,name[:54]+('…' if len(name)>54 else ''),12)
            if key in parser.plots:
                vv=ET.fromstring(parser.plots[key]);vv.attrib.pop('style',None);vv.attrib.update(x=str(x+7),y=str(y+48),width='400',height='141');root.append(vv)
            else:txt(x+5,y+111,'Waveform unavailable for this comparison.',12)
            def val(k):
                v=num(r.get(k));return 'N/A' if v is None else f'{v:.4g}'
            txt(x+5,y+207,f'D {val("d")}   ·   E {val("e")}   ·   {r.get("tier")}',14,'600')
            txt(x+5,y+226,('Group AUC '+val('auc')+'   ·   BH' if mode=='same_run' else 'Joint BY')+'-adjusted p '+val('q'),12)
    txt(18,height-7,('Conditional analysis: cross-instrument amplitudes assumed comparable, not verified. ' if assumed else '')+
        'The historical pools overlap. Ranked findings are not causal diagnoses.',12)
    return ET.tostring(root,encoding='unicode')
