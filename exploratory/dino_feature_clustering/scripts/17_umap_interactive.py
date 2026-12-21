"""Step 17. Interactive page for the UMAP maps of step 16: ``outputs/html/umap_interactive.html``.

Reads the saved maps (``umap_blocks.npz``) and scores (``metrics_umap_blocks.json``); nothing is recomputed.
One WebGL plot is on the page at a time. Menus pick the population, block set, distance, seed and colouring.
Hover shows the diffraction frame (with the patch outlined for patch maps); click lists the 8 nearest points in the map.
Map data is written as three lazily loaded scripts, ``data/umapi_<population>.js`` (int16 coordinates, base64).
If ``outputs/crystals.csv`` exists (``18_crystals.py``), the formula, crystal system and lattice of each crystal are
shown on hover and offered as colourings; crystals without an entry are drawn grey as "unknown".

    .venv/bin/python scripts/17_umap_interactive.py
"""

import base64
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs" / "analysis"
HTML = ROOT / "outputs" / "html"
POPS = {"frames": "frames", "single centre": "single", "sampled patches": "sampled"}


def quantize(emb: np.ndarray) -> dict:
    lo, hi = emb.min(0).astype(np.float64), emb.max(0).astype(np.float64)
    q = np.round((emb - lo) / np.maximum(hi - lo, 1e-9) * 65000 - 32500).astype("<i2")
    return {"lo": lo.tolist(), "hi": hi.tolist(), "b64": base64.b64encode(q.tobytes()).decode()}


def crystals(n: int) -> dict:
    """Formula, crystal system, lattice and space group of each crystal; empty strings where unknown."""
    out = {k: [""] * n for k in ("formula", "system", "lattice", "group", "note")}
    path = ROOT / "outputs" / "crystals.csv"
    if path.exists():
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                i = int(r["number"])
                out["formula"][i], out["system"][i] = r["formula"], r["crystal_system"]
                out["lattice"][i], out["group"][i] = r["lattice"], r["space_group_symbol"]
                out["note"][i] = r.get("note", "")
    return out


def main() -> None:
    spec = importlib.util.spec_from_file_location("blocks14", ROOT / "scripts" / "14_blocks.py")
    b14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b14)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    physics = np.load(ANALYSIS / "physics_targets.npz")
    base = np.load(ANALYSIS / "patch.npz")
    saved = np.load(ANALYSIS / "umap_blocks.npz")
    metrics = json.load(open(ANALYSIS / "metrics_umap_blocks.json"))
    _, off_all = b14.targets_of_patches(labels)
    rows = {"sampled patches": saved["rows_sampled"], "single centre": saved["rows_single"]}

    frame = {"specimen": labels["frame_specimen"].astype(int).tolist(),
             "angle": labels["frame_alpha_mrad"].astype(float).tolist(),
             "thickness": labels["frame_thickness"].astype(int).tolist(),
             "crystal": crystals(len(labels["specimens"]))}
    strong_all = np.minimum(physics["n strong"].reshape(-1), 2)
    radius_all = base["prop_radius"].reshape(-1)

    maps = {p: {} for p in POPS}
    for key in saved.files:
        if "|" not in key:
            continue
        pop, name, metric, seed, nb, md = key.split("|")
        if nb != "n=15" or md != "min_dist=0.1":
            continue
        maps[pop].setdefault(name, {})[f"{metric}|{seed.split()[1]}"] = quantize(saved[key])

    (HTML / "data").mkdir(exist_ok=True)
    for pop, short in POPS.items():
        meta = {"names": list(maps[pop]), "maps": maps[pop],
                "scores": {n: {m: metrics[pop][n][m] for m in ("euclidean", "cosine")} for n in maps[pop]}}
        if pop == "frames":
            meta["frame"] = np.arange(2500).tolist()
        else:
            r = rows[pop]
            meta["frame"] = (r // 256).tolist()
            meta["pos"] = (r % 256).tolist()
            meta["strong"] = strong_all[r].astype(int).tolist()
            meta["radius"] = np.round(radius_all[r], 1).tolist()
            if pop == "single centre":
                meta["offset"] = off_all[r].astype(float).round(1).tolist()
        text = f"window.UMAPI=window.UMAPI||{{}};window.UMAPI[{json.dumps(short)}]={json.dumps(meta, separators=(',', ':'))};"
        (HTML / "data" / f"umapi_{short}.js").write_text(text)
        print(pop, f"{len(text) / 1e6:.1f} MB")
    (HTML / "data" / "umapi_frame.js").write_text("window.UMAPF=" + json.dumps(frame, separators=(",", ":")) + ";")
    (HTML / "umap_interactive.html").write_text(PAGE)
    print("written", HTML / "umap_interactive.html")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>UMAP maps, interactive</title>
<style>
body{font-family:sans-serif;margin:0;color:#222}
header{padding:12px 18px}h1{font-size:18px;margin:0 0 6px}
.controls{display:flex;gap:14px;flex-wrap:wrap;align-items:center;padding:0 18px 8px}
.controls label{font-size:13px}.note{font-size:12px;color:#555}
.wrap{display:flex;gap:12px;padding:0 18px}#plot{flex:1;height:640px;min-width:0}
.side{width:290px}.kv{font-size:12px;line-height:1.5}
.thumb{position:relative;width:280px;height:280px;background-size:100% 100%;border:1px solid #999}
.box{position:absolute;border:2px solid #ff3b30;box-sizing:border-box}
.dot{position:absolute;width:6px;height:6px;margin:-3px 0 0 -3px;background:#ffeb3b;border:1px solid #000;border-radius:50%}
#scores{padding:6px 18px;font-size:13px}
#gallery{padding:8px 18px 20px;display:flex;gap:8px;flex-wrap:wrap}
.card{width:140px;font-size:11px}.card .thumb{width:140px;height:140px}
</style></head><body>
<header><h1>UMAP maps by block set (interactive)</h1>
<div class="note">Maps from step 16: standardized tokens, PCA to 50, UMAP with 15 neighbours and min_dist 0.1. One plot at a time.
Hover a point to see its frame. Click a point to list its 8 nearest points in the map. <a href="umap_blocks.html">Static version</a> ·
<a href="index.html">Index</a></div></header>
<div class="controls">
 <label>Points <select id="pop"><option value="frames">frames (2,500)</option>
  <option value="single">patches with one strong centre (20,000)</option><option value="sampled">sampled patches (40,000)</option></select></label>
 <label>Block set <select id="set"></select></label>
 <label>Distance <select id="metric"><option>cosine</option><option>euclidean</option></select></label>
 <label>Seed <select id="seed"><option>0</option><option>1</option><option>2</option></select></label>
 <label>Colour by <select id="color"></select></label>
</div>
<div id="scores"></div>
<div class="wrap"><div id="plot"></div>
 <div class="side"><div class="thumb" id="thumb"></div><div class="kv" id="info"><b>Hover a point</b></div></div></div>
<div id="gallery"></div>
<script src="plotly.min.js"></script><script src="data/umapi_frame.js"></script>
<script>
const $=id=>document.getElementById(id);
const F=window.UMAPF,C=F.crystal;
const SYSTEM_COLOURS={cubic:'#d62728',hexagonal:'#ff7f0e',trigonal:'#bcbd22',tetragonal:'#2ca02c',orthorhombic:'#17becf',monoclinic:'#1f77b4',triclinic:'#9467bd'};
const PALETTE=['#d62728','#1f77b4','#2ca02c','#ff7f0e','#9467bd','#8c564b','#e377c2','#17becf','#bcbd22','#7f7f7f','#aec7e8','#ffbb78','#98df8a','#ff9896','#c5b0d5','#c49c94'];
const UNKNOWN='unknown',GREY='#cfcfcf';
const STRUCTURE=[['system','crystal system'],['lattice','lattice (from the space group)']];
function crystalName(g){return 'crystal '+g+(C.formula[g]?' ('+[C.formula[g],C.system[g],C.group[g]].filter(Boolean).join(', ')+')':'');}
const SPEC=Array.from({length:34},(_,i)=>i);
function hues(n){return SPEC.slice(0,n).map(i=>`hsl(${Math.round(360*i/n)},${i%3?78:55}%,${i%2?42:62}%)`);}
const COLOURS={
 frames:[['thickness','thickness (Å)'],['angle','convergence angle'],['specimen','crystal']].concat(STRUCTURE),
 single:[['row','row offset of centre (px)'],['col','column offset of centre (px)'],['angle','convergence angle'],
  ['thickness','thickness (Å)'],['radius','distance from pattern centre (px)'],['specimen','crystal']].concat(STRUCTURE),
 sampled:[['radius','distance from pattern centre (px)'],['strong','strong centres in patch'],['angle','convergence angle'],
  ['thickness','thickness (Å)'],['specimen','crystal']].concat(STRUCTURE)};
const LIMITS={row:[0,16],col:[0,16],radius:[0,180],strong:[0,2],thickness:[20,500]};
let D=null,POP=null,XY=null,hooked=false;
function decode(m){const b=atob(m.b64),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);
 const q=new Int16Array(u.buffer),n=q.length/2,x=new Float32Array(n),y=new Float32Array(n);
 for(let i=0;i<n;i++){x[i]=m.lo[0]+(q[2*i]+32500)/65000*(m.hi[0]-m.lo[0]);y[i]=m.lo[1]+(q[2*i+1]+32500)/65000*(m.hi[1]-m.lo[1]);}
 return [x,y];}
function load(pop){return new Promise(res=>{
 if(window.UMAPI&&window.UMAPI[pop])return res();
 const s=document.createElement('script');s.src='data/umapi_'+pop+'.js';s.onload=res;document.head.appendChild(s);});}
function valueOf(c,i){const f=D.frame[i];
 if(c==='thickness')return F.thickness[f];if(c==='angle')return F.angle[f];if(c==='specimen')return F.specimen[f];
 if(c==='system')return C.system[F.specimen[f]]||UNKNOWN;if(c==='lattice')return C.lattice[F.specimen[f]]||UNKNOWN;
 if(c==='radius')return D.radius[i];if(c==='strong')return D.strong[i];
 if(c==='row')return D.offset[i][0];if(c==='col')return D.offset[i][1];}
function describe(i){const f=D.frame[i];let t='frame '+f+' · '+crystalName(F.specimen[f])+' · '+F.angle[f]+' mrad · '+F.thickness[f]+' Å';
 if(D.pos){const p=D.pos[i];t+=' · patch row '+Math.floor(p/16)+', col '+(p%16)+' · '+D.radius[i].toFixed(0)+' px from centre · strong centres '+D.strong[i];
  if(D.offset)t+=' · centre offset ('+D.offset[i][0]+', '+D.offset[i][1]+')';}return t;}
function thumb(el,i,px){el.style.backgroundImage='url(img/'+String(D.frame[i]).padStart(5,'0')+'.jpg)';el.innerHTML='';
 if(D.pos){const k=px/256,p=D.pos[i],r=Math.floor(p/16)*16*k,c=(p%16)*16*k;
  el.innerHTML='<div class="box" style="left:'+c+'px;top:'+r+'px;width:'+16*k+'px;height:'+16*k+'px"></div>'+
   (D.offset?'<div class="dot" style="left:'+(c+D.offset[i][1]*k)+'px;top:'+(r+D.offset[i][0]*k)+'px"></div>':'');}}
function fmt(x){return x==null?'':(100*x).toFixed(0)+'%';}
function scores(){const s=D.scores[$('set').value][$('metric').value];
 let t='<b>This map</b> (mean of three seeds): share of a point\'s 10 nearest (full features) that stay among its 10 nearest in the map: '+fmt(s['feature neighbours kept']);
 if(s['pixel neighbours kept']!=null)t+=', from the pixels '+fmt(s['pixel neighbours kept']);
 if(s['centre offset R2, 15 map neighbours']!=null)t+=' · centre offset R² from the map '+s['centre offset R2, 15 map neighbours'].toFixed(2)+
  ' (linear read-out on the same features '+s['centre offset R2, linear read-out (step 14)'].toFixed(2)+')';
 if(s['seed agreement']!=null)t+=' · two seeds agree on '+fmt(s['seed agreement'])+' of a point\'s neighbours';
 $('scores').innerHTML=t;}
function draw(){
 const pop=$('pop').value;D=window.UMAPI[pop];
 const m=D.maps[$('set').value][$('metric').value+'|'+$('seed').value];XY=decode(m);
 const c=$('color').value,n=XY[0].length,size=pop==='frames'?5:3;
 const text=Array.from({length:n},(_,i)=>describe(i)),idx=Array.from({length:n},(_,i)=>i);
 const base={type:'scattergl',mode:'markers',hovertemplate:'%{text}<extra></extra>'};
 let traces=[];
 const structure=c==='system'||c==='lattice';
 if(c==='angle'||c==='specimen'||structure){
  const groups=new Map();for(let i=0;i<n;i++){const g=valueOf(c,i);if(!groups.has(g))groups.set(g,[]);groups.get(g).push(i);}
  // Unknown first, so that it is drawn underneath the crystals whose structure is known.
  const keys=[...groups.keys()].sort((a,b)=>structure?(a===UNKNOWN?-1:b===UNKNOWN?1:a.localeCompare(b)):a-b);
  const named=keys.filter(g=>g!==UNKNOWN);
  const colour=g=>c==='specimen'?hues(34)[g]:c==='angle'?{1:'#1f77b4',2:'#2ca02c',4:'#d62728'}[g]:
   g===UNKNOWN?GREY:c==='system'?SYSTEM_COLOURS[g]:PALETTE[named.indexOf(g)%PALETTE.length];
  keys.forEach(g=>{const ii=groups.get(g);
   traces.push(Object.assign({},base,{x:ii.map(i=>XY[0][i]),y:ii.map(i=>XY[1][i]),text:ii.map(i=>text[i]),customdata:ii,
    name:c==='angle'?g+' mrad':c==='specimen'?crystalName(g):g+' ('+ii.length+')',
    marker:{size:size,color:colour(g),opacity:g===UNKNOWN?0.5:1}}));});
 }else{
  const lim=LIMITS[c];
  traces=[Object.assign({},base,{x:Array.from(XY[0]),y:Array.from(XY[1]),text:text,customdata:idx,showlegend:false,
   marker:{size:size,color:idx.map(i=>valueOf(c,i)),colorscale:'Viridis',cmin:lim[0],cmax:lim[1],showscale:true,
    colorbar:{title:{text:$('color').selectedOptions[0].textContent}}}})];
 }
 Plotly.react('plot',traces,{margin:{l:40,r:10,t:10,b:40},xaxis:{title:{text:'UMAP 1'},zeroline:false},
  yaxis:{title:{text:'UMAP 2'},zeroline:false},hovermode:'closest'},{responsive:true,displaylogo:false}).then(()=>{
  if(!hooked){hooked=true;$('plot').on('plotly_hover',e=>show(e.points[0].customdata));
   $('plot').on('plotly_click',e=>neighbours(e.points[0].customdata));}});
 scores();
 if(structure){const total=C.system.length,known=(c==='lattice'?C.lattice:C.system).filter(Boolean).length;
  const what=c==='lattice'?'The lattice (crystal system with the centering of the space group)':'The crystal system';
  $('scores').innerHTML+='<br><b>Structure:</b> '+what+' is known for '+(known===total?'all '+total:known+' of '+total)+' crystals'+
   (known<total?'; the others are drawn grey.':'.')+C.note.map((t,i)=>t?' Crystal '+i+' is drawn with its catalog structure (second assignment, '+t+').':'').join('');}
 $('gallery').innerHTML='';}
function show(i){thumb($('thumb'),i,280);const f=D.frame[i];
 $('info').innerHTML=describe(i).split(' · ').join('<br>');}
function neighbours(i){const x=XY[0],y=XY[1],d=[];
 for(let j=0;j<x.length;j++)d.push([(x[j]-x[i])**2+(y[j]-y[i])**2,j]);d.sort((a,b)=>a[0]-b[0]);
 const list=d.slice(0,9).map(e=>e[1]);const sameF=list.slice(1).filter(j=>F.specimen[D.frame[j]]===F.specimen[D.frame[i]]).length;
 const sameA=list.slice(1).filter(j=>F.angle[D.frame[j]]===F.angle[D.frame[i]]).length;
 $('gallery').innerHTML='<div class="note" style="width:100%">Clicked point (red border) and its 8 nearest in this map. Same crystal: '+sameF+
  ' of 8. Same convergence angle: '+sameA+' of 8.</div>'+list.map((j,k)=>'<div class="card"><div class="thumb" id="g'+k+'"'+
  (k===0?' style="border:2px solid #ff3b30"':'')+'></div>'+describe(j).split(' · ').slice(0,4).join('<br>')+'</div>').join('');
 list.forEach((j,k)=>thumb($('g'+k),j,140));}
async function setPop(){const pop=$('pop').value;await load(pop);D=window.UMAPI[pop];
 const names=D.names,s=$('set'),keep=s.value;s.innerHTML=names.map(n=>'<option>'+n+'</option>').join('');
 if(names.includes(keep))s.value=keep;else if(names.includes('2+3+4'))s.value='2+3+4';
 $('color').innerHTML=COLOURS[pop].map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');
 draw();}
$('pop').onchange=setPop;['set','metric','seed','color'].forEach(id=>$(id).onchange=draw);
setPop();
</script></body></html>
"""

if __name__ == "__main__":
    main()
