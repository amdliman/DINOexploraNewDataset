"""Step 4. Interactive pages from the saved analysis.

    .venv/bin/python scripts/04_html.py                      # block-2 tokens (the main pages)
    .venv/bin/python scripts/04_html.py --variant b2_5_8_11  # tokens of blocks 2, 5, 8 and 11 together (after step 9)

A variant is written to ``outputs/html/<variant>/`` and shares the frame images and plotly.js of the main pages.

Writes ``outputs/html/``: ``index.html`` (summary and score tables), ``frames.html`` (one point per frame),
``patches.html`` (one point per patch token) and ``overlay.html`` (cluster map on top of each diffraction frame).
The folder is self-contained and opens from disk; keep its ``img/`` and ``data/`` folders next to the pages.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs" / "analysis"
FEATURES = ROOT / "outputs" / "features"
HTML = ROOT / "outputs" / "html"
ASSET = ""                      # path from a page to the shared img/ folder and plotly.min.js
VARIANT = None                  # None for the block-2 pages
VARIANTS = {
    "b2_5_8_11": {
        "name": "blocks 2 + 5 + 8 + 11",
        "patch": ("patch, represented by its tokens from blocks 2, 5, 8 and 11 of DINOv3 ViT-S/16, concatenated and "
                  "standardized (1,536 values)"),
        "overlay": "its combined token (blocks 2, 5, 8 and 11, standardized)",
    },
    "physics": {
        "name": "physics-aligned (blocks 2 + 5 + 8 + 11)",
        "patch": ("patch, represented by thirteen physical quantities predicted from its tokens of blocks 2, 5, 8 and 11 "
                  "(a supervised reduction fitted on the training crystals)"),
        "overlay": "its physics-aligned representation (blocks 2, 5, 8 and 11 projected onto thirteen physical quantities)",
    },
}
# Physical quantities of 10_physics.py offered as colourings: key in physics_targets.npz, label, patch level or not.
EXTRA = (("n strong", "strong Bragg centres in patch", True), ("disk coverage", "Bragg disk coverage of patch", True),
         ("disk overlap", "disk overlap in patch", True), ("disk multiplicity", "overlapping disks per pixel", True),
         ("kinematic intensity", "kinematic intensity (log)", True),
         ("excess over kinematic", "excess over kinematic (log ratio)", True),
         ("scattered fraction", "scattered fraction of frame", False),
         ("kinematic agreement", "agreement with kinematic pattern", False))


def physics_targets() -> dict:
    path = ROOT / "outputs" / "analysis" / "physics_targets.npz"
    return dict(np.load(path)) if path.exists() else {}
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


def rounded(a: np.ndarray, digits: int) -> list:
    return np.round(a.astype(np.float64), digits).tolist()


# ---------------------------------------------------------------------------------------------------------------------
# Shared page parts
# ---------------------------------------------------------------------------------------------------------------------

STYLE = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;color:#1b1f24;background:#fafbfc}
header{padding:10px 18px;background:#fff;border-bottom:1px solid #d8dee4}
header h1{font-size:18px;margin:0 0 4px}
header p{margin:2px 0;font-size:13px;color:#57606a;max-width:1100px}
nav a{margin-right:14px;font-size:13px}
.controls{padding:8px 18px;background:#fff;border-bottom:1px solid #d8dee4;display:flex;flex-wrap:wrap;gap:14px;
 align-items:center;font-size:13px}
.controls label{display:flex;gap:6px;align-items:center}
select,input[type=range]{font-size:13px}
.wrap{display:flex;gap:12px;padding:12px 18px;align-items:flex-start}
#plot{flex:1;min-width:0;height:720px;background:#fff;border:1px solid #d8dee4}
.side{width:300px;flex:none;background:#fff;border:1px solid #d8dee4;padding:10px;font-size:13px}
.side canvas,.side img{display:block;image-rendering:pixelated;border:1px solid #d8dee4;background:#000}
.side h3{font-size:13px;margin:10px 0 4px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin-top:8px}
.kv b{font-weight:600;color:#57606a}
table{border-collapse:collapse;font-size:13px;background:#fff}
th,td{border:1px solid #d8dee4;padding:4px 9px;text-align:right}
th:first-child,td:first-child{text-align:left}
th{background:#f3f5f7}
.swatch{display:inline-block;width:12px;height:12px;border:1px solid #0003;vertical-align:-1px;margin-right:5px}
.note{font-size:12px;color:#57606a}
main{padding:14px 18px;max-width:1150px}
main h2{font-size:16px;margin:22px 0 6px}
main p,main li{font-size:14px;line-height:1.45}
"""

NAV = ('<nav><a href="index.html">Summary</a><a href="frames.html">Frames</a><a href="patches.html">Patches</a>'
       '<a href="overlay.html">Cluster overlay</a></nav>')


def compare_ready() -> bool:
    base = ROOT / "outputs" / "analysis"
    return all((base / f).exists() for f in ("metrics_physics.json", "physics_targets.npz", "b2_5_8_11/patch.npz",
                                              "physics/patch.npz"))


def nav() -> str:
    out = NAV
    if VARIANT is not None:
        out = out.replace("</nav>", '<a href="../index.html">Block-2 pages</a></nav>')
    if compare_ready():
        out = out.replace("</nav>", f'<a href="{ASSET}compare.html">Compare representations</a></nav>')
    if blocks_ready():
        out = out.replace("</nav>", f'<a href="{ASSET}blocks.html">Which blocks</a></nav>')
    return out


def blocks_ready() -> bool:
    return (ROOT / "outputs" / "analysis" / "metrics_blocks.json").exists()


def titled(title: str) -> str:
    return title if VARIANT is None else f"{title}: {VARIANTS[VARIANT]['name']}"

COMMON_JS = """
const CLUSTER_COLORS=['#e6194b','#3cb44b','#4363d8','#f58231','#911eb4','#42d4f4','#f032e6','#bfef45','#fabed4',
 '#469990','#dcbeff','#9a6324','#ffe119','#800000','#aaffc3','#808000','#ffd8b1','#000075','#a9a9a9','#000000',
 '#7f7fff','#ff7f7f','#7fff7f','#bf5fff'];
function manyColors(n){const out=[];for(let i=0;i<n;i++){const h=Math.round(360*i/n);const l=i%2?42:62;const s=i%3?78:55;
 out.push(`hsl(${h},${s}%,${l}%)`);}return out;}
function pad(n,w){return String(n).padStart(w,'0');}
function imgPath(frame){return 'img/'+pad(frame,5)+'.jpg';}
function byId(id){return document.getElementById(id);}
"""


def page(title: str, intro: str, body: str, scripts: list[str], script: str) -> str:
    tags = "".join(f'<script src="{ASSET + s if s == "plotly.min.js" else s}"></script>' for s in scripts)
    common = COMMON_JS.replace("return 'img/'", f"return '{ASSET}img/'")
    title = titled(title)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{STYLE}</style></head><body><header><h1>{title}</h1>{intro}{nav()}</header>{body}{tags}"
            f"<script>{common}{script}</script></body></html>")


# ---------------------------------------------------------------------------------------------------------------------
# Frames page
# ---------------------------------------------------------------------------------------------------------------------

FRAMES_BODY = """
<div class="controls">
 <label>Features <select id="set"></select></label>
 <label>Frames <select id="subset"></select></label>
 <label>UMAP neighbours <select id="nb"></select></label>
 <label>Colour by <select id="color"></select></label>
 <span class="note">Hover a point to see its diffraction frame. Click a point to see the frames next to it in the map.</span>
</div>
<div class="wrap"><div id="plot"></div>
 <div class="side"><img id="thumb" width="280" height="280" alt="">
  <div class="kv" id="info"><b>Hover a point</b><span></span></div></div></div>
<div id="gallery" style="padding:0 18px 18px"><span class="note">Click a point: its 8 nearest frames in this map appear here.</span></div>
"""

FRAMES_JS = """
const D=window.FRAMES;
const sets=[...new Set(Object.keys(D.views).map(k=>k.split('|')[0]))];
const subsets=[...new Set(Object.keys(D.views).map(k=>k.split('|')[1]))];
function fill(id,items){const s=byId(id);items.forEach(([v,t])=>{const o=document.createElement('option');o.value=v;
 o.textContent=t;s.appendChild(o);});}
fill('set',sets.map(s=>[s,s]));fill('subset',subsets.map(s=>[s,s]));fill('nb',D.neighbors.map(n=>[n,n]));
fill('color',[['specimen','specimen (crystal)'],['alpha','convergence angle'],['thickness','thickness'],
 ['centres','Bragg centres in frame']].concat(Object.keys(D.extra||{}).map(k=>[k,D.extra[k].label]))
 .concat([['heldout','held-out specimen']]).concat(D.ks.map(k=>['k'+k,'cluster, k = '+k])));
const specimenColors=manyColors(D.specimenNames.length);
const angleColors={1:'#1f77b4',2:'#2ca02c',4:'#d62728'};
function describe(f){return {specimen:D.specimenNames[D.specimen[f]]+(D.heldOut[f]?' (held out)':''),
 angle:D.alpha[f]+' mrad',thickness:D.thickness[f]+' \\u00c5',centres:D.centres[f]};}
function draw(){
 const view=D.views[byId('set').value+'|'+byId('subset').value];
 const xy=view['umap_n'+byId('nb').value];const rows=view.rows;const c=byId('color').value;
 current={xy:xy,rows:rows};
 const text=rows.map(f=>{const d=describe(f);return d.specimen+' \\u00b7 '+d.angle+' \\u00b7 '+d.thickness;});
 let traces=[];
 const base={type:'scattergl',mode:'markers',hovertemplate:'%{text}<extra></extra>'};
 const extra=(D.extra||{})[c];
 if(c==='thickness'||c==='centres'||extra){
  const v=rows.map(f=>extra?extra.values[f]:(c==='thickness'?D.thickness[f]:D.centres[f]));
  const barTitle=extra?extra.label:(c==='thickness'?'thickness (\\u00c5)':'centres');
  traces=[Object.assign({},base,{x:xy[0],y:xy[1],text:text,customdata:rows,showlegend:false,
   marker:{size:6,color:v,colorscale:'Viridis',showscale:true,colorbar:{title:{text:barTitle}}}})];
 }else{
  let key,name,color;
  if(c==='specimen'){key=i=>D.specimen[rows[i]];name=g=>D.specimenNames[g]+(D.heldOutSpecimens.includes(g)?' *':'');color=g=>specimenColors[g];}
  else if(c==='alpha'){key=i=>D.alpha[rows[i]];name=g=>g+' mrad';color=g=>angleColors[g];}
  else if(c==='heldout'){key=i=>D.heldOut[rows[i]];name=g=>g?'held-out specimens':'training specimens';color=g=>g?'#d62728':'#9aa5b1';}
  else{const cl=view['clusters_'+c];key=i=>cl[i];name=g=>'cluster '+g;color=g=>CLUSTER_COLORS[g%CLUSTER_COLORS.length];}
  const groups=new Map();
  for(let i=0;i<rows.length;i++){const g=key(i);if(!groups.has(g))groups.set(g,[]);groups.get(g).push(i);}
  [...groups.keys()].sort((a,b)=>a-b).forEach(g=>{const idx=groups.get(g);
   traces.push(Object.assign({},base,{x:idx.map(i=>xy[0][i]),y:idx.map(i=>xy[1][i]),text:idx.map(i=>text[i]),
    customdata:idx.map(i=>rows[i]),name:name(g),marker:{size:6,color:color(g),opacity:0.85}}));});
 }
 const layout={margin:{l:40,r:10,t:30,b:40},xaxis:{title:{text:'UMAP 1'},zeroline:false},yaxis:{title:{text:'UMAP 2'},zeroline:false},
  hovermode:'closest',legend:{font:{size:11}},title:{text:rows.length+' frames \\u00b7 '+byId('set').value+' \\u00b7 '+byId('subset').value,font:{size:13}}};
 Plotly.react('plot',traces,layout,{responsive:true,displaylogo:false}).then(()=>{
  if(!window.__hooked){window.__hooked=true;byId('plot').on('plotly_hover',ev=>show(ev.points[0].customdata));
   byId('plot').on('plotly_click',ev=>neighbours(ev.points[0].customdata));}});
}
let current=null;
function neighbours(f){
 const xy=current.xy,rows=current.rows,i=rows.indexOf(f);if(i<0)return;
 const d=rows.map((g,j)=>[(xy[0][j]-xy[0][i])**2+(xy[1][j]-xy[1][i])**2,g]);d.sort((a,b)=>a[0]-b[0]);
 const list=d.slice(0,9).map(e=>e[1]);
 const same=list.slice(1).filter(g=>D.specimen[g]===D.specimen[f]).length;
 byId('gallery').innerHTML='<div class="note" style="margin-bottom:6px">The clicked frame (yellow) and its 8 nearest frames in this map. '+
  'Green border: same crystal ('+same+' of 8).</div><div style="display:flex;gap:8px;flex-wrap:wrap">'+list.map((g,j)=>{const dd=describe(g);
  const border=j===0?'#e6b800':(D.specimen[g]===D.specimen[f]?'#3cb44b':'#c9d1d9');
  return '<div style="width:136px;font-size:11px"><img class="nb" src="'+imgPath(g)+'" width="128" height="128" style="display:block;border:4px solid '+border+
   ';background:#000"><div>'+dd.specimen+'<br>'+dd.angle+' \u00b7 '+dd.thickness+'</div></div>';}).join('')+'</div>';
}
function show(f){byId('thumb').src=imgPath(f);const d=describe(f);
 byId('info').innerHTML='<b>frame</b><span>'+f+'</span><b>specimen</b><span>'+d.specimen+'</span><b>angle</b><span>'+d.angle+
  '</span><b>thickness</b><span>'+d.thickness+'</span><b>Bragg centres</b><span>'+d.centres+'</span>';}
['set','subset','nb','color'].forEach(id=>byId(id).addEventListener('change',draw));
draw();
"""


def frames_page(labels, split) -> None:
    saved = np.load(ANALYSIS / "frame.npz")
    metrics = json.loads((ANALYSIS / "metrics.json").read_text())
    n = len(labels["frame_file"])
    views = {}
    for key in saved.files:
        set_name, subset, field = key.split("|")
        view = views.setdefault(f"{set_name}|{subset}", {})
        if field == "rows":
            view["rows"] = saved[key].tolist()
        elif field.startswith("umap"):
            view[field] = [rounded(saved[key][:, 0], 3), rounded(saved[key][:, 1], 3)]
        else:
            view[field.replace("clusters_", "clusters_")] = saved[key].tolist()
    data = {"n": n, "specimen": labels["frame_specimen"].tolist(),
            "specimenNames": [s[:8] for s in labels["specimens"].tolist()],
            "alpha": [int(a) for a in labels["frame_alpha_mrad"]], "thickness": labels["frame_thickness"].tolist(),
            "heldOut": (~split["train"]).astype(int).tolist(), "heldOutSpecimens": split["held_out"].tolist(),
            "centres": np.bincount(labels["peak_frame"], minlength=n).tolist(),
            "neighbors": metrics["settings"]["umap_neighbors"], "ks": metrics["settings"]["frame_k"], "views": views}
    physics = physics_targets()
    data["extra"] = {key: {"label": label, "values": rounded(physics[key], 3)}
                     for key, label, per_patch in EXTRA if not per_patch and key in physics}
    (HTML / "data" / "frames.js").write_text("window.FRAMES=" + dumps(data) + ";")
    intro = ("<p>One point per diffraction frame (2,500 frames: 34 crystals, three convergence angles, 25 thicknesses). "
             "Features are reduced with PCA, clustered with k-means and drawn with UMAP. PCA and k-means were fitted on "
             "the 24 training crystals only; crystals marked * were held out.</p>")
    (HTML / "frames.html").write_text(page("Frame-level features", intro, FRAMES_BODY,
                                           ["plotly.min.js", "data/frames.js"], FRAMES_JS))


# ---------------------------------------------------------------------------------------------------------------------
# Patches page
# ---------------------------------------------------------------------------------------------------------------------

PATCHES_BODY = """
<div class="controls">
 <label>UMAP neighbours <select id="nb"></select></label>
 <label>Colour by <select id="color"></select></label>
 <span class="note">Each point is one 16 x 16 pixel patch. Hover to see where it sits in its frame. Click a point to see the patches next to it in the map.</span>
</div>
<div class="wrap"><div id="plot"></div>
 <div class="side"><h3 style="margin-top:0">Frame, patch outlined</h3><canvas id="frame" width="256" height="256" style="width:280px;height:280px"></canvas>
  <h3>The patch, enlarged</h3><canvas id="zoom" width="160" height="160"></canvas>
  <div class="kv" id="info"><b>Hover a point</b><span></span></div></div></div>
<div id="gallery" style="padding:0 18px 18px"><span class="note">Click a point: its 8 nearest patches in this map appear here.</span></div>
"""

PATCHES_JS = """
const D=window.PATCHES;
function fill(id,items){const s=byId(id);items.forEach(([v,t])=>{const o=document.createElement('option');o.value=v;
 o.textContent=t;s.appendChild(o);});}
fill('nb',D.neighbors.map(n=>[n,n]));
fill('color',D.ks.map(k=>['k'+k,'cluster, k = '+k]).concat([['centres','Bragg centres in patch'],
 ['intensity','mean intensity of patch'],['strength','summed centre strength (log)'],['radius','distance from pattern centre'],
 ['beam','share of patch inside direct beam']]).concat(Object.keys(D.extra||{}).map(k=>[k,D.extra[k].label]))
 .concat([['alpha','convergence angle'],['thickness','thickness'],['heldout','held-out specimen']]));
byId('color').value='k'+D.ks[Math.min(2,D.ks.length-1)];
const angleColors={1:'#1f77b4',2:'#2ca02c',4:'#d62728'};
const centreColors=['#c9d1d9','#fdae61','#d7191c','#7b3294'];
const idx=[...Array(D.n).keys()];
function draw(){
 const xy=D['umap_n'+byId('nb').value];const c=byId('color').value;let traces=[];
 const base={type:'scattergl',mode:'markers',hoverinfo:'none'};
 const cont={intensity:['mean intensity',D.intensity],strength:['log10(1+strength)',D.strength],radius:['radius (px)',D.radius],
  beam:['beam share',D.beam],thickness:['thickness (\\u00c5)',D.frame.map(f=>D.thickness[f])]};
 Object.keys(D.extra||{}).forEach(k=>{cont[k]=[D.extra[k].label,D.extra[k].values];});
 if(cont[c]){
  traces=[Object.assign({},base,{x:xy[0],y:xy[1],customdata:idx,showlegend:false,
   marker:{size:3,color:cont[c][1],colorscale:'Viridis',showscale:true,colorbar:{title:{text:cont[c][0]}}}})];
 }else{
  let key,name,color;
  if(c==='centres'){key=i=>Math.min(D.centres[i],3);name=g=>g<3?g+' centre'+(g===1?'':'s'):'3 or more';color=g=>centreColors[g];}
  else if(c==='alpha'){key=i=>D.alpha[D.frame[i]];name=g=>g+' mrad';color=g=>angleColors[g];}
  else if(c==='heldout'){key=i=>D.heldOut[D.frame[i]];name=g=>g?'held-out specimens':'training specimens';color=g=>g?'#d62728':'#9aa5b1';}
  else{const cl=D.clusters[c];key=i=>cl[i];name=g=>'cluster '+g;color=g=>CLUSTER_COLORS[g%CLUSTER_COLORS.length];}
  const groups=new Map();
  for(let i=0;i<D.n;i++){const g=key(i);if(!groups.has(g))groups.set(g,[]);groups.get(g).push(i);}
  [...groups.keys()].sort((a,b)=>a-b).forEach(g=>{const ids=groups.get(g);
   traces.push(Object.assign({},base,{x:ids.map(i=>xy[0][i]),y:ids.map(i=>xy[1][i]),customdata:ids,
    name:name(g)+' ('+ids.length+')',marker:{size:3,color:color(g),opacity:0.8}}));});
 }
 const layout={margin:{l:40,r:10,t:30,b:40},xaxis:{title:{text:'UMAP 1'},zeroline:false},yaxis:{title:{text:'UMAP 2'},zeroline:false},
  hovermode:'closest',legend:{font:{size:11},itemsizing:'constant'},
  title:{text:D.n+' patch tokens drawn at random from all frames',font:{size:13}}};
 Plotly.react('plot',traces,layout,{responsive:true,displaylogo:false}).then(()=>{
  if(!window.__hooked){window.__hooked=true;byId('plot').on('plotly_hover',ev=>show(ev.points[0].customdata));
   byId('plot').on('plotly_click',ev=>neighbours(ev.points[0].customdata));}});
}
function neighbours(i){
 const xy=D['umap_n'+byId('nb').value];const d=new Array(D.n);
 for(let j=0;j<D.n;j++)d[j]=[(xy[0][j]-xy[0][i])**2+(xy[1][j]-xy[1][i])**2,j];
 d.sort((a,b)=>a[0]-b[0]);const list=d.slice(0,9).map(e=>e[1]);
 byId('gallery').innerHTML='<div class="note" style="margin-bottom:6px">The clicked patch (yellow) and its 8 nearest patches in this map, each enlarged.</div>'+
  '<div style="display:flex;gap:8px;flex-wrap:wrap">'+list.map((j,n)=>{const f=D.frame[j];
  return '<div style="width:136px;font-size:11px"><canvas class="nb" id="nb'+n+'" width="128" height="128" style="display:block;border:4px solid '+
   (n===0?'#e6b800':'#c9d1d9')+';background:#000;image-rendering:pixelated"></canvas><div>'+D.specimenNames[D.specimen[f]]+' \u00b7 '+D.alpha[f]+' mrad \u00b7 '+
   D.thickness[f]+' \u00c5<br>row '+D.row[j]+', col '+D.col[j]+' \u00b7 centres '+D.centres[j]+' \u00b7 intensity '+D.intensity[j]+'</div></div>';}).join('')+'</div>';
 list.forEach((j,n)=>{const img=new Image();img.onload=()=>{const cv=byId('nb'+n);if(!cv)return;const c=cv.getContext('2d');
  c.imageSmoothingEnabled=false;c.drawImage(img,D.col[j]*16,D.row[j]*16,16,16,0,0,128,128);cv.dataset.drawn='1';};img.src=imgPath(D.frame[j]);});
}
let wanted=-1;
function show(i){
 wanted=i;const f=D.frame[i],r=D.row[i],c=D.col[i];const img=new Image();
 img.onload=()=>{if(wanted!==i)return;
  const a=byId('frame').getContext('2d');a.drawImage(img,0,0,256,256);a.strokeStyle='#ffe119';a.lineWidth=2;
  a.strokeRect(c*16-1,r*16-1,18,18);
  const z=byId('zoom').getContext('2d');z.imageSmoothingEnabled=false;z.drawImage(img,c*16,r*16,16,16,0,0,160,160);};
 img.src=imgPath(f);
 const k=byId('color').value;const cl=D.clusters[k]?D.clusters[k][i]:D.clusters['k'+D.ks[Math.min(2,D.ks.length-1)]][i];
 const kName=D.clusters[k]?k.slice(1):D.ks[Math.min(2,D.ks.length-1)];
 byId('info').innerHTML='<b>frame</b><span>'+f+'</span><b>patch</b><span>row '+r+', column '+c+
  '</span><b>specimen</b><span>'+D.specimenNames[D.specimen[f]]+(D.heldOut[f]?' (held out)':'')+
  '</span><b>angle</b><span>'+D.alpha[f]+' mrad</span><b>thickness</b><span>'+D.thickness[f]+' \\u00c5</span>'+
  '<b>cluster (k = '+kName+')</b><span><span class="swatch" style="background:'+CLUSTER_COLORS[cl%CLUSTER_COLORS.length]+'"></span>'+cl+
  '</span><b>Bragg centres</b><span>'+D.centres[i]+'</span><b>mean intensity</b><span>'+D.intensity[i]+
  '</span><b>radius</b><span>'+D.radius[i]+' px</span>';
}
['nb','color'].forEach(id=>byId(id).addEventListener('change',draw));
draw();
"""


def patches_page(labels, split, patch) -> None:
    metrics = json.loads((ANALYSIS / "metrics.json").read_text())
    rows = patch["umap_rows"]
    frame, position = rows // 256, rows % 256
    flat = lambda name: patch[f"prop_{name}"].reshape(-1)[rows]          # noqa: E731
    ks = metrics["settings"]["patch_k"]
    data = {"n": int(len(rows)), "frame": frame.tolist(), "row": (position // 16).tolist(),
            "col": (position % 16).tolist(), "neighbors": metrics["settings"]["umap_neighbors"], "ks": ks,
            "clusters": {f"k{k}": patch[f"clusters_k{k}"].reshape(-1)[rows].tolist() for k in ks},
            "centres": flat("n_centers").tolist(), "intensity": rounded(flat("mean_w"), 3),
            "strength": rounded(np.log10(1 + flat("strength")), 2), "radius": rounded(flat("radius"), 1),
            "beam": rounded(flat("beam"), 2),
            "specimen": labels["frame_specimen"].tolist(), "specimenNames": [s[:8] for s in labels["specimens"].tolist()],
            "alpha": [int(a) for a in labels["frame_alpha_mrad"]], "thickness": labels["frame_thickness"].tolist(),
            "heldOut": (~split["train"]).astype(int).tolist()}
    physics = physics_targets()
    data["extra"] = {}
    for key, label, per_patch in EXTRA:
        if key in physics:
            values = physics[key].reshape(-1)[rows] if per_patch else physics[key][frame]
            data["extra"][key] = {"label": label, "values": rounded(values, 3)}
    for nb in data["neighbors"]:
        xy = patch[f"umap_n{nb}"]
        data[f"umap_n{nb}"] = [rounded(xy[:, 0], 3), rounded(xy[:, 1], 3)]
    (HTML / "data" / "patches.js").write_text("window.PATCHES=" + dumps(data) + ";")
    what = ("patch token from block 2 of DINOv3 ViT-S/16: the 384-value vector that the detection head reads for one "
            "16 x 16 pixel patch" if VARIANT is None else VARIANTS[VARIANT]["patch"])
    intro = (f"<p>One point per {what}. Clusters come from k-means in PCA space, fitted on the training "
             "crystals; cluster 0 is the brightest group of patches and higher numbers are darker.</p>")
    (HTML / "patches.html").write_text(page("Patch-token features", intro, PATCHES_BODY,
                                            ["plotly.min.js", "data/patches.js"], PATCHES_JS))


# ---------------------------------------------------------------------------------------------------------------------
# Overlay page
# ---------------------------------------------------------------------------------------------------------------------

OVERLAY_BODY = """
<div class="controls">
 <label>Crystal <select id="specimen"></select></label>
 <label>Angle <select id="angle"></select></label>
 <label>Thickness <input type="range" id="depth" min="0" max="24" value="0" style="width:220px"><span id="depthText"></span></label>
 <label>Clusters k <select id="k"></select></label>
 <label>Overlay <input type="range" id="opacity" min="0" max="100" value="45" style="width:110px"></label>
 <label><input type="checkbox" id="centres"> Bragg centres</label>
 <label><input type="checkbox" id="grid" checked> patch grid</label>
</div>
<div class="wrap">
 <div><div class="note" style="margin-bottom:4px">Diffraction frame (log scale)</div>
  <canvas id="left" width="512" height="512" style="border:1px solid #d8dee4;background:#000"></canvas></div>
 <div><div class="note" style="margin-bottom:4px">Same frame with each patch coloured by its token's cluster</div>
  <canvas id="right" width="512" height="512" style="border:1px solid #d8dee4;background:#000;cursor:crosshair"></canvas>
  <div class="kv" id="info" style="font-size:13px"><b>Hover a patch</b><span></span></div></div>
 <div style="flex:1;min-width:300px"><div class="note" style="margin-bottom:4px">Clusters, averaged over all 2,500 frames.
  Click a row to show only that cluster.</div><table id="legend"></table></div>
</div>
"""

OVERLAY_JS = """
const M=window.OVERLAY;const cache={},loading={};let solo=null;let image=null;
window.__FILE_DATA=(i,d)=>{cache[i]=d;if(i===currentFile())render();};
function fill(id,items){const s=byId(id);s.innerHTML='';items.forEach(([v,t])=>{const o=document.createElement('option');
 o.value=v;o.textContent=t;s.appendChild(o);});}
fill('specimen',M.specimenNames.map((n,i)=>[i,n+(M.heldOutSpecimens.includes(i)?' (held out)':'')]));
fill('k',M.ks.map(k=>[k,k]));byId('k').value=M.ks[Math.min(2,M.ks.length-1)];
function anglesOf(s){return M.files.map((f,i)=>[f,i]).filter(([f])=>f.specimen==s).sort((a,b)=>a[0].alpha-b[0].alpha);}
function setAngles(){const keep=byId('angle').selectedOptions[0]?byId('angle').selectedOptions[0].textContent:null;
 fill('angle',anglesOf(byId('specimen').value).map(([f,i])=>[i,f.alpha+' mrad']));
 for(const o of byId('angle').options){if(o.textContent===keep)byId('angle').value=o.value;}}
function currentFile(){return Number(byId('angle').value);}
function ensure(i){if(cache[i])return true;if(!loading[i]){loading[i]=true;const s=document.createElement('script');
 s.src='data/file_'+pad(i,3)+'.js';document.head.appendChild(s);}return false;}
function clusterOf(d,k,depth,p){return parseInt(d.clusters['k'+k][depth][p],36);}
function render(){
 const i=currentFile(),depth=Number(byId('depth').value),k=Number(byId('k').value);
 byId('depthText').textContent=M.thickness[depth]+' \\u00c5';
 const frame=M.files[i].firstFrame+depth;
 const img=new Image();image=img;
 img.onload=()=>{if(image!==img)return;paint(img,i,depth,k);};img.src=imgPath(frame);
 legend(i,depth,k);
}
function paint(img,i,depth,k){
 const L=byId('left').getContext('2d'),R=byId('right').getContext('2d');
 L.imageSmoothingEnabled=false;R.imageSmoothingEnabled=false;
 L.globalAlpha=1;L.drawImage(img,0,0,512,512);R.globalAlpha=1;R.drawImage(img,0,0,512,512);
 if(!ensure(i))return;const d=cache[i];
 R.globalAlpha=Number(byId('opacity').value)/100;
 for(let p=0;p<256;p++){const c=clusterOf(d,k,depth,p);if(solo!==null&&c!==solo)continue;
  R.fillStyle=CLUSTER_COLORS[c%CLUSTER_COLORS.length];R.fillRect((p%16)*32,Math.floor(p/16)*32,32,32);}
 R.globalAlpha=1;
 if(byId('grid').checked){R.strokeStyle='rgba(255,255,255,0.18)';R.lineWidth=1;R.beginPath();
  for(let g=1;g<16;g++){R.moveTo(g*32+0.5,0);R.lineTo(g*32+0.5,512);R.moveTo(0,g*32+0.5);R.lineTo(512,g*32+0.5);}R.stroke();}
 if(byId('centres').checked){const pk=d.peaks[depth];
  for(const ctx of [L,R]){ctx.fillStyle='#00e5ff';for(let j=0;j<pk.length;j+=2){
   ctx.fillRect((pk[j+1]/8+0.5)*2-1.5,(pk[j]/8+0.5)*2-1.5,3,3);}}}
}
function legend(i,depth,k){
 const stats=M.clusterStats['k'+k];const d=cache[i];const here=new Array(k).fill(0);
 if(d){for(let p=0;p<256;p++)here[clusterOf(d,k,depth,p)]++;}
 let h='<tr><th>cluster</th><th>patches in this frame</th><th>share of all patches</th><th>mean Bragg centres</th>'+
  '<th>mean intensity</th><th>mean radius (px)</th><th>inside direct beam</th></tr>';
 stats.forEach((s,c)=>{h+='<tr data-c="'+c+'" style="cursor:pointer'+(solo===c?';background:#fff8c5':'')+'"><td><span class="swatch" style="background:'+
  CLUSTER_COLORS[c%CLUSTER_COLORS.length]+'"></span>'+c+'</td><td>'+(d?here[c]:'')+'</td><td>'+(100*s.share).toFixed(1)+'%</td><td>'+
  s.centres.toFixed(2)+'</td><td>'+s.intensity.toFixed(3)+'</td><td>'+s.radius.toFixed(0)+'</td><td>'+(100*s.beam).toFixed(1)+'%</td></tr>';});
 byId('legend').innerHTML=h;
 byId('legend').querySelectorAll('tr[data-c]').forEach(tr=>tr.addEventListener('click',()=>{const c=Number(tr.dataset.c);
  solo=solo===c?null:c;render();}));
}
byId('right').addEventListener('mousemove',ev=>{
 const b=byId('right').getBoundingClientRect();const col=Math.floor((ev.clientX-b.left)/b.width*16),row=Math.floor((ev.clientY-b.top)/b.height*16);
 if(row<0||row>15||col<0||col>15)return;const i=currentFile(),depth=Number(byId('depth').value),k=Number(byId('k').value),d=cache[i];
 if(!d)return;const p=row*16+col,c=clusterOf(d,k,depth,p);
 byId('info').innerHTML='<b>patch</b><span>row '+row+', column '+col+'</span><b>cluster</b><span><span class="swatch" style="background:'+
  CLUSTER_COLORS[c%CLUSTER_COLORS.length]+'"></span>'+c+'</span><b>Bragg centres</b><span>'+parseInt(d.centres[depth][p],36)+
  '</span><b>mean intensity</b><span>'+(parseInt(d.intensity[depth].substr(2*p,2),16)/255).toFixed(3)+'</span>';});
byId('specimen').addEventListener('change',()=>{setAngles();render();});
['angle','depth','k','opacity','centres','grid'].forEach(id=>byId(id).addEventListener('input',()=>{if(id==='k')solo=null;render();}));
setAngles();render();
"""


def overlay_page(labels, split, patch) -> None:
    metrics = json.loads((ANALYSIS / "metrics.json").read_text())
    ks = metrics["settings"]["patch_k"]
    n = len(labels["frame_file"])
    n_files = len(labels["files"])
    props = {k: patch[f"prop_{k}"] for k in ("n_centers", "mean_w", "radius", "beam")}
    clusters = {k: patch[f"clusters_k{k}"] for k in ks}          # read each array from the archive once
    stats = {}
    for k in ks:
        c = clusters[k].reshape(-1)
        stats[f"k{k}"] = [{"share": float((c == j).mean()),
                           "centres": float(props["n_centers"].reshape(-1)[c == j].mean()) if (c == j).any() else 0.0,
                           "intensity": float(props["mean_w"].reshape(-1)[c == j].mean()) if (c == j).any() else 0.0,
                           "radius": float(props["radius"].reshape(-1)[c == j].mean()) if (c == j).any() else 0.0,
                           "beam": float(props["beam"].reshape(-1)[c == j].mean()) if (c == j).any() else 0.0}
                          for j in range(k)]
    files = []
    order = np.argsort(labels["peak_frame"], kind="stable")
    peak_frame = labels["peak_frame"][order]
    peak_row, peak_col = labels["peak_row"][order], labels["peak_col"][order]
    bounds = np.searchsorted(peak_frame, np.arange(n + 1))
    for i in range(n_files):
        rows = np.flatnonzero(labels["frame_file"] == i)
        assert (np.diff(rows) == 1).all() and (labels["frame_depth_index"][rows] == np.arange(len(rows))).all()
        files.append({"specimen": int(labels["frame_specimen"][rows[0]]), "alpha": int(labels["frame_alpha_mrad"][rows[0]]),
                      "firstFrame": int(rows[0])})
        entry = {"clusters": {f"k{k}": ["".join(CHARS[v] for v in clusters[k][f].reshape(-1)) for f in rows]
                              for k in ks},
                 "centres": ["".join(CHARS[min(int(v), 35)] for v in props["n_centers"][f].reshape(-1)) for f in rows],
                 "intensity": ["".join(f"{int(round(255 * float(v))):02x}" for v in props["mean_w"][f].reshape(-1))
                               for f in rows],
                 "peaks": [np.stack([np.rint(8 * peak_row[bounds[f]:bounds[f + 1]]),
                                     np.rint(8 * peak_col[bounds[f]:bounds[f + 1]])], 1).astype(int).reshape(-1).tolist()
                           for f in rows]}
        (HTML / "data" / f"file_{i:03d}.js").write_text(f"window.__FILE_DATA({i}," + dumps(entry) + ");")
    thickness = labels["frame_thickness"][labels["frame_file"] == 0].tolist()
    meta = {"files": files, "specimenNames": [s[:8] for s in labels["specimens"].tolist()], "thickness": thickness,
            "ks": ks, "heldOutSpecimens": split["held_out"].tolist(), "clusterStats": stats}
    (HTML / "data" / "overlay_meta.js").write_text("window.OVERLAY=" + dumps(meta) + ";")
    token = "its block-2 token" if VARIANT is None else VARIANTS[VARIANT]["overlay"]
    intro = (f"<p>Each of the 256 patches of a frame is painted with the cluster of {token}. If the features "
             "follow what is in the image, the colours should trace the direct beam, the Bragg disks and the background. "
             "Cluster 0 is the brightest group of patches; higher numbers are darker.</p>")
    (HTML / "overlay.html").write_text(page("Cluster map on the diffraction frame", intro, OVERLAY_BODY,
                                            ["data/overlay_meta.js"], OVERLAY_JS))


# ---------------------------------------------------------------------------------------------------------------------
# Summary page
# ---------------------------------------------------------------------------------------------------------------------

def table(header: list[str], rows: list[list]) -> str:
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def index_page() -> None:
    m = json.loads((ANALYSIS / "metrics.json").read_text())
    p, f = m["patch"], m["frame"]
    knn_cols = ["has centre (balanced acc.)", "n centres (R2)", "offset row (R2)", "offset col (R2)", "intensity (R2)",
                "radius (R2)", "angle (acc.)"]
    knn = table(["Features"] + knn_cols, [[name] + [p["knn_scores"][name][c] for c in knn_cols] for name in p["knn_scores"]])
    k = 12 if 12 in m["settings"]["patch_k"] else m["settings"]["patch_k"][0]
    cl_cols = ["eta2 n centres", "eta2 intensity", "eta2 radius", "AMI centres 0/1/2/3+", "AMI angle"]
    clusters = table(["Features", "k"] + cl_cols + ["same cluster as most common at that position"],
                     [[name, kk.split("=")[1]] + [entry["held-out"][c] for c in cl_cols] +
                      [entry["position predictability (held-out)"]]
                      for name, per_k in p["clusters"].items() for kk, entry in per_k.items() if kk.startswith("k=")
                      and int(kk.split("=")[1]) in (m["settings"]["patch_k"][0], k, m["settings"]["patch_k"][-1])])
    blocks = table(["Block"] + knn_cols + ["eta2 n centres (k=12)", "position (k=12)"],
                   [[name] + [b["knn"][c] for c in knn_cols] + [b["clusters held-out"]["eta2 n centres"],
                                                                b["position predictability (held-out)"]]
                    for name, b in p["blocks"].items()])
    frame_rows = []
    for name, entry in f["sets"].items():
        r = entry["retrieval (all frames)"]
        sub = entry["subsets"]["all angles"]["k=12"]["all"] if "k=12" in entry["subsets"]["all angles"] else {}
        frame_rows.append([name, r["same specimen, nearest frame (acc.)"],
                           r["same specimen, nearest frame at another angle (acc.)"], entry["angle, held-out (acc.)"],
                           entry["thickness, held-out (R2)"], sub.get("AMI specimen", float("nan")),
                           sub.get("AMI angle", float("nan")), sub.get("eta2 thickness", float("nan"))])
    chance = next(iter(f["sets"].values()))["retrieval (all frames)"]["chance"]
    frames = table(["Features", "nearest frame is same crystal", "nearest frame at another angle is same crystal",
                    "angle from neighbours (held-out)", "thickness from neighbours, R2 (held-out)",
                    "clusters vs crystal, AMI (k=12)", "clusters vs angle, AMI (k=12)",
                    "clusters vs thickness, eta2 (k=12)"], frame_rows)
    s = m["settings"]
    strong_path = ANALYSIS / "metrics_strong.json"
    strong = ""
    if strong_path.exists():
        st = json.loads(strong_path.read_text())
        cols = ["has strong centre (balanced acc.)", "n strong centres (R2)", "offset row (R2)", "offset col (R2)"]
        strong = (f"<h2>Patch level: the strongest centres only</h2><p>Most labelled centres come from the simulated "
                  f"potential and are faint in the measured frame. This repeats the read-out for the strongest "
                  f"{100 * st['share of centres']:.0f}% of each frame's centres. "
                  f"{100 * st['held-out patches with a strong centre']:.1f}% of held-out patches hold one, and "
                  f"{st['held-out single-strong-centre tokens']:,} test tokens hold exactly one (the offset columns).</p>"
                  + table(["Features"] + cols, [[name] + [sc[c] for c in cols] for name, sc in st["scores"].items()]))
    def span(v):
        return f"{v['mean']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"

    linear = ""
    readouts_path = ANALYSIS / "metrics_readouts.json"
    if readouts_path.exists():
        ro = json.loads(readouts_path.read_text())
        targets = ["n centres", "n strong", "offset row", "offset col"]
        order = (["position only"] + [f"DINO block {b}" for b in (2, 5, 8, 11)]
                 + [n for n in ro["linear"] if n.startswith("DINO blocks") and not n.endswith("position")] + ["raw pixels"])
        top5 = ro["variance spread"]["DINO block 2"]["share of variance in top 5 features"]
        linear = (
            "<h2>Patch level: linear read-out (the one to rely on)</h2>"
            f"<p>Ridge regression on standardized features, from {ro['settings']['train tokens']:,} tokens of fit crystals "
            f"to {ro['settings']['test tokens']:,} tokens of held-out crystals, over {len(ro['settings']['splits'])} "
            "crystal splits: R2, mean with the range in brackets. &quot;Position only&quot; is one indicator per patch "
            "position. Strong centres are the strongest 10% of each frame's centres; the offset columns use patches "
            "holding exactly one.</p>"
            + table(["Features", "All centres, count", "Strong centres, count", "Row offset in patch", "Column offset in patch"],
                    [[n] + [span(ro["linear"][n][t]) for t in targets] for n in order])
            + "<p>What each feature set adds when given together with the position indicators (paired by split):</p>"
            + table(["Added to position", "All centres, count", "Strong centres, count"],
                    [[n] + [span(ro["gain over position"][n][t]) for t in targets[:2]] for n in order[1:]])
            + f"<p class='note'>The nearest-neighbour tables further down use unstandardized features, where five of the 384 "
              f"block-2 features carry {100 * top5:.0f}% of the variance, and a 15-neighbour position control that "
              "understates position. Read them with that in mind.</p>")

    neigh = ""
    neigh_path = ANALYSIS / "metrics_neighbours.json"
    if neigh_path.exists():
        nb = json.loads(neigh_path.read_text())
        keys = ["pixel neighbours kept", "same crystal", "same crystal, other angle", "thickness R2"]
        ref = nb["raw pixels (reference)"]
        def rows_for(space):
            out = [[n, nb["results"][n]["dims"]] + [span(nb["results"][n]["standardized"][space][k]) for k in keys]
                   for n in nb["results"]]
            out.append(["raw pixels (reference)", 65536, "1.000 by definition", f"{ref['same crystal']:.3f}",
                        f"{ref['same crystal, other angle']:.3f}", "not run"])
            return out
        head = ["Features", "Input dims", "Pixel neighbours kept", "Nearest frame is same crystal",
                "Same crystal at another angle", "Thickness R2 (held-out)"]
        neigh = (
            "<h2>Frame level: do similar frames sit together, and does combining blocks help?</h2>"
            f"<p>A frame's similar frames are its {nb['settings']['k']} nearest by raw pixel distance. Features are the mean "
            "patch token of one or more blocks, or the CLS token, standardized. "
            f"Mean over {len(nb['settings']['splits'])} crystal splits, range in brackets. Chance is "
            f"{nb['settings']['chance pixel neighbours']:.3f} for pixel neighbours and {nb['settings']['chance crystal']:.3f} "
            "for the crystal columns.</p>"
            + "<p>In the full standardized feature space:</p>" + table(head, rows_for("full"))
            + "<p>After PCA to 20 dimensions:</p>" + table(head, rows_for("PCA 20")))

    built = [v for v in VARIANTS if (ANALYSIS / v / "metrics.json").exists()]
    other_sets = ""
    if built:
        other_sets = ("<p>The same three pages for other feature sets: " + ", ".join(
            f'<a href="{v}/index.html">{VARIANTS[v]["name"]}</a>' for v in built) + ".</p>")

    blocks_link = ('<p><a href="blocks.html">Which blocks</a>: all twelve transformer blocks scored alone and in '
                   'combination, for Bragg position, Bragg content, scattering and frame similarity.</p>') if blocks_ready() else ""
    compare_link = ('<p><a href="compare.html">Compare representations</a>: how much of each physical quantity (radius, '
                    'Bragg centres, disks, overlap, kinematic and dynamical scattering, thickness) each representation '
                    'explains, with the same frame shown under three of them.</p>') if compare_ready() else ""

    body = f"""<main>
<h2>What this is</h2>
<p>Patch tokens of the pretrained DINOv3 ViT-S/16 (<code>{s['model']}</code>) for {f['frames']} simulated 4D-STEM
diffraction frames, reduced with PCA, clustered with k-means and compared with what is physically in each frame.
PCA and k-means were fitted on {f['train frames']} frames of 24 crystals and applied unchanged to the
{f['held-out frames']} frames of 10 held-out crystals. Scores below are for the held-out crystals unless stated.</p>
<ul>
<li><a href="overlay.html">Cluster overlay</a>: each patch of a frame coloured by its token's cluster.</li>
<li><a href="patches.html">Patches</a>: UMAP of {s['umap_tokens']:,} patch tokens; hover shows the patch in its frame.</li>
<li><a href="frames.html">Frames</a>: UMAP of all frames; hover shows the frame.</li>
</ul>
{other_sets}
{compare_link}
{blocks_link}
<h2>How to read the scores</h2>
<ul>
<li><b>R2</b> and <b>eta2</b>: share of the variance of a quantity that is recovered, 0 to 1. R2 comes from the 15
nearest neighbours in the full feature space; eta2 from cluster membership alone.</li>
<li><b>AMI</b>: agreement between clusters and a label, 0 for chance and 1 for identical.</li>
<li><b>Balanced accuracy</b>: 0.5 is chance.</li>
<li><b>offset row / col</b>: where the Bragg centre sits inside its 16 x 16 patch, for patches with exactly one centre.</li>
</ul>
{linear}
<h2>Patch level: what can be read from one token (nearest neighbours)</h2>
<p>Nearest-neighbour read-out from {p['knn']['train']:,} tokens of training crystals to {p['knn']['test']:,} tokens of
held-out crystals ({p['knn']['single-centre test tokens']:,} of them hold exactly one centre).
{100 * p['share of held-out tokens with a centre']:.1f}% of held-out patches hold at least one Bragg centre.</p>
{knn}
{strong}
<h2>Patch level: what the clusters follow</h2>
<p>The last column is the share of held-out tokens whose cluster equals the most common cluster at the same patch
position. A value near 1 means the clusters are mostly a map of position.</p>
{clusters}
<h2>Patch level: by transformer block</h2>
{blocks}
<h2>Frame level</h2>
<p>Chance for the two "same crystal" columns is {chance:.3f} (1 in 34).</p>
{frames}
{neigh}
<p class="note">Settings: seed {s['seed']}; held-out specimen indices {s['held_out_specimens']}; PCA {s['patch_pca']}
dimensions for patches and {s['frame_pca']} for frames; UMAP neighbours {s['umap_neighbors']}. Full numbers:
<code>outputs/analysis/metrics.json</code>.</p>
</main>"""
    intro = "<p>DINOv3 patch-token features of 4D-STEM diffraction frames: reduction, clustering and physical meaning.</p>"
    (HTML / "index.html").write_text(page("DINO features vs diffraction physics", intro, body, [], ""))


# ---------------------------------------------------------------------------------------------------------------------
# Comparison page
# ---------------------------------------------------------------------------------------------------------------------

TARGET_LABELS = {"radius": "Radius", "n centres": "Bragg centre count", "n strong": "Strong centre count",
                 "disk coverage": "Bragg disk coverage", "disk overlap": "Disk overlap",
                 "disk multiplicity": "Overlapping disks", "intensity": "Intensity",
                 "kinematic intensity": "Kinematic intensity", "excess over kinematic": "Excess over kinematic",
                 "thickness": "Thickness", "angle": "Convergence angle", "scattered fraction": "Scattered fraction",
                 "kinematic agreement": "Kinematic agreement"}
# Representations shown side by side: key, label, analysis folder, name in metrics_physics.json, bar colour.
COMPARE_REPS = (("first", "Block 2, PCA (first pages)", "", "block 2, unscaled, PCA (first pages)", "#9aa5b1"),
                ("combined", "Blocks 2 + 5 + 8 + 11, standardized, PCA", "b2_5_8_11",
                 "blocks 2 + 5 + 8 + 11, standardized, PCA", "#4363d8"),
                ("physics", "Blocks 2 + 5 + 8 + 11, physics-aligned", "physics",
                 "blocks 2 + 5 + 8 + 11, physics-aligned", "#e6194b"))
COMPARE_K = 12

COMPARE_BODY = """
<div class="controls">
 <label>Score <select id="metric"><option value="eta2">share explained by 12 clusters</option>
  <option value="r2">linear read-out (R2)</option></select></label>
 <span class="note">Held-out crystals, mean of three crystal splits. Click a legend entry to show or hide a representation.</span>
</div>
<div style="padding:12px 18px 0"><div id="bars" style="height:440px;background:#fff;border:1px solid #d8dee4"></div></div>
<div class="controls" style="margin-top:12px;border-top:1px solid #d8dee4">
 <label>Crystal <select id="specimen"></select></label>
 <label>Angle <select id="angle"></select></label>
 <label>Thickness <input type="range" id="depth" min="0" max="24" value="12" style="width:200px"><span id="depthText"></span></label>
 <label>Physical quantity <select id="quantity"></select></label>
 <label>Overlay <input type="range" id="opacity" min="0" max="100" value="55" style="width:100px"></label>
 <span class="note" id="frameinfo"></span>
</div>
<div class="wrap" style="flex-wrap:wrap" id="panels"></div>
<div class="kv" id="info" style="padding:0 18px 18px;font-size:13px"><b>Hover a patch</b><span></span></div>
"""

COMPARE_JS = """
const C=window.COMPARE;const cache={},loading={};let image=null;
window.__COMPARE_DATA=(i,d)=>{cache[i]=d;if(i===currentFile())render();};
function fill(id,items){const s=byId(id);s.innerHTML='';items.forEach(([v,t])=>{const o=document.createElement('option');
 o.value=v;o.textContent=t;s.appendChild(o);});}
function bars(){const m=byId('metric').value;
 const traces=C.bars.reps.map(r=>({type:'bar',name:r.label,x:C.bars.targets,y:r[m],visible:r.main?true:'legendonly',
  marker:{color:r.color},hovertemplate:'%{x}<br>'+r.label+': %{y:.3f}<extra></extra>'}));
 Plotly.react('bars',traces,{barmode:'group',margin:{l:55,r:10,t:10,b:150},
  yaxis:{title:{text:m==='eta2'?'share of variance explained by 12 clusters':'linear read-out R2'},range:m==='eta2'?[0,1]:[-0.2,1.02]},
  xaxis:{tickangle:-30},legend:{orientation:'h',y:-0.5,font:{size:11}}},{responsive:true,displaylogo:false});}
const STOPS=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
function viridis(v){const x=Math.min(0.9999,Math.max(0,v))*4,i=Math.floor(x),f=x-i,a=STOPS[i],b=STOPS[i+1];
 return 'rgb('+a.map((c,j)=>Math.round(c+f*(b[j]-c))).join(',')+')';}
const PANELS=[['frame','Diffraction frame (log scale)']].concat([['quantity','']]).concat(C.reps.map(r=>[r.key,r.label]));
byId('panels').innerHTML=PANELS.map(([k,t])=>'<div><div class="note" style="margin-bottom:4px;max-width:300px;min-height:30px" id="cap_'+k+'">'+t+
 '</div><canvas id="cv_'+k+'" width="256" height="256" style="width:300px;height:300px;border:1px solid #d8dee4;background:#000;image-rendering:pixelated;cursor:crosshair"></canvas>'+
 '<div style="font-size:13px;margin-top:4px;max-width:300px;min-height:34px" id="sub_'+k+'"></div></div>').join('');
fill('specimen',C.specimenNames.map((n,i)=>[i,n+(C.heldOutSpecimens.includes(i)?' (held out)':'')]));
fill('quantity',C.quantities.map(q=>[q.key,q.label]));byId('quantity').value='disk overlap';
byId('specimen').value=C.heldOutSpecimens[0];
function anglesOf(s){return C.files.map((f,i)=>[f,i]).filter(([f])=>f.specimen==s).sort((a,b)=>a[0].alpha-b[0].alpha);}
function setAngles(){const keep=byId('angle').selectedOptions[0]?byId('angle').selectedOptions[0].textContent:'2 mrad';
 fill('angle',anglesOf(byId('specimen').value).map(([f,i])=>[i,f.alpha+' mrad']));
 for(const o of byId('angle').options){if(o.textContent===keep)byId('angle').value=o.value;}}
function currentFile(){return Number(byId('angle').value);}
function ensure(i){if(cache[i])return true;if(!loading[i]){loading[i]=true;const s=document.createElement('script');
 s.src='data/compare_'+pad(i,3)+'.js';document.head.appendChild(s);}return false;}
function quantity(){return C.quantities.find(q=>q.key===byId('quantity').value);}
function render(){
 const i=currentFile(),depth=Number(byId('depth').value),q=quantity(),frame=C.files[i].firstFrame+depth;
 byId('depthText').textContent=C.thickness[depth]+' \u00c5';
 byId('frameinfo').textContent='This frame: '+(100*C.frame.scattered[frame]).toFixed(0)+'% of the intensity scattered out of the direct beam; agreement with the kinematic pattern '+
  C.frame.agreement[frame].toFixed(2)+'.';
 byId('cap_quantity').textContent=q.label+' per patch (dark = low, yellow = high)';
 C.reps.forEach(r=>{byId('sub_'+r.key).innerHTML='Its '+C.k+' clusters explain <b>'+(100*C.eta2[r.key][q.key]).toFixed(0)+'%</b> of '+
  q.label.toLowerCase()+' on held-out crystals.';});
 const img=new Image();image=img;img.onload=()=>{if(image!==img)return;paint(img,i,depth,q);};img.src=imgPath(frame);
}
function paint(img,i,depth,q){
 const ctx=k=>{const c=byId('cv_'+k).getContext('2d');c.imageSmoothingEnabled=false;c.globalAlpha=1;return c;};
 ctx('frame').drawImage(img,0,0,256,256);
 if(!ensure(i))return;const d=cache[i];
 const Q=ctx('quantity');const hex=d.q[q.key][depth];
 for(let p=0;p<256;p++){Q.fillStyle=viridis(parseInt(hex.substr(2*p,2),16)/255);Q.fillRect((p%16)*16,Math.floor(p/16)*16,16,16);}
 C.reps.forEach(r=>{const R=ctx(r.key);R.drawImage(img,0,0,256,256);R.globalAlpha=Number(byId('opacity').value)/100;
  const cl=d.clusters[r.key][depth];
  for(let p=0;p<256;p++){R.fillStyle=CLUSTER_COLORS[parseInt(cl[p],36)%CLUSTER_COLORS.length];R.fillRect((p%16)*16,Math.floor(p/16)*16,16,16);}
  R.globalAlpha=1;});
}
function hover(ev){
 const b=ev.target.getBoundingClientRect();const col=Math.floor((ev.clientX-b.left)/b.width*16),row=Math.floor((ev.clientY-b.top)/b.height*16);
 if(row<0||row>15||col<0||col>15)return;const i=currentFile(),depth=Number(byId('depth').value),d=cache[i],q=quantity();if(!d)return;
 const p=row*16+col,v=q.lo+(q.hi-q.lo)*parseInt(d.q[q.key][depth].substr(2*p,2),16)/255;
 byId('info').innerHTML='<b>patch</b><span>row '+row+', column '+col+'</span><b>'+q.label+'</b><span>'+v.toFixed(2)+'</span>'+
  C.reps.map(r=>{const c=parseInt(d.clusters[r.key][depth][p],36);return '<b>cluster, '+r.label+'</b><span><span class="swatch" style="background:'+
   CLUSTER_COLORS[c%CLUSTER_COLORS.length]+'"></span>'+c+'</span>';}).join('');
}
PANELS.forEach(([k])=>byId('cv_'+k).addEventListener('mousemove',hover));
byId('metric').addEventListener('change',bars);
byId('specimen').addEventListener('change',()=>{setAngles();render();});
['angle','depth','quantity','opacity'].forEach(id=>byId(id).addEventListener('input',render));
bars();setAngles();render();
"""


def compare_page(labels, split) -> None:
    """Bar chart of what each representation explains, and the same frame under three representations side by side."""
    base = ROOT / "outputs" / "analysis"
    study = json.loads((base / "metrics_physics.json").read_text())
    physics = physics_targets()
    main_patch = np.load(base / "patch.npz")
    n = len(labels["frame_file"])
    targets = study["settings"]["targets"]
    ones = np.ones((1, 16, 16), np.float32)
    maps = {"radius": main_patch["prop_radius"], "n centres": main_patch["prop_n_centers"].astype(np.float32),
            "intensity": main_patch["prop_mean_w"],
            "thickness": labels["frame_thickness"].astype(np.float32)[:, None, None] * ones,
            "angle": np.log2(labels["frame_alpha_mrad"]).astype(np.float32)[:, None, None] * ones,
            "scattered fraction": physics["scattered fraction"][:, None, None] * ones,
            "kinematic agreement": physics["kinematic agreement"][:, None, None] * ones}
    maps |= {t: physics[t] for t in targets if t not in maps}
    clusters = {key: np.load(base / folder / "patch.npz")[f"clusters_k{COMPARE_K}"] for key, _, folder, _, _ in COMPARE_REPS}
    held = np.repeat(~split["train"], 256)

    def eta2(values, c):
        values = values.astype(np.float64)
        total = ((values - values.mean()) ** 2).sum()
        means = np.bincount(c, weights=values, minlength=COMPARE_K) / np.maximum(np.bincount(c, minlength=COMPARE_K), 1)
        return float(1 - ((values - means[c]) ** 2).sum() / total)

    shown = {key: {t: eta2(maps[t].reshape(-1)[held], clusters[key].reshape(-1)[held].astype(np.int64)) for t in targets}
             for key in clusters}
    quantities, quantized = [], {}
    for t in targets:
        if t in ("thickness", "angle", "scattered fraction", "kinematic agreement"):
            continue                                            # one value per frame: no map to draw
        lo, hi = (float(v) for v in np.percentile(maps[t], [1, 99]))
        if hi <= lo:
            hi = lo + 1.0
        quantities.append({"key": t, "label": TARGET_LABELS[t], "lo": lo, "hi": hi})
        quantized[t] = np.clip(np.rint(255 * (maps[t] - lo) / (hi - lo)), 0, 255).astype(np.uint8).reshape(n, 256)

    main_names = {name for _, _, _, name, _ in COMPARE_REPS}
    colours = {name: colour for _, _, _, name, colour in COMPARE_REPS} | {
        "raw pixels, physics-aligned (control)": "#f58231", "position only (control)": "#3cb44b"}
    labels_of = {name: label for _, label, _, name, _ in COMPARE_REPS}
    spare = ["#911eb4", "#42d4f4", "#bfef45", "#469990", "#9a6324", "#808000", "#000075", "#f032e6", "#800000"]
    bars = []
    for name, res in study["results"].items():
        bars.append({"label": labels_of.get(name, name[0].upper() + name[1:]),
                     "main": name in main_names or name in ("raw pixels, physics-aligned (control)", "position only (control)"),
                     "color": colours.get(name) or spare[len(bars) % len(spare)],
                     "eta2": [round(res["eta2"][t]["mean"], 4) for t in targets],
                     "r2": [round(res["r2"][t]["mean"], 4) for t in targets]})
    files = []
    for i in range(len(labels["files"])):
        rows = np.flatnonzero(labels["frame_file"] == i)
        files.append({"specimen": int(labels["frame_specimen"][rows[0]]), "alpha": int(labels["frame_alpha_mrad"][rows[0]]),
                      "firstFrame": int(rows[0])})
        entry = {"clusters": {key: ["".join(CHARS[v] for v in clusters[key][f].reshape(-1)) for f in rows] for key in clusters},
                 "q": {t: ["".join(f"{v:02x}" for v in quantized[t][f]) for f in rows] for t in quantized}}
        (HTML / "data" / f"compare_{i:03d}.js").write_text(f"window.__COMPARE_DATA({i}," + dumps(entry) + ");")
    meta = {"k": COMPARE_K, "reps": [{"key": key, "label": label} for key, label, _, _, _ in COMPARE_REPS],
            "quantities": quantities, "eta2": shown, "bars": {"targets": [TARGET_LABELS[t] for t in targets], "reps": bars},
            "files": files, "specimenNames": [u[:8] for u in labels["specimens"].tolist()],
            "thickness": labels["frame_thickness"][labels["frame_file"] == 0].tolist(),
            "heldOutSpecimens": split["held_out"].tolist(),
            "frame": {"scattered": rounded(physics["scattered fraction"], 3), "agreement": rounded(physics["kinematic agreement"], 3)}}
    (HTML / "data" / "compare_meta.js").write_text("window.COMPARE=" + dumps(meta) + ";")
    intro = ("<p>How much of each physical quantity three representations of the same patches explain. Top: scores on "
             "held-out crystals. Bottom: one frame, a physical quantity as a map over its 256 patches, and the cluster "
             "of each patch under each representation; a representation explains a quantity well when its cluster map "
             "follows the quantity's map. The physics-aligned representation is a supervised reduction fitted on the "
             "training crystals; crystals marked &quot;held out&quot; were not used to fit anything.</p>")
    (HTML / "compare.html").write_text(page("Which representation explains the physics", intro, COMPARE_BODY,
                                            ["plotly.min.js", "data/compare_meta.js"], COMPARE_JS))


def aligned_index(m: dict) -> None:
    """Summary page of the physics-aligned set: what it is and what it explains on the held-out crystals."""
    v, s = VARIANTS[VARIANT], m["settings"]
    targets = s["targets"]
    rows = [["linear read-out (R2)"] + [m["held-out R2"][t] for t in targets]]
    rows += [[f"{k} clusters (eta2)"] + [m["clusters"][f"k={k}"]["held-out eta2"][t] for t in targets] for k in s["patch_k"]]
    position = table(["Clusters", "Same cluster as most common at that position"],
                     [[k, m["clusters"][f"k={k}"]["position predictability (held-out)"]] for k in s["patch_k"]])
    body = f"""<main>
<h2>What this is</h2>
<p>The same clustering and maps as the <a href="../index.html">block-2 pages</a>, in a reduced space chosen to follow
the physics. Each patch starts as its tokens from blocks 2, 5, 8 and 11, standardized ({s['feature dims']:,} values).
A ridge regression fitted on the 24 training crystals maps them onto {len(targets)} physical quantities, and the
reduced space is those {len(targets)} predicted quantities. PCA, used in the other page sets, keeps the directions of
largest variance, which are brightness and position; this keeps the directions that predict the physics.</p>
<p><b>This is a supervised reduction.</b> It was fitted with the physical quantities of the training crystals, so
only its scores on the 10 held-out crystals mean anything. The ridge penalty ({s['ridge chosen']:g}) was chosen
inside the training crystals, by fitting on 18 of them and scoring on the other 6.</p>
<ul>
<li><a href="overlay.html">Cluster overlay</a>: each patch of a frame coloured by its cluster.</li>
<li><a href="patches.html">Patches</a>: UMAP of {s['umap_tokens']:,} patches; colour by any physical quantity.</li>
<li><a href="frames.html">Frames</a>: UMAP of all frames, from the mean of each frame's patches.</li>
<li><a href="../compare.html">Compare representations</a>: this set next to the block-2 and four-block PCA sets.</li>
</ul>
<h2>What it explains on the held-out crystals</h2>
<p>R2 is the share of a quantity's variance recovered by the linear read-out, measured against the training-crystal
mean. eta2 is the share explained by cluster membership alone.</p>
{table(["Score"] + [TARGET_LABELS[t] for t in targets], rows)}
<h2>How far the clusters are a map of position</h2>
<p>Share of held-out patches whose cluster equals the most common cluster at the same patch position.</p>
{position}
</main>"""
    intro = f"<p>DINOv3 features of 4D-STEM diffraction frames, {v['name']}: a reduction aligned with the physics.</p>"
    (HTML / "index.html").write_text(page("DINO features vs diffraction physics", intro, body, [], ""))


# ---------------------------------------------------------------------------------------------------------------------
# Block search page
# ---------------------------------------------------------------------------------------------------------------------

BLOCKS_BODY = """
<main style="max-width:1500px">
<h2>Each block alone: what one patch token predicts</h2>
<p>Linear read-out from the patch tokens of a single block, R2 on held-out crystals (mean of three crystal splits).
Dotted lines are the same read-out from the patch position alone.</p>
<div class="controls" style="padding:6px 0;border:0;background:none"><label>Show <select id="singleView"></select></label></div>
<div id="single" style="height:420px;background:#fff;border:1px solid #d8dee4"></div>

<h2>Each block alone: do similar frames sit together</h2>
<p>A frame described by the mean patch token of one block, or by the CLS token after that block. Scored on all
2,500 frames in the full standardized feature space.</p>
<div class="controls" style="padding:6px 0;border:0;background:none"><label>Score <select id="frameMetric"></select></label></div>
<div id="frame" style="height:380px;background:#fff;border:1px solid #d8dee4"></div>

<h2>Every combination that was tried</h2>
<p>One point per combination. Hover a point to see which blocks it uses. The line joins the best combination of
each size. Patch level: every combination of one, two or three blocks, then blocks added one at a time, and all
twelve. Frame level: every combination of one, two or three of the 24 parts (mean token and CLS token of each
block), then parts added one at a time.</p>
<div class="controls" style="padding:6px 0;border:0;background:none">
 <label>Level <select id="level"><option value="patch">patch level</option><option value="frame">frame level</option></select></label>
 <label>Score <select id="goal"></select></label></div>
<div id="all" style="height:460px;background:#fff;border:1px solid #d8dee4"></div>

<h2>Best block or combination for each goal</h2>
__TABLES__
</main>
"""

BLOCKS_JS = """
const B=window.BLOCKS;
function fill(id,items){const s=byId(id);s.innerHTML='';items.forEach(([v,t])=>{const o=document.createElement('option');
 o.value=v;o.textContent=t;s.appendChild(o);});}
const COLORS=['#e6194b','#4363d8','#3cb44b','#f58231','#911eb4'];
const VIEWS={goals:['Goals',B.goals],'Bragg position':['Bragg position: its two quantities',B.groups['Bragg position']],
 'Bragg content':['Bragg content: its five quantities',B.groups['Bragg content']],
 scattering:['Scattering: its five quantities',B.groups['scattering']],other:['Radius, intensity, angle',['radius','intensity','angle']]};
fill('singleView',Object.keys(VIEWS).map(k=>[k,VIEWS[k][0]]));
function value(entry,key){return B.goals.includes(key)?entry.groups[key]:entry.r2[key];}
function single(){
 const keys=VIEWS[byId('singleView').value][1];const traces=[];
 keys.forEach((k,i)=>{const c=COLORS[i%COLORS.length];
  traces.push({type:'scatter',mode:'lines+markers',name:B.labels[k]||k,x:B.blocks,y:B.blocks.map(b=>value(B.patch[String(b)],k)),
   line:{color:c,width:2},marker:{size:7},hovertemplate:'block %{x}: %{y:.3f}<extra>'+(B.labels[k]||k)+'</extra>'});
  traces.push({type:'scatter',mode:'lines',name:(B.labels[k]||k)+', position only',x:B.blocks,y:B.blocks.map(()=>value(B.position,k)),
   line:{color:c,width:1.5,dash:'dot'},hoverinfo:'skip',showlegend:false});});
 Plotly.react('single',traces,{margin:{l:55,r:10,t:10,b:45},xaxis:{title:{text:'transformer block'},dtick:1},
  yaxis:{title:{text:'R2 on held-out crystals'}},legend:{font:{size:11}}},{responsive:true,displaylogo:false});
}
fill('frameMetric',B.frameMetrics.map(m=>[m,B.labels[m]||m]));
function frame(){
 const m=byId('frameMetric').value;
 const traces=[['mean','mean patch token of the block','#4363d8'],['cls','CLS token after the block','#e6194b']].map(([p,n,c])=>(
  {type:'scatter',mode:'lines+markers',name:n,x:B.blocks,y:B.blocks.map(b=>B.frame[p+b][m]),line:{color:c,width:2},marker:{size:7},
   hovertemplate:'block %{x}: %{y:.3f}<extra>'+n+'</extra>'}));
 Plotly.react('frame',traces,{margin:{l:55,r:10,t:10,b:45},xaxis:{title:{text:'transformer block'},dtick:1},
  yaxis:{title:{text:B.labels[m]||m}},legend:{font:{size:11}}},{responsive:true,displaylogo:false});
}
function goals(){const patch=byId('level').value==='patch';
 fill('goal',(patch?B.goals.concat(B.targets):B.frameMetrics).map(g=>[g,B.labels[g]||g]));}
function all(){
 const patch=byId('level').value==='patch',g=byId('goal').value;const table=patch?B.patch:B.frame;
 const keys=Object.keys(table);const size=keys.map(k=>k.split('+').length);
 const y=keys.map(k=>patch?value(table[k],g):table[k][g]);
 const jitter=keys.map((k,i)=>size[i]+((i*0.6180339887)%1-0.5)*0.5);
 const best={};keys.forEach((k,i)=>{if(!(size[i] in best)||y[i]>y[best[size[i]]])best[size[i]]=i;});
 const sizes=Object.keys(best).map(Number).sort((a,b)=>a-b);
 const traces=[{type:'scattergl',mode:'markers',name:'combinations',x:jitter,y:y,text:keys.map(k=>k.replace(/\+/g,' + ')),
   marker:{size:5,color:'#9aa5b1',opacity:0.6},hovertemplate:'%{text}<br>%{y:.3f}<extra></extra>'},
  {type:'scatter',mode:'lines+markers',name:'best of each size',x:sizes,y:sizes.map(s=>y[best[s]]),text:sizes.map(s=>keys[best[s]].replace(/\+/g,' + ')),
   line:{color:'#e6194b',width:2},marker:{size:9,color:'#e6194b'},hovertemplate:'%{text}<br>%{y:.3f}<extra>best of size %{x}</extra>'}];
 if(patch){const v=value(B.position,g);traces.push({type:'scatter',mode:'lines',name:'patch position only',x:[0.5,12.5],y:[v,v],
   line:{color:'#3cb44b',dash:'dot'},hoverinfo:'skip'});}
 Plotly.react('all',traces,{margin:{l:55,r:10,t:10,b:45},xaxis:{title:{text:patch?'number of blocks combined':'number of parts combined'},dtick:1},
  yaxis:{title:{text:B.labels[g]||g}},legend:{font:{size:11}},hovermode:'closest'},{responsive:true,displaylogo:false});
}
byId('singleView').addEventListener('change',single);byId('frameMetric').addEventListener('change',frame);
byId('level').addEventListener('change',()=>{goals();all();});byId('goal').addEventListener('change',all);
single();frame();goals();all();
"""


def blocks_page() -> None:
    """Which transformer blocks, alone or combined, serve each goal (14_blocks.py)."""
    m = json.loads((ROOT / "outputs" / "analysis" / "metrics_blocks.json").read_text())
    p, f = m["patch"], m["frame"]
    goals = list(p["groups"]) + ["overall"]
    frame_metrics = ["pixel neighbours kept", "same crystal", "same crystal, other angle", "thickness", "scattered fraction"]
    labels = {"overall": "Overall (mean of the three goals)", "Bragg position": "Bragg position",
              "Bragg content": "Bragg content", "scattering": "Scattering", "offset row": "Row offset in patch",
              "offset col": "Column offset in patch", "n centres": "Bragg centre count", "n strong": "Strong centre count",
              "disk coverage": "Bragg disk coverage", "disk overlap": "Disk overlap", "disk multiplicity": "Overlapping disks",
              "kinematic intensity": "Kinematic intensity", "excess over kinematic": "Excess over kinematic",
              "scattered fraction": "Scattered fraction", "kinematic agreement": "Kinematic agreement",
              "thickness": "Thickness", "radius": "Radius", "intensity": "Intensity", "angle": "Convergence angle",
              "pixel neighbours kept": "Similar frames kept as neighbours", "same crystal": "Nearest frame is same crystal",
              "same crystal, other angle": "Same crystal at another angle"}
    slim = {k: {"groups": {g: round(v["groups"][g], 4) for g in goals}, "r2": {t: round(x, 4) for t, x in v["r2"].items()}}
            for k, v in p["combinations"].items()}
    position = {"groups": {g: round(p["position only"]["groups"][g], 4) for g in goals},
                "r2": {t: round(p["position only"][t], 4) for t in p["targets"]}}
    data = {"blocks": m["settings"]["blocks"], "goals": goals, "groups": p["groups"], "targets": p["targets"], "labels": labels,
            "patch": slim, "position": position, "frameMetrics": frame_metrics,
            "frame": {k: {x: round(v[x], 4) for x in frame_metrics} for k, v in f["combinations"].items()}}
    (HTML / "data" / "blocks.js").write_text("window.BLOCKS=" + dumps(data) + ";")

    def pretty(key: str) -> str:
        return key.replace("mean", "mean of block ").replace("cls", "CLS of block ").replace("+", " + ")

    def best(table, score, size):
        key = max((k for k in table if k.count("+") == size - 1), key=lambda k: score(table[k]))
        return f"{pretty(key)}: {score(table[key]):.3f}"

    all12 = "+".join(str(b) for b in m["settings"]["blocks"])
    patch_rows = [[labels[g].split(" (")[0]] + [best(p["combinations"], lambda e, g=g: e["groups"][g], k) for k in (1, 2, 3)]
                  + [f"{p['combinations'][all12]['groups'][g]:.3f}", f"{p['position only']['groups'][g]:.3f}"] for g in goals]
    everything = "+".join(f["parts"])
    frame_rows = [[labels[x]] + [best(f["combinations"], lambda e, x=x: e[x], k) for k in (1, 2, 3)]
                  + [f"{f['combinations'][everything][x]:.3f}"] for x in frame_metrics]
    tables = ("<p>Patch level (blocks). R2 on held-out crystals, mean of three crystal splits.</p>"
              + table(["Goal", "Best single block", "Best pair", "Best three", "All twelve blocks", "Patch position only"], patch_rows)
              + "<p>Frame level (parts). The first three scores are shares; thickness and scattered fraction are R2 on "
                "held-out crystals.</p>"
              + table(["Score", "Best single part", "Best pair", "Best three", "All 24 parts"], frame_rows))
    intro = ("<p>All twelve transformer blocks of DINOv3 ViT-S/16, scored alone and in combination: which blocks to read "
             "for locating Bragg centres, for their content, for the scattering physics, and for keeping similar frames "
             "together. Pretrained encoder, nothing fine-tuned.</p>")
    (HTML / "blocks.html").write_text(page("Which transformer blocks to use", intro, BLOCKS_BODY.replace("__TABLES__", tables),
                                           ["plotly.min.js", "data/blocks.js"], BLOCKS_JS))


def variant_index() -> None:
    """Short summary page of a variant: what it is, links, and what its clusters follow next to block 2."""
    m = json.loads((ANALYSIS / "metrics.json").read_text())
    v, s = VARIANTS[VARIANT], m["settings"]
    if VARIANT == "physics":
        aligned_index(m)
        return
    cols = [("eta2 intensity", "Intensity (eta2)"), ("eta2 radius", "Radius (eta2)"), ("eta2 n centres", "Number of centres (eta2)")]
    rows = []
    for k in s["patch_k"]:
        for label, source in ((v["name"], m["clusters"]), ("block 2 (main pages)", m["reference clusters (block 2)"])):
            e = source[f"k={k}"]
            rows.append([label, k] + [e["held-out"][c] for c, _ in cols] + [e["position predictability (held-out)"]])
    body = f"""<main>
<h2>What this is</h2>
<p>The same reduction, clustering and maps as the <a href="../index.html">block-2 pages</a>, for a different feature
set: each patch is represented by {s['features']} ({s['feature dims']:,} values). Frames are represented by the mean
token of each of the four blocks, standardized and concatenated, with and without the CLS token. The crystal split,
the cluster sizes, the UMAP settings and the sampled patch tokens are the same as in the block-2 pages, so the two
can be compared point for point.</p>
<ul>
<li><a href="overlay.html">Cluster overlay</a>: each patch of a frame coloured by its cluster.</li>
<li><a href="patches.html">Patches</a>: UMAP of {s['umap_tokens']:,} patches; hover shows the patch in its frame.</li>
<li><a href="frames.html">Frames</a>: UMAP of all frames; hover shows the frame.</li>
</ul>
<p>One difference from the block-2 pages: here every feature is standardized before PCA, because the four blocks
differ in scale. The block-2 pages use the tokens unscaled.</p>
<h2>What the patch clusters follow (held-out crystals)</h2>
<p>eta2 is the share of the variance of a quantity explained by cluster membership. The last column is the share of
held-out patches whose cluster equals the most common cluster at the same patch position; a value near 1 means the
clusters are mostly a map of position. PCA to {s['patch_pca']} dimensions keeps
{100 * m['clusters']['pca_explained']:.1f}% of the variance of the standardized features.</p>
{table(["Features", "k"] + [h for _, h in cols] + ["Same cluster as most common at that position"], rows)}
</main>"""
    intro = f"<p>DINOv3 features of 4D-STEM diffraction frames, {v['name']}: reduction, clustering and physical meaning.</p>"
    (HTML / "index.html").write_text(page("DINO features vs diffraction physics", intro, body, [], ""))


def images() -> None:
    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    for i in range(len(window)):
        frame = np.clip(np.rint(255 * window[i].astype(np.float32)), 0, 255).astype(np.uint8)
        Image.fromarray(frame).save(HTML / "img" / f"{i:05d}.jpg", quality=88)


def main() -> None:
    global ANALYSIS, HTML, ASSET, VARIANT
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=None)
    VARIANT = parser.parse_args().variant
    if VARIANT is not None:
        ANALYSIS, HTML, ASSET = ANALYSIS / VARIANT, HTML / VARIANT, "../"
    (HTML / "data").mkdir(parents=True, exist_ok=True)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    split = np.load(ANALYSIS / "split.npz")
    patch = np.load(ANALYSIS / "patch.npz")
    if VARIANT is None:
        (HTML / "img").mkdir(parents=True, exist_ok=True)
        (HTML / "plotly.min.js").write_text(get_plotlyjs())
        images()
    frames_page(labels, split)
    patches_page(labels, split, patch)
    overlay_page(labels, split, patch)
    if VARIANT is None:
        index_page()
        if compare_ready():
            compare_page(labels, split)
        if blocks_ready():
            blocks_page()
    else:
        variant_index()
    size = sum(p.stat().st_size for p in HTML.rglob("*") if p.is_file())
    print(f"wrote {HTML} ({size / 1e6:.0f} MB, {sum(1 for _ in HTML.rglob('*'))} files)")


if __name__ == "__main__":
    main()
