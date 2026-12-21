"""Step 19. One page of charts for the findings of steps 16 to 20: ``outputs/html/findings.html``.

Nothing is recomputed. The charts read ``metrics_umap_blocks.json`` and ``metrics_structure.json`` (scores),
``umap_blocks.npz`` (one frame map), ``labels.npz`` and ``crystals.csv``. The structure-score chart is left out when
``metrics_structure.json`` is missing.

    .venv/bin/python scripts/19_findings_page.py
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs" / "analysis"
HTML = ROOT / "outputs" / "html"
MAP = ("2+3+4", "cosine")           # the frame map drawn in the structure chart
NO_INFORMATION = -0.07              # centre-offset R2 of a map that carries nothing (FINDINGS entry 9)
SYSTEMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")


def main() -> None:
    metrics = json.loads((ANALYSIS / "metrics_umap_blocks.json").read_text())
    labels = np.load(ROOT / "outputs" / "labels.npz")
    with open(ROOT / "outputs" / "crystals.csv", newline="") as handle:
        crystals = list(csv.DictReader(handle))

    # ---- chart 1: centre offset by how it is read
    single = metrics["single centre"]
    rows = [("Linear read-out on the features", "euclidean", "centre offset R2, linear read-out (step 14)"),
            ("15 nearest patches, full features", "euclidean", "centre offset R2, 15 neighbours in the full features"),
            ("15 nearest patches, 50 dimensions", "euclidean", "centre offset R2, 15 neighbours in the 50-dim input"),
            ("15 nearest in the 2-D map (cosine)", "cosine", "centre offset R2, 15 map neighbours"),
            ("15 nearest in the 2-D map (Euclidean)", "euclidean", "centre offset R2, 15 map neighbours")]
    offset = {"sets": list(single), "series": [{"name": name, "values": [single[s][metric].get(key) for s in single]}
                                               for name, metric, key in rows], "none": NO_INFORMATION}

    # ---- chart 2: how much of a neighbourhood the maps keep, as the range over block sets and distances
    def spread(pop: str, key: str) -> list | None:
        v = [sc[key] for e in metrics[pop].values() for sc in e.values() if sc.get(key) is not None]
        return [min(v), max(v), len(v)] if v else None
    pops = [("sampled patches", "Sampled patches (40,000)"), ("single centre", "Patches with one strong centre (20,000)"),
            ("frames", "Frames (2,500)")]
    measures = [("feature neighbours kept", "Neighbours in the full features that stay neighbours in the map"),
                ("pixel neighbours kept", "Neighbours in the pixels that stay neighbours in the map"),
                ("seed agreement", "Neighbours that two seeds of the map share")]
    trust = {"pops": [label for _, label in pops],
             "series": [{"name": label, "ranges": [spread(pop, key) for pop, _ in pops]} for key, label in measures]}

    # ---- chart 3: one frame map, coloured by the crystal system where it is known
    saved = np.load(ANALYSIS / "umap_blocks.npz")
    xy = saved[f"frames|{MAP[0]}|{MAP[1]}|seed 0|n=15|min_dist=0.1"]
    spec = labels["frame_specimen"].astype(int)
    describe = lambda c: f"crystal {c['number']}" + (f" ({c['formula']}, {c['crystal_system']}" +
                                                    (f", {c['space_group_symbol']}" if c["space_group_symbol"] else "") + ")"
                                                    if c["crystal_system"] else "")
    structure = {"x": np.round(xy[:, 0], 3).tolist(), "y": np.round(xy[:, 1], 3).tolist(), "crystal": spec.tolist(),
                 "system": [c["crystal_system"] for c in crystals], "name": [describe(c) for c in crystals],
                 "angle": labels["frame_alpha_mrad"].astype(float).tolist(),
                 "thickness": labels["frame_thickness"].astype(int).tolist(), "map": f"blocks {MAP[0]}, {MAP[1]} distance, seed 0"}

    # ---- chart 4: crystal systems of the analysed crystals, split by the centering of the space group
    known = [c for c in crystals if c["crystal_system"]]
    letters = sorted({c["space_group_symbol"][0] for c in known if c["space_group_symbol"]}, key="PCABIFR".find)
    dataset = {"n": len(known), "systems": list(SYSTEMS),
               "series": [{"name": letter,
                           "values": [sum(1 for c in known if c["crystal_system"] == sy and c["space_group_symbol"][:1] == letter)
                                      for sy in SYSTEMS],
                           "who": [", ".join(f"{c['formula']} ({c['space_group_symbol']})" for c in known
                                             if c["crystal_system"] == sy and c["space_group_symbol"][:1] == letter) for sy in SYSTEMS]}
                          for letter in letters]}

    # ---- chart 5: the structure score of every frame map (cosine distance), with the shuffled-label reference
    score = None
    if (ANALYSIS / "metrics_structure.json").exists():
        st = json.loads((ANALYSIS / "metrics_structure.json").read_text())
        key = "same structure, nearest other crystal"
        score = {"maps": list(st["maps"]), "shuffles": st["settings"]["shuffles"],
                 "labels": [{"name": label, **{out: [st["maps"][m]["cosine"][label][k] for m in st["maps"]]
                                               for out, k in (("observed", key), ("mean", "shuffled labels, mean"),
                                                              ("top", "shuffled labels, 95th percentile"))}}
                            for label in ("crystal system", "lattice")],
                 "drawn": {label: st["maps"][MAP[0]][MAP[1]][label] for label in ("crystal system", "lattice")}}

    data = {"offset": offset, "trust": trust, "structure": structure, "dataset": dataset, "score": score,
            "known": [describe(c) for c in known], "n": len(crystals)}
    (HTML / "findings.html").write_text(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {HTML / 'findings.html'}: structure known for {len(known)} of {len(crystals)} crystals")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Findings in charts</title>
<style>
body{font-family:sans-serif;margin:0 auto;max-width:1500px;padding:14px 18px;color:#222}
h1{font-size:19px;margin:0 0 4px}h2{font-size:15px;margin:0 0 4px}
p{font-size:13px;line-height:1.45;margin:0 0 6px;color:#333}.note{color:#666;font-size:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px 22px;margin-top:14px}
.card{border:1px solid #d8dee4;border-radius:6px;padding:12px 14px;min-width:0}.plot{height:430px}
@media(max-width:1100px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>Findings in charts: UMAP maps by block set, and crystal structure</h1>
<p class="note">Charts of the numbers in <code>metrics_umap_blocks.json</code>, <code>metrics_structure.json</code> and <code>crystals.csv</code>;
nothing is recomputed here. Charts 1 and 2 score crystals held out of the read-outs; the maps themselves, and charts 3 and 5, use all crystals.
<a href="umap_interactive.html">Interactive maps</a> · <a href="umap_blocks.html">Static maps</a> · <a href="index.html">Index</a></p>
<div class="grid">
 <div class="card"><h2>1. The position of a Bragg centre is in the features and is lost in the 2-D map</h2>
  <p>How well the offset of the centre inside its patch is predicted (R², mean of row and column), for each set of
  transformer blocks. The dashed line is a map that carries no information. The linear read-out was not scored for
  2+5+8+11, the set the other pages draw.</p><div class="plot" id="offset"></div></div>
 <div class="card"><h2>2. Frame maps can be trusted; patch maps only at coarse scale</h2>
  <p>Share of a point's 10 nearest neighbours that the 2-D map keeps. Each bar spans the lowest to the highest map,
  over all block sets and both distances.</p><div class="plot" id="trust"></div></div>
 <div class="card"><h2 id="structureTitle"></h2>
  <p id="structureText"></p><div class="plot" id="structure"></div></div>
 <div class="card"><h2 id="datasetTitle"></h2>
  <p>Catalog structure of each analysed crystal. The bars are split by the centering of the space group: cubic F is an
  fcc lattice and cubic I a bcc lattice. All of them are compounds; hover a bar for the formulas.</p><div class="plot" id="dataset"></div></div>
 <div class="card" id="scoreCard" style="grid-column:1/-1"><h2>5. Neighbouring crystals share a lattice more often than chance; the crystal system is clear only for the final CLS token</h2>
  <p id="scoreText"></p><div class="plot" id="score" style="height:400px"></div></div>
</div>
<script src="plotly.min.js"></script>
<script>
const D=__DATA__;
const cfg={responsive:true,displaylogo:false};
const pct=v=>Math.round(100*v)+'%';

// 1
(function(){const o=D.offset,colours=['#1b3a57','#2f6f9f','#7fb3d5','#d95f02','#f0a868'];
 const sets=o.sets.map(s=>s.replace(' (current pages)','<br>(pages)').replace('+7+10+11','+<br>7+10+11'));
 const traces=o.series.map((s,i)=>({type:'bar',name:s.name,x:sets,y:s.values,marker:{color:colours[i]},
  hovertemplate:'%{x}<br>'+s.name+': %{y:.3f}<extra></extra>'}));
 Plotly.newPlot('offset',traces,{barmode:'group',margin:{l:55,r:10,t:10,b:110},legend:{orientation:'h',y:-0.2,font:{size:11}},
  yaxis:{title:{text:'R² of the centre offset'},zeroline:true,zerolinecolor:'#444'},xaxis:{tickfont:{size:11},tickangle:0},
  shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:o.none,y1:o.none,line:{color:'#999',dash:'dash',width:1}}],
  annotations:[{xref:'paper',x:0.01,y:o.none,yanchor:'top',xanchor:'left',text:'no information',showarrow:false,font:{size:11,color:'#777'}}]},cfg);})();

// 2
(function(){const t=D.trust,colours=['#2f6f9f','#d95f02','#59a14f'];
 const traces=t.series.map((s,i)=>({type:'bar',name:s.name,x:t.pops,base:s.ranges.map(r=>r?r[0]:null),y:s.ranges.map(r=>r?r[1]-r[0]:null),
  marker:{color:colours[i]},text:s.ranges.map(r=>r?pct(r[0])+' to '+pct(r[1]):''),textposition:'outside',cliponaxis:false,
  textfont:{size:10},
  customdata:s.ranges.map(r=>r?r[2]:0),hovertemplate:'%{x}<br>'+s.name+'<br>%{text} over %{customdata} maps<extra></extra>'}));
 Plotly.newPlot('trust',traces,{barmode:'group',margin:{l:55,r:10,t:20,b:110},legend:{orientation:'h',y:-0.2,font:{size:11}},
  yaxis:{title:{text:'share kept'},tickformat:'.0%',range:[0,1]},
  annotations:[{x:t.pops[1],y:0.02,yanchor:'bottom',xshift:8,text:'pixels<br>not scored',showarrow:false,font:{size:10,color:'#777'}}]},cfg);})();

// 3
(function(){const s=D.structure,colours={monoclinic:'#1f77b4',tetragonal:'#2ca02c',triclinic:'#9467bd',cubic:'#d62728',
  hexagonal:'#ff7f0e',trigonal:'#bcbd22',orthorhombic:'#17becf'};
 const all=D.known.length===D.n,sc=D.score&&D.score.drawn['crystal system'];
 document.getElementById('structureTitle').textContent=all?'3. The frame map does not arrange frames by crystal system':
  '3. Crystal structure is known for '+D.known.length+' of the '+D.n+' crystals';
 document.getElementById('structureText').innerHTML='The frame map of '+s.map+', one point per frame, coloured by the crystal system of its crystal'+
  (all?'':' (grey: not known; coloured: '+D.known.join('; ')+')')+'. Each crystal\'s frames sit in three separate places, one per convergence angle.'+
  (sc?' In this map a frame\'s nearest frame of another crystal has the same crystal system '+pct(sc['same structure, nearest other crystal'])+
   ' of the time, against '+pct(sc['shuffled labels, mean'])+' with the labels shuffled among crystals.':'');
 const groups={};s.crystal.forEach((c,i)=>{const g=s.system[c]||'unknown';(groups[g]=groups[g]||[]).push(i);});
 const keys=Object.keys(groups).sort((a,b)=>a==='unknown'?-1:b==='unknown'?1:a.localeCompare(b));
 const traces=keys.map(g=>{const ii=groups[g];return {type:'scatter',mode:'markers',name:g+' ('+ii.length+' frames)',
  x:ii.map(i=>s.x[i]),y:ii.map(i=>s.y[i]),text:ii.map(i=>s.name[s.crystal[i]]+' · '+s.angle[i]+' mrad · '+s.thickness[i]+' Å'),
  hovertemplate:'%{text}<extra></extra>',marker:{size:g==='unknown'?4:7,color:g==='unknown'?'#cfcfcf':colours[g],
   line:{width:g==='unknown'?0:0.5,color:'#333'}}};});
 Plotly.newPlot('structure',traces,{margin:{l:40,r:10,t:10,b:90},legend:{orientation:'h',y:-0.22,font:{size:11}},hovermode:'closest',
  xaxis:{title:{text:'UMAP 1'},zeroline:false},yaxis:{title:{text:'UMAP 2'},zeroline:false}},cfg);})();

// 4
(function(){const d=D.dataset,card=document.getElementById('dataset').parentNode;
 if(!d.n){card.style.display='none';return;}
 document.getElementById('datasetTitle').textContent='4. Crystal systems of the '+d.n+' analysed crystals';
 const colours={P:'#8fa3b5',C:'#c8a2c8',A:'#e6c9a8',I:'#2f6f9f',F:'#d62728',R:'#59a14f'};
 const total=d.systems.map((_,j)=>d.series.reduce((a,s)=>a+s.values[j],0));
 const traces=d.series.map(s=>({type:'bar',name:'centering '+s.name,x:d.systems,y:s.values,marker:{color:colours[s.name]||'#999'},
  customdata:s.who,hovertemplate:'%{x} '+s.name+': %{y}<br>%{customdata}<extra></extra>'}));
 Plotly.newPlot('dataset',traces,{barmode:'stack',margin:{l:50,r:10,t:20,b:80},legend:{orientation:'h',y:-0.18,font:{size:11}},
  yaxis:{title:{text:'crystals'}},annotations:d.systems.map((s,j)=>({x:s,y:total[j],yanchor:'bottom',text:String(total[j]),showarrow:false,
   font:{size:12}}))},cfg);})();

// 5
(function(){const sc=D.score;if(!sc){document.getElementById('scoreCard').style.display='none';return;}
 document.getElementById('scoreText').innerHTML='For each frame, the nearest frame of a <b>different</b> crystal at the same convergence angle is taken in the 2-D map '+
  '(cosine distance, mean of three seeds). A bar is the share of frames for which that crystal has the same crystal system (left) or the same lattice (right). '+
  'The grey band runs from the mean to the 95th percentile of the same count with the structure labels shuffled among the crystals ('+sc.shuffles.toLocaleString()+
  ' shuffles). With 34 crystals a few pairs decide the result: three pairs of crystals give most of the lattice matches.';
 const maps=sc.maps.map(s=>s.replace(' (current pages)','<br>(pages)').replace('+7+10+11','+<br>7+10+11').replace('mean of block 0 + final CLS','block 0 mean<br>+ final CLS'));
 const colours=['#2f6f9f','#d95f02'],traces=[];
 sc.labels.forEach((l,i)=>{const ax=i?'2':'';
  traces.push({type:'bar',name:'shuffled labels, mean to 95th percentile',legendgroup:'ref',showlegend:i===0,x:maps,base:l.mean,
   y:l.top.map((t,j)=>t-l.mean[j]),width:0.86,marker:{color:'#dcdcdc'},xaxis:'x'+ax,yaxis:'y'+ax,hoverinfo:'skip'});
  traces.push({type:'bar',name:'same '+l.name,x:maps,y:l.observed,width:0.5,marker:{color:colours[i]},xaxis:'x'+ax,yaxis:'y'+ax,
   hovertemplate:'%{x}<br>same '+l.name+': %{y:.1%}<extra></extra>'});});
 Plotly.newPlot('score',traces,{barmode:'overlay',grid:{rows:1,columns:2,pattern:'independent'},margin:{l:55,r:10,t:30,b:110},
  legend:{orientation:'h',y:-0.32,font:{size:11}},yaxis:{title:{text:'share of frames'},tickformat:'.0%',range:[0,0.32]},
  yaxis2:{tickformat:'.0%',range:[0,0.32]},xaxis:{tickfont:{size:10},tickangle:0},xaxis2:{tickfont:{size:10},tickangle:0},
  annotations:[{xref:'x domain',yref:'y domain',x:0,y:1.08,xanchor:'left',text:'Same crystal system',showarrow:false,font:{size:13}},
   {xref:'x2 domain',yref:'y2 domain',x:0,y:1.08,xanchor:'left',text:'Same lattice',showarrow:false,font:{size:13}}]},cfg);})();
</script></body></html>
"""

if __name__ == "__main__":
    main()
