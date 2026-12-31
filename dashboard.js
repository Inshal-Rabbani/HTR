"use strict";
const el = id => document.getElementById(id);
let dataset = 0, matched = false;
const languages = ["Urdu","Arabic","Kurdish"];
const pct = x => Number(x).toFixed(2) + "%";
const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length;
const sd = xs => Math.sqrt(xs.reduce((s,x)=>s+(x-mean(xs))**2,0)/(xs.length-1));
async function rows(name) {
  const r = await fetch("results/" + name + ".csv");
  if (!r.ok) throw Error(name);
  // These five published tables contain simple labels and numbers only.
  const [head,...lines] = (await r.text()).trim().split(/\r?\n/);
  const keys = head.split(",");
  return lines.map(line => {
    const cells=line.split(",");
    if (cells.length !== keys.length) throw Error(name);
    return Object.fromEntries(keys.map((k,i)=>[k,cells[i]]));
  });
}
async function start(){
  const image = new Image();
  image.src="results/control_examples.png";
  const [sweep,control,encoders,counts,budgets]=await Promise.all(
    ["test1_summary","control_equal_K","encoder_summary","inputs","pca_budgets"].map(rows));
  await image.decode();
  if (image.naturalWidth!==1930 || image.naturalHeight!==1190) throw Error("Unexpected figure size");
  el("target").replaceChildren(...sweep.filter(r=>r.dataset==="Urdu" && r.side==="Top").map(r=>new Option(+r.target_pct+"%",+r.target_pct)));
  el("target").value="10";
  function update(){
    const lang=languages[dataset], same=r=>r.dataset===lang;
    const target=+el("target").value, base=sweep.find(r=>same(r)&&r.side==="Original");
    const rowsFor=(side,goal)=>{
      if(matched) return sweep.find(r=>same(r)&&r.side===side&&+r.target_pct===goal);
      const v=control.filter(r=>same(r)&&r.side===side).map(r=>+r.accuracy_pct);
      return {K:32,mean_acc:mean(v),sd_acc:sd(v)};
    };
    const all=[base,rowsFor("Top",target),rowsFor("Bottom",target)];
    const labels=["Original","Top","Bottom"],colors=["#a6bdd9","#70ebc9","#a7acff"];
    el("target").disabled=!matched;
    el("glyphs").replaceChildren();
    [0,...(matched?[1,2]:[3,4])].forEach((col,i)=>{
      const box=document.createElement("div"),canvas=document.createElement("canvas");
      canvas.width=canvas.height=308;
      canvas.setAttribute("aria-label",lang+" "+labels[i]+" example");
      // The original figure provides examples at K=32 and the 10% target only.
      canvas.getContext("2d").drawImage(image,66+385*col,117+355*dataset,308,308,0,0,308,308);
      box.append(canvas);
      const title=document.createElement("strong"), sub=document.createElement("small");
      title.textContent=labels[i];
      sub.textContent=i?rowsFor(labels[i],10).K+" PCs":"32 × 32 px";
      box.append(title,sub);
      el("glyphs").append(box);
    });
    el("caption").textContent=matched?"Example fixed at the 10% target. Change the selector to explore measured scores at other targets.":"Both reconstructions keep 32 principal components (PCs). The top group captures much more variation.";
    el("bars").innerHTML=all.map((row,i)=>'<div class="row"><span>'+labels[i]+(i?' · '+row.K+' PCs':'')+'</span><strong style="color:'+colors[i]+'">'+pct(row.mean_acc)+' <small>± '+Number(row.sd_acc).toFixed(2)+'</small></strong></div><div class="meter"><i style="background:'+colors[i]+';width:'+pct(row.mean_acc)+'"></i></div>').join("");
    const gap=+all[1].mean_acc-all[2].mean_acc;
    const overlap=matched?+budgets.find(r=>same(r)&&+r.target_pct===target).shared_K:0;
    el("insight").textContent=(matched?"At a "+target+"% target":"With 32 components")+", "+(gap>=0?"the top":"the bottom")+" group leads by "+Math.abs(gap).toFixed(2)+" percentage points."+(overlap?" The groups share "+overlap+" components.":" The groups do not overlap.");
    const c=counts.find(same);
    el("context").textContent=c.classes+" classes   ·   6,400 training images   ·   "+Number(c.test).toLocaleString("en-US")+" test images   ·   Mean ± sample standard deviation across three seeds.";
    const model=encoders.filter(same).sort((a,b)=>a.mean_error-b.mean_error);
    el("scores").innerHTML=model.map(r=>'<tr><td>'+r.method+'</td><td>'+Number(r.mean_gap).toFixed(3)+'</td><td>'+pct(r.mean_error)+'</td></tr>').join("");
    el("best").textContent="On "+el("lang").children[dataset].textContent+", "+model[0].method+" had the lowest average probe error at "+pct(model[0].mean_error)+".";
  }
  for(const key of ["mode","lang"]) Array.from(el(key).children).forEach((b,i)=>{
    b.onclick=()=>{
      if(key==="mode") matched=Boolean(i); else dataset=i;
      for(const btn of el(key).children) btn.setAttribute("aria-pressed",btn===b);
      update();
    };
  });
  el("target").onchange=update;
  update();
}
start().catch(()=>{el("bars").textContent="Could not load the result files. Use the Results link below or serve this directory over HTTP.";});
