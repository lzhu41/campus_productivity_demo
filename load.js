'use strict';
// The system load of one record: a task timeline above one chart per measure, all on one time axis.
let loadShown=null,loadData=null,loadView=[0,1],loadCursor=null;
const loadColors=['#2563eb','#dc2626','#16a34a','#d97706','#7c3aed','#0891b2','#db2777','#65a30d','#475569','#b45309','#0d9488','#9333ea'];
const loadHidden=new Set((()=>{try{return JSON.parse(localStorage.loadHidden)}catch{return []}})());
const LOAD_LEFT=52,LOAD_RIGHT=10,LOAD_GAP=12000,OTHER='其他（不属于任何服务）';
// A sample is the average since the one before it, so it holds backwards over the empty grid cells.
function heldBack(values,step){
 const out=values.slice();let next=null,at=0;
 for(let i=out.length-1;i>=0;i--){
  if(out[i]!=null){next=out[i];at=i}
  else if(next!=null&&(at-i)*step<=LOAD_GAP)out[i]=next;
 }
 return out;
}
// Mean over the given times, weighted by how long each cell lay inside them, and the highest value.
function loadStats(line,spans){
 const {start,step,size}=loadData;let sum=0,weight=0,peak=null;
 for(const [a,b] of spans)for(let i=Math.max(0,Math.floor((a-start)/step));i<size&&start+i*step<b;i++){
  const v=line.filled[i],w=Math.min(b,start+(i+1)*step)-Math.max(a,start+i*step);
  if(v==null||w<=0)continue;
  sum+=v*w;weight+=w;if(peak==null||v>peak)peak=v;
 }
 return weight?{mean:sum/weight,peak}:null;
}
// A chart per service is named as the whole device's chart is, plus 按服务.
function serviceTitle(title){
 const whole=(kind,measure)=>{
  const found=loadData.charts.map(c=>c.title).filter(t=>t.startsWith(kind)&&t.endsWith(' '+measure));
  return found.length===1?found[0]:`${kind} ${measure}`;  // several kinds of card: name none
 };
 return {'CPU 按服务（按逻辑线程计）':'CPU 利用率 按服务（按逻辑线程计）','内存按服务':'内存占用 按服务',
  '显存按服务':whole('独显','显存')+' 按服务','独显利用率按服务':whole('独显','利用率')+' 按服务',
  '核显利用率按服务':'核显 利用率 按服务'}[title]||title;
}
// Charts per service are drawn stacked; what the machine used beyond the services is its own band.
function loadRows(record){
 const names=[],colour=name=>{if(!names.includes(name))names.push(name);return loadColors[names.indexOf(name)%loadColors.length]};
 const split=loadData.charts.some(c=>c.title==='内存按服务'&&c.lines.some(l=>!l.name.startsWith('整机')));
 return loadData.charts.filter(c=>!(split&&c.title==='内存占用')).map(c=>{
  const stacked=c.title.includes('按服务');
  const lines=c.lines.map(l=>({name:loadName(l.name,record),filled:heldBack(l.v,loadData.step),machine:l.name.startsWith('整机')}));
  for(const line of lines)line.color=!stacked?loadColors[lines.indexOf(line)%loadColors.length]:line.machine?'#111827':colour(line.name);
  const whole=lines.find(l=>l.machine),parts=lines.filter(l=>!l.machine);
  if(stacked&&whole&&parts.length)lines.push({name:OTHER,color:'#cbd5e1',
   filled:whole.filled.map((v,i)=>v==null?null:Math.max(0,v-parts.reduce((n,l)=>n+(l.filled[i]||0),0)))});
  return {...c,title:serviceTitle(c.title),lines,stacked};
 });
}
// There is one panel: its home is 05, and the open row of 06 borrows it.
const loadHome=document.createComment('load panel');$('#loadPanel').before(loadHome);
function parkLoad(){const panel=$('#loadPanel');if(panel.closest('#results')){panel.hidden=true;loadHome.after(panel)}}
function hideLoad(){loadShown=loadData=null;$('#loadPanel').hidden=true;loadHome.after($('#loadPanel'))}
// A service is named after its model where the record says which port it served.
function loadName(name,record){
 const port=/-(\d{5})$/.exec(name)?.[1];
 const found=port&&Object.values(record?.deployment||{}).find(d=>String(d.url||'').includes(':'+port));
 return found?`${found.model} · ${deviceName(found.device)}`
  :{'ir_worker.py':'推理子进程','std_ocr.py':'OCR 子进程'}[name]||name.replace(/^case1-/,'');
}
async function showLoad(kind,id,title,reveal=false,host=null){
 if(!host&&openResults.size){openResults.clear();resultTable()}
 const same=loadShown?.kind===kind&&loadShown.id===id;
 loadShown={kind,id,title};
 const panel=$('#loadPanel');panel.hidden=false;
 if(host)host.append(panel);else loadHome.after(panel);
 if(reveal){unfold(panel);panel.scrollIntoView({block:'start'})}
 if(same&&loadData){$('#loadTitle').textContent=`系统负载 · ${title}`;drawLoad();return}
 loadData=null;$('#loadTitle').textContent=`系统负载 · ${title}`;$('#loadRange').textContent='读取中…';
 $('#loadToggles').replaceChildren();$('#loadCharts').replaceChildren();$('#loadStages').replaceChildren();
 try{
  const reply=await fetch(`/load?${kind}=${id}`,{cache:'no-store'}),body=await reply.json();
  if(loadShown.id!==id)return;
  if(!reply.ok)throw Error(body.error);
  loadData=body.load;loadData.deployment=body.deployment;loadData.probe=body.probe;
  if(!loadData.charts.length){$('#loadRange').textContent='这段时间没有采样数据（采样记录只保留约一天，或监控当时已暂停）';loadData=null;return}
  loadView=[loadData.start,loadData.end];loadCursor=null;buildLoad();
 }catch(e){if(loadShown?.id===id)$('#loadRange').textContent=e.message}
}
// A stage as the page names it elsewhere: a step of the answer chain or of a build.
const stageLabel=key=>(labels[key]||(typeof stageNames!=='undefined'&&stageNames[key])||key).split(' ')[0];
// A single-model test is that model at work, not a step of the answer chain.
const loadStage=key=>loadData.probe&&loadData.lanes.every(l=>l.bars.every(b=>b[2]===key))?loadData.probe:stageLabel(key);
const LOAD_LANES=16;  // more in flight than this are counted but not drawn
// The capacity or theoretical bandwidth of this machine, for the curves that have one.
function limitNote(title){
 const known=detected.limits||{};
 if(/内存带宽/.test(title))return known.dram_gbs?` · 上限 ${num(known.dram_gbs)}（读+写）`:'';
 if(/^内存占用/.test(title))return detected.memory_gb?` · 共 ${num(detected.memory_gb)} GB`:'';
 if(/^独显.*显存/.test(title)){const card=detected.gpus?.find(g=>!g.integrated);return card?` · 每卡共 ${num(card.memory_gb)} GB`:''}
 return '';
}
function buildLoad(){
 const record=loadData.deployment?loadData:current||retained;
 const rows=[{title:'任务时间轴',lanes:loadData.lanes},...loadRows(record)];
 $('#loadToggles').replaceChildren(...rows.map(row=>{
  const label=el('label',''),box=el('input','');box.type='checkbox';box.checked=!loadHidden.has(row.title);
  box.onchange=()=>{loadHidden[box.checked?'delete':'add'](row.title);localStorage.loadHidden=JSON.stringify([...loadHidden]);row.node.hidden=!box.checked;drawLoad()};
  label.append(box,row.title);return label;
 }));
 $('#loadCharts').replaceChildren(...rows.map(row=>{
  const node=el('div','','loadRow'),head=el('div',''),canvas=el('canvas','');
  head.append(el('b',(row.unit?`${row.title} · ${row.unit}`:row.title)+limitNote(row.title)));
  row.values=[];
  if(row.stacked)head.firstChild.textContent+='（堆叠）';
  for(const line of row.lines||[]){
   const item=el('span',''),mark=el('i',''),value=el('span','');mark.style.background=line.color;
   item.append(mark,line.name+' ',value);head.append(item);row.values.push(value);
  }
  canvas.height=row.lanes?Math.max(1,Math.min(LOAD_LANES,row.lanes.length))*20+20:row.stacked?140:110;
  // the timeline stays in sight while the charts scroll under it, unless it is too tall for that
  if(row.lanes&&row.lanes.length<=6)node.classList.add('pinned');
  node.append(head,canvas);node.hidden=loadHidden.has(row.title);row.node=node;row.canvas=canvas;
  wireLoad(canvas);return node;
 }));
 // the timeline names its colours and says how long each stage was at work
 const timeline=rows[0],bars=timeline.lanes.flatMap(l=>l.bars);
 timeline.keys=[...new Set(bars.map(b=>b[2]))];
 timeline.node.firstChild.append(...timeline.keys.map((key,i)=>{
  const item=el('span',''),mark=el('i','');mark.style.background=loadColors[i%loadColors.length];
  const spent=bars.filter(b=>b[2]===key).map(b=>b[1]-b[0]),total=spent.reduce((a,b)=>a+b,0);
  // a build's pieces are busy stretches, not requests
  item.append(mark,`${loadStage(key)} ${loadShown.kind==='task'&&spent.length>1?`${count(spent.length)} 次 · 平均 ${num(total/spent.length)}`:num(total)} ms`);return item;
 }));
 if(timeline.lanes.length>LOAD_LANES)timeline.node.firstChild.append(el('small',`另有 ${count(timeline.lanes.length-LOAD_LANES)} 条并发泳道未画出（汇总表包含它们）`));
 if(loadData.note)$('#loadToggles').append(el('small',loadData.note,'loadNote'));
 // say why a whole kind of curve is missing, rather than leave a gap
 if(!loadData.charts.some(c=>c.title.includes('按服务')))
  $('#loadToggles').append(el('small','这个任务运行时还没有记录分服务数据，所以只有整机曲线（没有按模型服务拆分的 CPU、内存、显存和 GPU 曲线）。重新执行一次任务就能看到。','loadNote'));
 loadData.rows=rows;drawLoad();stageTable();
}
function wireLoad(canvas){
 const at=e=>{const box=canvas.getBoundingClientRect(),x=e.clientX-box.left;
  return loadView[0]+Math.min(1,Math.max(0,(x-LOAD_LEFT)/(box.width-LOAD_LEFT-LOAD_RIGHT)))*(loadView[1]-loadView[0])};
 const clamp=(from,to)=>{
  const all=loadData.end-loadData.start,width=Math.min(all,Math.max(1000,to-from));
  const left=Math.min(loadData.end-width,Math.max(loadData.start,from));
  loadView=[left,left+width];
 };
 canvas.addEventListener('wheel',e=>{
  e.preventDefault();
  const t=at(e),k=e.deltaY>0?1.25:0.8;
  clamp(t-(t-loadView[0])*k,t+(loadView[1]-t)*k);drawLoad();
 },{passive:false});
 let drag=null;
 canvas.onpointerdown=e=>{drag={x:e.clientX,view:[...loadView]};canvas.setPointerCapture(e.pointerId)};
 canvas.onpointerup=canvas.onpointercancel=()=>{drag=null};
 canvas.onpointermove=e=>{
  if(drag){
   const box=canvas.getBoundingClientRect(),shift=(drag.x-e.clientX)/(box.width-LOAD_LEFT-LOAD_RIGHT)*(drag.view[1]-drag.view[0]);
   clamp(drag.view[0]+shift,drag.view[1]+shift);
  }
  loadCursor=at(e);drawLoad();
 };
 canvas.addEventListener('pointermove',e=>loadTip(canvas,e));
 canvas.onpointerleave=()=>{loadCursor=null;$('#loadTip').hidden=true;drawLoad()};
 canvas.ondblclick=()=>{loadView=[loadData.start,loadData.end];drawLoad()};
}
// About four steps up an axis, of 1, 2, 2.5 or 5 times a power of ten; 2.5 only where it stays whole.
function niceStep(top){
 const rough=top/4,power=10**Math.floor(Math.log10(rough));
 return [1,2,2.5,5,10].filter(m=>m!==2.5||power>=10).map(m=>m*power).find(v=>v>=rough);
}
// Seconds from the start of the task: what one compares runs by.
const sinceTask=t=>num((t-loadData.task[0])/1000);
function drawLoad(){
 if(!loadData)return;
 const [from,to]=loadView,style=getComputedStyle($('#loadPanel')),ink=style.getPropertyValue('--muted'),grid=style.getPropertyValue('--line');
 $('#loadRange').textContent=`${new Date(loadData.task[0]).toLocaleString('zh-CN',{hour12:false})} 开始 · 任务 ${num((loadData.task[1]-loadData.task[0])/1000)} s · 当前显示 ${sinceTask(from)} – ${sinceTask(to)} s`;
 for(const row of loadData.rows){
  if(row.node.hidden)continue;
  const canvas=row.canvas,width=canvas.clientWidth,height=+(canvas.dataset.h||(canvas.dataset.h=canvas.height)),ratio=devicePixelRatio||1;
  if(!width)continue;
  canvas.width=width*ratio;canvas.height=height*ratio;canvas.style.height=height+'px';
  const g=canvas.getContext('2d');g.setTransform(ratio,0,0,ratio,0,0);g.font='11px system-ui';
  const plot=width-LOAD_LEFT-LOAD_RIGHT,x=t=>LOAD_LEFT+(t-from)/(to-from)*plot,bottom=height-16;
  // time axis
  const rough=(to-from)/1000/8,power=10**Math.floor(Math.log10(rough)),tick=[1,2,5,10].map(m=>m*power).find(v=>v>=rough)*1000;
  g.strokeStyle=grid;g.fillStyle=ink;g.lineWidth=1;g.textAlign='center';
  for(let t=loadData.task[0]+Math.ceil((from-loadData.task[0])/tick)*tick;t<=to;t+=tick){
   g.beginPath();g.moveTo(x(t),0);g.lineTo(x(t),bottom);g.stroke();g.fillText(sinceTask(t)+' s',x(t),height-4);
  }
  g.save();
  if(row.lanes){
   g.textAlign='right';g.fillStyle=ink;
   row.lanes.slice(0,LOAD_LANES).forEach((lane,i)=>g.fillText((lane.name.startsWith('请求')||lane.name.startsWith('在途')?lane.name:stageLabel(lane.name)).slice(0,6),LOAD_LEFT-4,i*20+14));
   g.beginPath();g.rect(LOAD_LEFT,0,plot,bottom);g.clip();g.textAlign='left';
   row.lanes.slice(0,LOAD_LANES).forEach((lane,i)=>{
    for(const [a,b,key] of lane.bars){
     if(b<from||a>to)continue;
     const left=x(a),w=Math.max(1,x(b)-left),name=loadStage(key);
     g.fillStyle=loadColors[row.keys.indexOf(key)%loadColors.length];g.fillRect(left,i*20+3,w,15);
     if(g.measureText(name).width+6<w){g.fillStyle='#fff';g.fillText(name,left+3,i*20+14)}
    }
   });
  }else{
   let top=0;
   const bands=row.stacked?row.lines.filter(l=>!l.machine):[];
   const first=Math.max(0,Math.floor((from-loadData.start)/loadData.step)-1),last=Math.min(loadData.size-1,Math.ceil((to-loadData.start)/loadData.step)+1);
   for(const line of row.lines)for(let i=first;i<=last;i++)if(line.filled[i]>top)top=line.filled[i];
   for(let i=first;bands.length&&i<=last;i++)top=Math.max(top,bands.reduce((n,l)=>n+(l.filled[i]||0),0));
   const percent=row.title.includes('利用率')&&!row.title.includes('逐核')&&!row.title.includes('服务');
   // room above the highest value, but a utilisation that stays within 100 ends there
   const want=percent?100:row.title.includes('利用率 按服务')&&top<=100?Math.min(100,top*1.05||1):top*1.05||1;
   const step=niceStep(want);
   top=percent?100:Math.ceil(want/step)*step;
   const y=v=>8+(1-v/top)*(bottom-8);
   g.textAlign='right';g.textBaseline='middle';
   for(let v=0;v<=top+step/2;v+=step){
    g.fillText(v?num(v):'0',LOAD_LEFT-4,y(v));
    g.beginPath();g.moveTo(LOAD_LEFT,y(v));g.lineTo(width-LOAD_RIGHT,y(v));g.stroke();
   }
   g.textBaseline='alphabetic';
   g.beginPath();g.rect(LOAD_LEFT,0,plot,bottom+1);g.clip();
   // a band under the chart for each stage; several requests at once would only blur them
   const stageBars=loadData.lanes.length===1?loadData.lanes[0].bars:[],keys=loadData.rows[0].keys;
   for(const [a,b,key] of stageBars){
    g.globalAlpha=.09;g.fillStyle=loadColors[keys.indexOf(key)%loadColors.length];
    g.fillRect(x(a),0,x(b)-x(a),bottom);g.globalAlpha=1;
   }
   const at=i=>loadData.start+i*loadData.step;
   const base=new Array(last+1).fill(0);
   for(const line of bands){
    g.fillStyle=line.color;g.globalAlpha=.75;
    for(let i=first;i<=last;i++){
     const v=line.filled[i];if(!v)continue;
     g.fillRect(x(at(i)),y(base[i]+v),Math.max(1,x(at(i+1))-x(at(i)))+.5,y(base[i])-y(base[i]+v));base[i]+=v;
    }
    g.globalAlpha=1;
   }
   for(const line of row.lines){
    if(row.stacked&&!line.machine)continue;
    g.strokeStyle=line.color;g.lineWidth=1.4;g.beginPath();let seen=-1;
    for(let i=first;i<=last;i++){
     const v=line.filled[i];if(v==null)continue;
     // sources sample at different rates: join across short gaps, not across a pause
     seen>=0&&(i-seen)*loadData.step<=LOAD_GAP?g.lineTo(x(at(i)),y(v)):g.moveTo(x(at(i)),y(v));seen=i;
    }
    g.stroke();
   }
   // values under the cursor, or mean and peak while the task ran
   row.lines.forEach((line,n)=>{
    if(loadCursor!=null){
     const value=line.filled[Math.floor((loadCursor-loadData.start)/loadData.step)];
     row.values[n].textContent=value==null?'—':num(value);
    }else{
     const found=loadStats(line,[loadData.task]);
     const slot=row.values[n];slot.style.minWidth='';
     slot.textContent=found?`均 ${num(found.mean)} · 峰 ${num(found.peak)}`:'—';
     slot.style.minWidth=slot.getBoundingClientRect().width+'px';
    }
   });
  }
  // where the task itself began and ended, and the cursor shared by every row
  g.strokeStyle=ink;g.setLineDash([4,3]);
  for(const t of loadData.task){g.beginPath();g.moveTo(x(t),0);g.lineTo(x(t),bottom);g.stroke()}
  g.setLineDash([]);
  if(loadCursor!=null){g.strokeStyle='#dc2626';g.beginPath();g.moveTo(x(loadCursor),0);g.lineTo(x(loadCursor),bottom);g.stroke()}
  g.restore();
 }
}
// What every line reads under the pointer, the largest first, next to the pointer itself.
function loadTip(canvas,e){
 const tip=$('#loadTip'),row=loadData?.rows.find(r=>r.canvas===canvas);
 if(!row||loadCursor==null){tip.hidden=true;return}
 const i=Math.floor((loadCursor-loadData.start)/loadData.step);
 const stage=[...new Set(loadData.lanes.flatMap(l=>l.bars).filter(([a,b])=>a<=loadCursor&&loadCursor<=b).map(b=>loadStage(b[2])))];
 const found=(row.lines||[]).map(l=>[l,l.filled[i]]).filter(([,v])=>v!=null).sort((a,b)=>b[1]-a[1]);
 tip.replaceChildren(el('b',`${sinceTask(loadCursor)} s${stage.length?' · '+stage.join('、'):''}`),...found.map(([line,v])=>{
  const item=el('div',''),mark=el('i','');mark.style.background=line.color;
  item.append(mark,el('span',line.name),el('b',`${num(v)} ${row.unit}`));return item;
 }));
 tip.hidden=false;
 const width=tip.offsetWidth,height=tip.offsetHeight;
 tip.style.left=(e.clientX+16+width>innerWidth?e.clientX-16-width:e.clientX+16)+'px';
 tip.style.top=Math.max(4,Math.min(innerHeight-height-4,e.clientY+12))+'px';
}
// Stage by stage, who used the machine: mean and peak while that stage was at work.
function stageTable(){
 const bars=loadData.lanes.flatMap(l=>l.bars),rows=loadData.rows.slice(1);
 const union=list=>list.sort((a,b)=>a[0]-b[0]).reduce((out,[a,b])=>{
  const last=out[out.length-1];
  last&&a<=last[1]?last[1]=Math.max(last[1],b):out.push([a,b]);return out;
 },[]);
 const stages=[['整个任务',[loadData.task]],...loadData.rows[0].keys.map(key=>[loadStage(key),union(bars.filter(b=>b[2]===key).map(b=>[b[0],b[1]]))])];
 const table=(title,columns)=>{
  if(!columns.length)return [];
  const node=el('table',''),head=el('tr','');
  head.append(el('th','阶段'),el('th','耗时 ms'),...columns.map(c=>el('th',c.name)));node.append(head);
  for(const [name,spans] of stages){
   const length=spans.reduce((n,[a,b])=>n+b-a,0),line=el('tr','');
   line.append(el('td',name),el('td',num(length)),...columns.map(c=>{
    // a stage shorter than the sampling step cannot be told from its neighbours
    const found=length>=200&&loadStats(c,spans),cell=el('td',found?`${num(found.mean)} / ${num(found.peak)}`:'—');
    if(found&&length<500)cell.className='rough';
    return cell;
   }));
   node.append(line);
  }
  const box=el('div','','stageBox');box.append(el('b',title),node);return [box];
 };
 const pick=test=>rows.filter(r=>test(r.title));
 // performance and efficiency cores apart, then each service
 const cpu=[...pick(t=>/^CPU .*核 利用率/.test(t)).flatMap(r=>r.lines.map(l=>({...l,name:l.name}))),
  ...pick(t=>t.startsWith('CPU 利用率 按服务')).flatMap(r=>r.lines.filter(l=>!l.machine&&l.name!==OTHER))];
 const gpu=[...pick(t=>/(核显|^独显.*|^NPU) ?利用率$/.test(t)).flatMap(r=>r.lines.map(l=>({...l,name:`${l.name}（整机）`}))),
  ...pick(t=>/利用率 按服务$/.test(t)).flatMap(r=>r.lines.map(l=>({...l,name:`${l.name}（${r.title.slice(0,2)}）`})))];
 const boxes=[...table('CPU % · 均 / 峰（逐核相加）',cpu),...table('GPU / NPU 利用率 % · 均 / 峰',gpu)];
 $('#loadStages').replaceChildren(...boxes.length?[el('h4','阶段 × 服务汇总'),
  el('small','— 表示阶段短于 200 ms，采样分辨不出；灰色数字的阶段短于 500 ms，仅供参考。并发时同一阶段的时间合并计算，同一时刻的其他阶段也算在内。'),...boxes]:[]);
}
$('#loadReset').onclick=()=>{if(loadData){loadView=[loadData.start,loadData.end];drawLoad()}};
new ResizeObserver(()=>drawLoad()).observe($('#loadPanel'));
