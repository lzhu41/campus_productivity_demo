'use strict';
const $=s=>document.querySelector(s);
const labels={asr:'语音 ASR',plan:'日期解析 Plan',calendar:'日程查询 Calendar',terms:'检索词 Terms',
 query_embedding:'向量编码 Query embedding',recall:'召回 Recall',rerank:'重排 Rerank',answer:'回答与引用 Answer',ttft:'↳ 回答首字 TTFT',
 parse:'文件解析 Parse',ocr:'图文识别 OCR',det:'↳ 检测 Detection',rec:'↳ 识别 Recognition',chunk:'分块 Chunk',
 doc:'文档编码 Doc embedding',index:'向量索引 Index',save:'持久化 Persist'};
const states={waiting:'等待',running:'运行',done:'完成',skipped:'跳过',failed:'失败',stopped:'已停止'};
const keys=Object.keys(labels),online=keys.slice(0,9),offline=keys.slice(9);
const val=x=>x??'N/A',error=e=>{$('#error').textContent=e.message;$('#error').scrollIntoView({block:'nearest'})};
let token=sessionStorage.workspace||'',info,current,trace,selected=-1;
function el(tag,text,cls=''){
 const node=document.createElement(tag);node.textContent=text;node.className=cls;return node;
}
async function post(path,data={}){
 const r=await fetch('/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Workspace':token},body:JSON.stringify(data)});
 const body=await r.text(),result=body?JSON.parse(body):{};
 if(!r.ok)throw Error(result.error||`请求失败 / HTTP ${r.status}`);
 return result;
}
const route=()=>Object.fromEntries(Object.keys(info.choices).map(k=>[k,$('#r-'+k).value]));
const modelName=p=>p.slice(0,2).join(' · ');
function topology(job){
 const draft=route(),frozen=job?.route||draft,active=new Set();
 if(job?.status==='running'){
  for(const r of [job.offline,...job.rows])if(r)for(const [k,n] of Object.entries(r.nodes))if(n.state==='running')active.add(k);
  if(job.phase.startsWith('加载'))active.add(job.phase.split(' · ')[1]);
 }
 const dirty=Object.keys(draft).some(k=>draft[k]!==frozen[k]);
 $('#live').textContent=job?`${states[job.status]} / ${job.status} · ${job.phase} ${dirty?'· 新配置待应用 / Pending':''}`:'待应用 / Pending';
 $('#topology').replaceChildren(...Object.entries({CPU:'CPU · i7-13700',UHD770:'iGPU · UHD 770',B70:'dGPU · Arc Pro B70'}).map(([device,name])=>{
  const box=el('div','','chip'),groups=new Map();box.append(el('h3',name));
  for(const [k,id] of Object.entries(frozen)){
   const choice=info.options[k][id],p=job?job.profile[k]:choice.profile;
   if((choice?.device||id.split(':').at(-1))!==device)continue;
   const title=`${modelName(p)} · ${p[4]}`;
   if(!groups.has(title))groups.set(title,[]);
   groups.get(title).push(k);
  }
  if(!groups.size)box.append(el('small','空闲 / Idle'));
  for(const [title,tasks] of groups){
   const line=el('div',title,tasks.some(k=>active.has(k))?'live':'');
   const shared=tasks.length>1&&!tasks.includes('index')?(tasks.includes('plan')||frozen[tasks[0]].includes(':')?' · 复用 / Shared':' · 独立服务 / Separate'):'';
   line.append(el('br',''),el('small',tasks.map(k=>(active.has(k)?'▶ ':'')+labels[k]).join(' / ')+shared));box.append(line);
  }
  return box;
 }));
}
function describe(){
 for(const n of document.querySelectorAll('.probeResult'))n.textContent='';
 if(current?.kind==='probe'&&current.status!=='running'){
  $('#summary').textContent='';$('#rows').replaceChildren();$('tbody').replaceChildren();$('output').textContent='';
  flow(online);flow(offline);current=null;$('#export').disabled=true;$('#history').selectedIndex=-1;
 }
 $('#save').textContent='保存自定义 / Save';
 topology(current?.status==='running'?current:null);
}
function preset(saved,hybrid=false){
 const values=Object.entries(info.choices).map(([k,v])=>[k,saved?saved[k]:v[hybrid?v.length-1:0]]);
 if(values.some(([k,d])=>!info.options[k][d]))return error(Error('保存的设备不可用'));
 for(const [k,d] of values){
  const m=$('#m-'+k);m.value=modelName(info.options[k][d].profile);m.fill();$('#r-'+k).value=d;
 }
 describe();
}
function routes(saved){
 $('#routes').replaceChildren();
 $('#inventory').replaceChildren(...Object.entries(info.inventory).map(([name,state])=>el('div',`${name} · ${state}`)));
 $('#preset').textContent=`模型清单 / Inventory · ${Object.keys(info.inventory).length} · 展开查看状态与原因`;
 for(const k of [...offline,...online].filter(k=>k in info.options)){
  const entries=Object.entries(info.options[k]),row=el('div','','task'),m=el('select',''),s=el('select','');
  m.id='m-'+k;s.id='r-'+k;m.ariaLabel=labels[k]+' Model';s.ariaLabel=labels[k]+' Engine';
  for(const title of new Set(entries.map(([,v])=>modelName(v.profile))))m.add(new Option(title,title));
  m.fill=()=>{
   s.replaceChildren();
   for(const [id,v] of entries.filter(([,v])=>modelName(v.profile)===m.value)){
    const opt=new Option(`${v.profile[4]} · ${v.device} · ${{ready:'就绪 Ready',start:'可启动 Load',missing:'离线 Offline'}[v.state]}`,id);
    opt.disabled=v.state==='missing';s.add(opt);
   }
  };
  m.fill();m.onchange=()=>{m.fill();describe()};s.onchange=describe;
  row.append(el('span',labels[k]),m,s);
  if(entries[0][1].model){
   const b=el('button','测速 / Test','run'),result=el('small','','probeResult');
   b.id='test-'+k;result.id='result-'+k;b.onclick=()=>start('probe',k);row.append(b,result);
  }else row.append(el('span','工具 / Tool'));
  $('#routes').append(row);
 }
 $('#base').onclick=()=>preset();$('#mix').onclick=()=>preset(null,true);
 $('#mix').disabled=!Object.values(info.choices).some(v=>v.includes('UHD770'));
 $('#save').onclick=()=>{localStorage.caseRoute=JSON.stringify(route());$('#restore').disabled=false;$('#save').textContent='已保存 / Saved'};
 $('#restore').disabled=!localStorage.caseRoute;
 $('#restore').onclick=()=>preset(JSON.parse(localStorage.caseRoute));
 preset(saved);
}
function indexes(items,chosen){
 const s=$('#index'),previous=chosen||s.value||'sample';
 s.replaceChildren(new Option('内置样例 / Sample','sample'),...Object.entries(items).map(([id,name])=>new Option(name,id)));
 s.value=previous;
}
function flow(list,nodes={}){
 $(list===online?'#online':'#offline').replaceChildren(...list.map(k=>{
  const n=nodes[k],state=n?.state||'waiting';
  return el('span',`${labels[k]} › ${states[state]} ${state} ${n?.ms!=null?n.ms+' ms':''}`,state);
 }));
}
function details(list,row){
 trace=row;
 $('tbody').replaceChildren(...list.map(k=>{
  const n=row?.nodes[k],[model,precision,params,size,engine,hw]=(current?.profile||info.profile)[k];
  const tr=el('tr','',n?.state);
  const rate=n?.rate==null?'N/A':`${n.rate} ${n.unit}/s\n${n.count} / ${n.ms/1000} s`;
  for(const x of [labels[k],`${model} · ${precision}\n${params} · ${size} GB`,`${engine}\n${hw}`,val(n?.ms),
   rate+(n?.usage.prompt_tokens!=null?`\n输入 ${n.usage.prompt_tokens} tokens`:'')])tr.append(el('td',x));
  return tr;
 }));
}
function busy(active){
 for(const b of document.querySelectorAll('.run,#history'))b.disabled=active;
 $('#stop').disabled=!active;$('#export').disabled=active||!current;
}
function render(job){
 current=job;
 topology(job);
 const {summary:s,rows,options:o,status}=job,build=job.kind==='build';
 const row=rows[selected]||rows.find(r=>!r.finished)||rows.at(-1),c=row?.counts||{};
 flow(offline,build||offline.includes(o.role)?row?.nodes:job.offline?.nodes);
 flow(online,build?{}:row?.nodes);
 $('#summary').textContent=`${states[status]} / ${status} · ${job.kind==='pipeline'?`整链路 ${s.wall_ms} ms · 在线`:''} ${s.seconds} s · `+(build?
  `${c.files||0} 文件 · ${c.parse||0} 页 · ${c.chunk||0} 块 · 已编码 ${c.doc||0}`:
  `预热 ${s.warmed}/${o.warm} · 完成 ${s.ok+s.failed}/${o.total} · 成功 ${s.ok} / 失败 ${s.failed} · ${val(s.rps)} req/s · P50 ${val(s.p50)} / P95 ${val(s.p95)} ms`)+
  '\n'+Object.entries(job.route).filter(([k])=>(build?offline:online).includes(k)).map(([k,d])=>`${labels[k]} ${d}`).join(' · ');
 if(job.kind==='probe'){
  const p=job.profile[o.role],desc=`${labels[o.role]} · ${modelName(p)} · ${p[4]} · ${p[5]} · ${o.spec||job.phase}`;
  const stats=`${job.route[o.role].includes(':')?'加载 Load '+val(job.setup_ms[o.role])+' ms':'常驻 / Resident'} · 预热 ${s.warmed}/1 · ${s.ok}/3 · P50 ${val(s.p50)} / P95 ${val(s.p95)} ms · ${val(s.rate)} ${s.unit}/s`+
   (s.unit==='output tokens'?` · TTFT ${val(s.ttft)} ms`:'');
  $('#summary').textContent=desc+'\n'+stats;
  if(route()[o.role]===job.route[o.role])$('#result-'+o.role).textContent=`${states[status]} · ${desc} · ${stats}`;
 }
 $('#summary').textContent+='\n'+Object.entries(job.setup_ms).filter(([k])=>k!==o.role).map(([k,t])=>`${k==='preflight'?'服务检查 Preflight':'加载 Load '+labels[k]} ${t} ms`).join(' · ');
 $('output').textContent=row?.answer||job.problem||row?.error||'';
 if(job.offline)$('#summary').textContent+=`\n建库 / Index ${val(job.offline.ms.total)} ms · ${job.offline.counts.chunk||0} chunks`;
 $('#rows').replaceChildren(...rows.map((r,i)=>{
  const b=el('button',`${r.warm?'预热':'#'}${i+1} · ${r.error||(r.ok?'成功':'运行中')} · ${val(r.ms.total)} ms`);
  b.onclick=()=>{selected=i;render(job)};return b;
 }));
 if(job.offline){
  const b=el('button','建库 / Index');b.onclick=()=>details(offline,job.offline);$('#rows').prepend(b);
 }
 if(job.kind==='probe')details(Object.keys(row?.nodes||{}),row);
 else if(job.offline&&!row)details(offline,job.offline);
 else details(build?offline:online,row);
}
async function watch(id,fresh=false){
 busy(true);selected=-1;
 try{
  let data;
  do{
   data=await post('poll',{id});render(data.job);
   if(data.job.status==='running')await new Promise(resolve=>setTimeout(resolve,350));
  }while(data.job.status==='running');
  indexes(data.indexes,fresh?data.job.created:null);
  const history=$('#history'),jobs=(await post('session')).jobs;
  history.replaceChildren(...jobs.map(j=>new Option(`${j.kind} · ${j.status} · ${j.id.slice(0,6)}`,j.id)));
  history.value=id;
 }catch(e){error(e)}finally{busy(false)}
}
function encoded(file){
 return new Promise((resolve,reject)=>{
  const reader=new FileReader();reader.onerror=()=>reject(Error('文件读取失败'));
  reader.onload=()=>resolve(reader.result.split(',')[1]);reader.readAsDataURL(file);
 });
}
async function start(kind,role){
 busy(true);$('#stop').disabled=true;$('#error').textContent='';
 try{
  const data={kind,route:route()};
  if(kind==='probe')data.role=role;
  else if(kind==='sample'){data.kind='build';data.sample=true}
  else if(kind!=='build'){
   const bench=kind==='bench',wav=$('#wav').files[0];
   Object.assign(data,{question:$('#q').value,index:$('#index').value,total:bench?+$('#total').value:1,
    parallel:bench?+$('#parallel').value:1,warm:bench?+$('#warm').value:0});
   if(wav){if(wav.size>1000000)throw Error('WAV 过大');data.wav=await encoded(wav)}
  }
  if(kind==='build'||(kind==='pipeline'&&$('#useFiles').checked)){
   if(kind==='pipeline')data.index='sample';
   const files=[...$('#files').files];
   if(!$('#auth').checked||!files.length||files.length>4||files.reduce((a,f)=>a+f.size,0)>4194304)throw Error('请确认授权、文件数和大小');
   data.authorized=true;data.files=await Promise.all(files.map(async f=>({name:f.name,data:await encoded(f)})));
  }
  const {id}=await post('start',data);await watch(id,true);
 }catch(e){error(e);busy(false)}
}
async function init(){
 $('nav').hidden=!report;busy(true);info=await post('session');token=sessionStorage.workspace=info.token;
 routes();indexes(info.indexes);flow(offline);flow(online);details(online);
 $('#pipeline').onclick=()=>start('pipeline');
 $('#refresh').onclick=async()=>{
  busy(true);$('#stop').disabled=true;$('#live').textContent='刷新 / Discovering';
  try{const saved=route();info=await post('refresh');routes(saved)}
  catch(e){error(e)}finally{busy(false)}
 };
 for(const c of [1,2,4])if(c<=info.limit)$('#parallel').add(new Option(c,c));
 $('form').onsubmit=e=>{e.preventDefault();start('ask')};
 for(const k of ['sample','bench','upload'])$('#'+k).onclick=()=>start(k==='upload'?'build':k);
 $('#history').onchange=e=>watch(e.target.value);
 $('#stop').onclick=()=>{if(current)post('stop',{id:current.id}).catch(error)};
 $('#export').onclick=()=>{
  const a=el('a','');a.download=`${current.kind}-${current.id}.json`;
  a.href=URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:'application/json'}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
 };
 if(info.jobs.length)await watch(info.jobs[0].id);else busy(false);
}
function resources({now,points}){
 const last=s=>points.findLast(p=>p.source===s&&now-p.ts<3500);
 const cpu=last('cpu'),ram=last('dram'),ctx=$('canvas').getContext('2d'),x=t=>660-(now-t)*.022;
 ctx.clearRect(0,0,660,240);
 if(!cpu){$('#cores').replaceChildren();$('#numbers').textContent='N/A · CPU 采集断流';return}
 const lines=[`${new Date(cpu.ts).toLocaleTimeString()} · CPU ${cpu.interval_ms} ms`,
  ...['P','E'].map(k=>`${k} 核 ${val(cpu[k].percent)}% · ${val(cpu[k].mhz)} MHz`),
  `内存 ${val(cpu.ram_gb)} GB · DRAM 读/写/总 GB/s\n${val(ram?.read)} / ${val(ram?.write)} / ${ram?.read!=null&&ram.write!=null?(ram.read+ram.write).toFixed(3):'N/A'}`];
 for(const [pci,name] of [['0000:00:02.0','UHD 770 · 共享'],['0000:03:00.0','Arc Pro B70']]){
  const g=points.findLast(p=>p.pci===pci&&now-p.ts<3500);
  lines.push(`\n${name} · ${g&&!g.error?val(g.interval_ms)+' ms':'N/A 断流'}`,
   `${val(g?.percent)}% · ${val(g?.mhz)} MHz · ${val(g?.gb)} GB`,
   `读/写 ${val(g?.read)} / ${val(g?.write)} GB/s`,
   `PCIe RX/TX ${val(g?.rx)} / ${val(g?.tx)} GB/s`);
 }
 $('#numbers').textContent=lines.join('\n');
 $('#cores').replaceChildren(...cpu.cores.map(c=>el('div',`${c.kind}[${c.ids}] ${val(c.percent)}% · ${val(c.mhz)}`)));
 for(const p of points){
  const dot=(v,color)=>{if(v!=null){ctx.fillStyle=color;ctx.fillRect(x(p.ts),232-1.98*v,5,5)}};
  if(p.source==='cpu'){dot(p.P.percent,'#53e2af');dot(p.E.percent,'#6aafff')}
  if(p.pci==='0000:00:02.0')dot(p.percent,'#ffce57');
  if(p.pci==='0000:03:00.0')dot(p.percent,'#fa8cb7');
 }
 if(trace){
  const stages=keys.filter(k=>k in trace.ts&&!['ttft','det','rec'].includes(k));
  $('canvas').title=stages.map(k=>`${labels[k]} ${val(trace.ms[k])} ms`).join(' · ');
  stages.forEach((k,i)=>{ctx.fillStyle=`hsl(${47*i} 70% 65%)`;ctx.fillRect(x(trace.ts[k]),4,Math.max(2,(trace.ms[k]??now-trace.ts[k])*.022),19)});
 }
}
async function refresh(){
 try{const r=await fetch('/samples',{signal:AbortSignal.timeout(3500)});if(!r.ok)throw Error();resources(await r.json())}
 catch{resources({now:Date.now(),points:[]})}
 finally{setTimeout(refresh,1000)}
}
if(samples){$('aside').hidden=false;refresh()}
init().catch(error);
