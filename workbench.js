'use strict';
const $=s=>document.querySelector(s);
const labels={asr:'语音 ASR',plan:'日期解析 Plan',calendar:'日程查询 Calendar',terms:'检索词 Terms',
 query_embedding:'向量编码 Query embedding',recall:'召回 Recall',rerank:'重排 Rerank',answer:'回答与引用 Answer',ttft:'↳ 回答首字 TTFT',
 parse:'文件解析 Parse',ocr:'图文识别 OCR',det:'↳ 检测 Detection',rec:'↳ 识别 Recognition',chunk:'分块 Chunk',
 doc:'文档编码 Doc embedding',index:'向量索引 Index',save:'持久化 Persist'};
const states={waiting:'等待',running:'运行',done:'完成',skipped:'跳过',failed:'失败',stopped:'已停止',reuse:'复用'};
const keys=Object.keys(labels),online=keys.slice(0,9),offline=keys.slice(9);
const ocrRoles=['det','rec'],offlineSteps=offline.filter(k=>!ocrRoles.includes(k));
const stageKey=k=>ocrRoles.includes(k)?'ocr':k;
const val=x=>x??'N/A',error=e=>{
 const target=$('#editor').open?$('#nodeError'):$('#error');
 target.textContent=e.message;target.scrollIntoView({block:'nearest'});
};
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
let draftRoute={},panelKey=null,working=false;
const route=()=>({...draftRoute});
const peripheral=['det','rec','doc','asr','query_embedding','rerank'];
const isModel=k=>Object.values(info.options[k]||{}).some(v=>v.model);
const defaults=uhd=>Object.fromEntries(Object.entries(info.choices).map(([k,v])=>
 [k,uhd&&peripheral.includes(k)?'UHD770':v[0]]));
const available=r=>Object.keys(info.options).every(k=>['ready','start'].includes(info.options[k][r[k]]?.state));
function presetStatus(r){
 const same=p=>Object.keys(p).every(k=>r[k]===p[k]);
 const cpu=same(defaults(false)),uhd=same(defaults(true));
 $('#base').setAttribute('aria-pressed',cpu);
 $('#mix').setAttribute('aria-pressed',uhd);
 $('#variant').textContent=cpu||uhd?'':'自定义 / Custom';
 $('#base').disabled=working||!available(defaults(false));
 $('#mix').disabled=working||!available(defaults(true));
 $('#save').disabled=working||!!current;
 $('#restore').disabled=working||!localStorage.caseRoute;
}
function visibleProfile(){
 if(current)return current.profile;
 const profile={...info.profile};
 for(const [key,id] of Object.entries(route()))profile[key]=info.options[key][id]?.profile||[...info.profile[key].slice(0,4),'未就绪 / Offline','N/A'];
 profile.ttft=profile.answer;
 return profile;
}
const modelName=p=>p.slice(0,2).join(' · ');
function topology(job){
 const draft=route(),frozen=job?.route||draft,active=new Set();
 if(job?.status==='running'){
  for(const r of [job.offline,...job.rows])if(r)for(const [k,n] of Object.entries(r.nodes))if(n.state==='running')active.add(k);
  if(job.phase.startsWith('加载'))active.add(job.phase.split(' · ')[1]);
 }
 const dirty=Object.keys(draft).some(k=>draft[k]!==frozen[k]);
 presetStatus(frozen);
 $('#flowMode').textContent=job?`${job.status==='running'?'运行中 · 冻结配置 / Frozen':'历史结果 / History'} · ${job.id.slice(0,6)}${dirty?' · 草稿不同 / Draft differs':''}`:'编排草稿 / Draft';
 $('#draft').hidden=!job||job.status==='running';
 $('#copy').hidden=$('#draft').hidden;
 $('#live').textContent=job?`${states[job.status]} / ${job.status} · ${job.phase} ${dirty?'· 新配置待应用 / Pending':''}`:'待应用 / Pending';
 $('#topology').replaceChildren(...Object.entries({CPU:'CPU · i7-13700',UHD770:'iGPU · UHD 770',B70:'dGPU · Arc Pro B70'}).map(([device,name])=>{
  const box=el('div','','chip'),groups=new Map();box.append(el('h3',name));
  for(const [k,id] of Object.entries(frozen)){
   const choice=info.options[k][id],p=job?job.profile[k]:choice?.profile;
   if(!p)continue;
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
 $('#save').textContent='保存 / Save';
 if(current?.status==='running'){topology(current);return}
 $('#runPanel').hidden=true;
 $('#summary').textContent='';$('#rows').replaceChildren();$('output').textContent='';
 current=null;$('#export').disabled=true;$('#history').selectedIndex=-1;
 flow(online);flow(offline);details(online);topology(null);
}
function preset(saved,hybrid=false){
 const next=saved||defaults(hybrid);
 if(!available(next)){error(Error('配置不可用，请刷新模型 / Unavailable'));return false}
 draftRoute=Object.fromEntries(Object.keys(info.options).map(k=>[k,next[k]]));
 describe();
 return true;
}
function routes(saved){
 $('#inventory').replaceChildren(...Object.entries(info.inventory).map(([name,state])=>el('div',`${name} · ${state}`)));
 $('#preset').textContent=`模型清单 / Inventory · ${Object.keys(info.inventory).length} · 展开查看状态与原因`;
 $('#policy').textContent=mode==='external'?'预设：外围模型 OVMS · 规划 / 检索词 / 回答共用 B70 大模型 · 工具 CPU':
  '规则规划与回答 / Rules · 工具 CPU';
 $('#base').onclick=()=>preset();$('#mix').onclick=()=>preset(null,true);
 $('#save').onclick=()=>{localStorage.caseRoute=JSON.stringify(route());$('#restore').disabled=false;$('#save').textContent='已保存 / Saved'};
 $('#restore').onclick=()=>preset(JSON.parse(localStorage.caseRoute));
 draftRoute=saved||defaults(false);
 describe();
 if(!available(draftRoute))error(Error('部分节点未就绪，请重新选择 / Check model availability'));
}
const tools={
 parse:'读取 UTF-8 文本与 PDF 文本层。无文本页转 OCR。',
 chunk:'按段切分，每块最多 400 字，相邻长块重叠 40 字。',index:'在 CPU 上构建归一化向量索引。',
 save:'在当前会话隔离目录写入索引和元数据。',calendar:'按规划日期执行一次只读日程查询。',
 recall:'从当前索引召回至多 10 个候选。'
};
function panel(){
 const k=panelKey,p=visibleProfile()[k],model=isModel(k);
 $('#editorTitle').textContent=labels[stageKey(k)];
 $('#ocrRoles').hidden=!ocrRoles.includes(k);
 for(const b of document.querySelectorAll('#ocrRoles button'))b.setAttribute('aria-pressed',b.dataset.role===k);
 $('#editorInfo').textContent=`${p[0]} · ${p[1]}\n${p[4]} · ${p[5]}\n`+
  (model?`参数 ${p[2]} · ${p[3]} GB`:`固定工具 / Fixed · ${tools[k]||'规则处理'}`);
 $('#nodeSettings').hidden=!model||!!current||working;
 $('#panelCopy').hidden=!current||working;
 $('#panelStop').hidden=current?.status!=='running';
 $('#nodeResult').textContent='';
 if(current){
  const row=current.offline&&offline.includes(k)?current.offline:displayRow(current);
  const n=row?.nodes[k];
  $('#nodeResult').textContent=current.kind==='probe'&&current.options.role===k?
   `${states[current.status]} · ${current.phase}\n${$('#summary').textContent}\n${current.problem||row?.error||''}`:
   `只读 / Read only · ${states[current.status]}\n${n?states[n.state]+(n.ms==null?'':` · ${n.ms} ms`):current.reused||current.kind==='probe'?'未执行':current.phase}`;
  if(ocrRoles.includes(k)&&n?.state==='failed')$('#nodeResult').textContent+='\n'+(row.error||current.problem||'');
 }
}
function openNode(k){
 if(k==='ocr'){
  const nodes=current?.offline?.nodes||displayRow(current)?.nodes;
  k=ocrRoles.find(r=>r===current?.options.role||['running','failed'].includes(nodes?.[r]?.state))||'det';
 }
 panelKey=k;
 const editor=$('#editor'),m=$('#model'),s=$('#engine');
 $('#nodeError').textContent='';
 if(!current&&isModel(k)){
  const entries=Object.entries(info.options[k]);
  m.replaceChildren(...Array.from(new Set(entries.map(([,v])=>modelName(v.profile))),name=>new Option(name,name)));
  const fill=()=>{
   s.replaceChildren();
   for(const [id,v] of entries.filter(([,v])=>modelName(v.profile)===m.value)){
    const opt=new Option(`${v.profile[4]} · ${v.device==='UHD770'?'iGPU UHD 770':v.device} · ${{ready:'就绪',start:'可启动',missing:'未部署'}[v.state]}`,id);
    opt.disabled=v.state==='missing';s.add(opt);
   }
  };
  const apply=()=>{
   if(!s.value||s.selectedOptions[0].disabled){
    $('#nodeError').textContent='该组合不可用 / Unavailable';
    $('#quick').disabled=$('#minute').disabled=true;return;
   }
   draftRoute[k]=s.value;
   $('#nodeError').textContent='';
   $('#quick').disabled=$('#minute').disabled=working;
   describe();panel();
  };
  m.value=modelName(visibleProfile()[k]);fill();s.value=draftRoute[k];
  $('#quick').disabled=$('#minute').disabled=working||!s.value||s.selectedOptions[0].disabled;
  m.onchange=()=>{
   const device=info.options[k][s.value]?.device;fill();
   const same=[...s.options].find(o=>!o.disabled&&info.options[k][o.value].device===device);
   if(same)s.value=same.value;
   apply();
  };
  s.onchange=apply;
  $('#constraint').textContent=['doc','query_embedding'].includes(k)?'文档与查询模型、精度须一致。':
   entries.length===1?'仅此部署可用 / Single backend':'选择立即写入草稿 / Applied to draft';
 }
 panel();
 if(!editor.open)editor.showModal();
}
function setupEditor(){
 const editor=$('#editor');
 $('#closeEditor').onclick=()=>editor.close();
 editor.onclose=()=>{document.querySelector(`[data-stage="${stageKey(panelKey)}"]`)?.focus({preventScroll:true});panelKey=null};
 for(const b of document.querySelectorAll('#ocrRoles button'))b.onclick=()=>openNode(b.dataset.role);
 $('#copy').onclick=()=>preset(current.route);
 $('#panelCopy').onclick=()=>{if(preset(current.route))openNode(panelKey)};
 $('#quick').onclick=()=>start('probe',panelKey);
 $('#minute').onclick=()=>start('probe',panelKey,true);
 $('#panelStop').onclick=()=>$('#stop').click();
}
function indexes(items,chosen){
 const s=$('#index'),previous=chosen||s.value||'sample';
 s.replaceChildren(new Option('内置样例 / Sample','sample'),...Object.entries(items).map(([id,name])=>new Option(name,id)));
 s.value=previous;
}
const displayRow=job=>job?.rows[selected]||job?.rows.find(r=>!r.finished)||job?.rows.at(-1);
function ocrNode(nodes,probe){
 // OCR already includes both HTTP timers. A standalone probe has no parent span.
 if(probe)return nodes[probe]||{state:current.status};
 const parent=nodes.ocr;
 for(const state of ['failed','running']){
  if(ocrRoles.some(k=>nodes[k]?.state===state))return {...parent,state};
 }
 return parent;
}
function stageMeta(k,profile,nodes,reuse,probe){
 const meta=el('div','','stageMeta');
 for(const key of k==='ocr'?ocrRoles:[k]){
  const [name,precision,,,engine,hardware]=profile[key];
  const device={'Intel Core i7-13700 CPU':'CPU','Intel UHD 770':'iGPU UHD 770','Intel Arc Pro B70':'B70'}[hardware]||hardware;
  const runtime=engine.replace(/ \d+\.\d+\.\d+(\.\d+)?$/,'');
  if(k==='ocr'){
   const n=nodes[key],state=reuse?'skipped':n?.state||(probe===key?current.status:null);
   const part=el('div',`${key==='det'?'检测':'识别'} · ${name}`,'ocrPart');
   part.append(el('br',''),`${precision} · ${runtime} · `,el('b',device));
   if(state){
    part.dataset.state=state;
    part.append(el('br',''),states[state]+(n?.ms!=null?` · ${+n.ms.toFixed(2)} ms`:''));
   }
   meta.append(part);
  }else{
   meta.append(el('span',name));
   if(precision!=='—')meta.append(el('span',precision));
   meta.append(el('span',runtime),el('b',device));
  }
 }
 return meta;
}
function flow(list,nodes={},reuse=false){
 const net=list===online,steps=net?online.slice(0,-1):offlineSteps;
 const probe=current?.kind==='probe'&&ocrRoles.includes(current.options.role)?current.options.role:null;
 const profile=visibleProfile();
 const titles=net?['文本 / 语音|Text / ASR','日期规划|Plan','日程工具|Calendar','检索词|Terms','查询向量|Embedding','召回|Recall','重排|Rerank','回答引用|Answer']:
  ['文档解析|Parse','图文识别|OCR','切块|Chunk','文档向量|Embedding','索引|FAISS','持久化|Persist'];
 let done=0,skip=0;
 const cards=steps.map((k,i)=>{
  const n=k==='ocr'?ocrNode(nodes,probe):nodes[k];
  const state=reuse?(k==='index'?'reuse':'skipped'):n?.state||'waiting';
  const node=el('article','',state),[cn,en]=titles[i].split('|');
  node.style.setProperty('--reverse',steps.length-i);
  const text=k==='asr'&&state==='skipped'&&nodes.plan&&nodes.plan.ts;
  if(state==='done'||text)done++;
  else if(state==='skipped')skip++;
  node.dataset.stage=k;
  node.tabIndex=0;node.setAttribute('role','button');node.setAttribute('aria-haspopup','dialog');
  node.onclick=()=>openNode(k);
  node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();openNode(k)}};
  const single=k==='ocr'&&probe;
  const caption=single?`${probe} 单测 · ${states[state]}`:text?'文本 · Text':`${states[state]} ${state}`;
  node.append(el('strong',cn),el('small',en),stageMeta(k,profile,nodes,reuse,probe),el('em',caption));
  if(!single&&!reuse&&n?.ms!=null)node.lastChild.append(el('br',''),`${+n.ms.toFixed(2)} ms`);
  const editable=k==='ocr'?ocrRoles.some(isModel):isModel(k);
  node.append(el('span',!editable?'ⓘ 说明':current?'查看 / View':'✎ 配置','nodeAction'));
  if(i<steps.length-1){
   const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
   svg.setAttribute('viewBox','0 0 20 12');svg.setAttribute('aria-hidden','true');
   const path=document.createElementNS(svg.namespaceURI,'path');
   path.setAttribute('d','M0 6H18 M12 1L18 6L12 11');path.setAttribute('fill','none');
   path.setAttribute('stroke','currentColor');path.setAttribute('stroke-width','1.7');svg.append(path);node.append(svg);
  }
  return node;
 });
 const root=$(net?'#online':'#offline'),focused=document.activeElement.dataset.stage;
 root.replaceChildren(...cards);
 if(focused)root.querySelector(`[data-stage="${focused}"]`)?.focus({preventScroll:true});
 $(net?'#onProgress':'#offProgress').textContent=reuse?'复用索引 / Reused':!net&&probe?`${labels[probe]} · 单模型测试`:`${done} 完成 · ${skip} 跳过 / ${steps.length}`+
  (net&&nodes.ttft?.ms!=null?` · TTFT ${nodes.ttft.ms} ms`:'');
}
function details(list,row){
 trace=row;
 const profile=visibleProfile();
 $('tbody').replaceChildren(...list.map(k=>{
  const n=k==='ocr'?ocrNode(row?.nodes||{}):row?.nodes[k],[model,precision,params,size,engine,hw]=profile[k];
  const tr=el('tr','',n?.state);
  const rate=n?.rate==null?'N/A':`${n.rate} ${n.unit}/s\n${n.count} / ${n.ms/1000} s`;
  const backend=k==='ocr'?'OpenCV 预处理 · CPU\n推理见检测与识别':`${engine}\n${hw}`;
  for(const x of [labels[k],`${model} · ${precision}\n${params} · ${size} GB`,backend,val(n?.ms),
   rate+(n?.usage.prompt_tokens!=null?`\n输入 ${n.usage.prompt_tokens} tokens`:'')])tr.append(el('td',x));
  return tr;
 }));
}
function busy(active){
 working=active;
 for(const b of document.querySelectorAll('.run,#history'))b.disabled=active;
 $('#stop').disabled=!active;$('#export').disabled=active||!current;
 if(info){presetStatus(current?.route||draftRoute);if(panelKey)panel()}
}
function render(job){
 current=job;
 topology(job);
 const {summary:s,rows,options:o,status}=job,build=job.kind==='build';
 const row=displayRow(job),c=row?.counts||{};
 flow(offline,build||offline.includes(o.role)?row?.nodes:job.offline?.nodes,job.reused);
 flow(online,build?{}:row?.nodes);
 $('#runPanel').hidden=!o.mode;
 $('#summary').textContent=`${states[status]} / ${status} · ${job.kind==='pipeline'?`整链路 ${s.wall_ms} ms · 在线`:''} ${s.seconds} s · `+(build?
  `${c.files||0} 文件 · ${c.parse||0} 页 · ${c.chunk||0} 块 · 已编码 ${c.doc||0}`:
  `预热 ${s.warmed}/${o.warm} · 完成 ${s.ok+s.failed}/${o.total} · 成功 ${s.ok} / 失败 ${s.failed} · ${val(s.rps)} req/s · P50 ${val(s.p50)} / P95 ${val(s.p95)} ms`)+
  '\n'+Object.entries(job.route).filter(([k])=>(build?offline:online).includes(k)).map(([k,d])=>`${labels[k]} ${d}`).join(' · ');
 if(job.kind==='probe'){
  const p=job.profile[o.role],desc=`${labels[o.role]} · ${modelName(p)} · ${p[4]} · ${p[5]} · ${o.spec||job.phase}`;
  const stats=`${job.route[o.role].includes(':')?'加载 Load '+val(job.setup_ms[o.role])+' ms':'常驻 / Resident'} · 预热 ${s.warmed}/1 (${val(s.warm_ms)} ms) · ${o.mode?`${o.mode} ×${o.parallel} · ${s.seconds} s · 在途 ${s.inflight} · 成功 ${s.ok} / 失败 ${s.failed} · ${val(s.rps)} req/s`:`${s.ok}/3`} · P50 ${val(s.p50)} / P95 ${val(s.p95)} ms · ${val(s.rate)} ${s.unit}/s`+
   (s.unit==='output tokens'?` · TTFT ${val(s.ttft)} ms`:'');
  $('#summary').textContent=desc+'\n'+stats;
  if(o.mode){
   $('#minuteStats').textContent=`${desc}\n${stats} · 尾时 ${s.tail_s} s`;
   $('progress').value=Math.min(60,s.seconds);
  }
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
 if(panelKey)panel();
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
async function start(kind,role,timed=false){
 if(current&&Object.keys(current.route).some(k=>current.route[k]!==draftRoute[k])){
  error(Error('请先返回草稿或复制历史配置 / Select a draft first'));return;
 }
 busy(true);$('#stop').disabled=true;$('#error').textContent='';
 $('#nodeError').textContent='';
 try{
  const data={kind,route:route()};
  if(timed){
   data.mode=$('#metric').value;
   data.parallel=data.mode==='latency'?1:+$('#workers').value;
   if(data.parallel>1&&data.route[role].includes(':'))throw Error('原生 GenAI 仅支持并发 1 / Native ×1');
  }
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
  const {id}=await post('start',data);
  if(kind==='build')$('#overview').scrollIntoView();
  await watch(id,true);
 }catch(e){busy(false);error(e)}
}
async function init(){
 $('nav').hidden=!report;busy(true);info=await post('session');token=sessionStorage.workspace=info.token;
 setupEditor();routes();indexes(info.indexes);
 $('#draft').onclick=describe;
 $('#pipeline').onclick=()=>start('pipeline');
 $('#refresh').onclick=async()=>{
  busy(true);$('#stop').disabled=true;$('#live').textContent='刷新 / Discovering';
  try{const saved=route();info=await post('refresh');routes(saved)}
  catch(e){error(e)}finally{busy(false)}
 };
 for(const c of [1,2,4])if(c<=info.limit)$('#parallel').add(new Option(c,c));
 for(let n=1;n<=info.limit;n++)$('#workers').add(new Option(n,n));
 $('#metric').onchange=()=>{
  const single=$('#metric').value==='latency';
  $('#workers').disabled=single;$('#workers').value=single?1:Math.min(2,info.limit);
 };
 $('form').onsubmit=e=>{e.preventDefault();start('ask')};
 for(const k of ['sample','bench','upload'])$('#'+k).onclick=()=>start(k==='upload'?'build':k);
 $('#history').onchange=e=>watch(e.target.value);
 $('#stop').onclick=()=>{if(current)post('stop',{id:current.id}).catch(error)};
 $('#export').onclick=async()=>{
  try{
   const {job}=await post('export',{id:current.id});
   const a=el('a','');a.download=`${job.kind}-${job.id}.json`;
   a.href=URL.createObjectURL(new Blob([JSON.stringify(job)],{type:'application/json'}));
   a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  }catch(e){error(e)}
 };
 if(info.jobs.length)await watch(info.jobs[0].id);else busy(false);
}
const fmt=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'N/A';
const clock=t=>new Date(t).toLocaleTimeString('en-GB',{hour12:false});
let cursor=null,windowData;
const charts=[
 ['CPU · P','#58f4c1',[],p=>p.source==='cpu',p=>p.P.percent],
 ['CPU · E','#83baff',[6,3],p=>p.source==='cpu',p=>p.E.percent],
 ['UHD 770','#ffd060',[],p=>p.pci==='0000:00:02.0',p=>p.percent],
 ['B70','#ff96d2',[10,3],p=>p.pci==='0000:03:00.0',p=>p.percent]
].map(([name,color,dash,filter,value],i)=>{
 const fig=el('figure',''),caption=el('figcaption',''),legend=el('span',name),reading=el('strong',''),canvas=el('canvas','');
 caption.append(legend);
 reading.style.color=color;caption.append(reading);fig.append(caption,canvas);$('#plots').append(fig);
 canvas.ariaLabel=name+' utilization %';
 return {name,color,dash,filter,value,canvas,reading,legend,group:['P','E'][i],gap:i<2?500:2200};
});
function surface(canvas,now){
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
 canvas.width=w*dpr;canvas.height=h*dpr;
 const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
 const x=t=>29+(w-34)*(1+(t-now)/30000);
 if(cursor!=null){ctx.fillStyle='#ffffff80';ctx.fillRect(x(cursor),0,1,h)}
 return {ctx,x,w,h};
}
function plots(){
 const {now,points}=windowData;
 const target=cursor??now;
 for(const {canvas,color,dash,value,filter,reading,gap,legend,name,group} of charts){
  const {ctx,x,w}=surface(canvas,now),rows=points.filter(filter);
  const max=group?rows.at(-1)?.[group].capacity:100;
  legend.textContent=group?`${name} Σ · ${max?'0–'+max+'%':'N/A'}`:name+' · 0–100%';
  if(!max){reading.textContent=rows.length?'N/A':'断流';continue}
  ctx.font='10px system-ui';ctx.fillStyle='#c1d7e9';
  for(const v of [0,max/2,max]){
   const y=49-42*v/max;
   ctx.fillText(v,1,y+3);ctx.fillRect(29,y,w-34,.25);
  }
  ctx.fillText('−30s',29,66);ctx.fillText('−15s',x(now-15000)-10,66);ctx.fillText('0s',w-16,66);
  ctx.strokeStyle=color;ctx.lineWidth=2.3;ctx.setLineDash(dash);ctx.beginPath();
  let prev,near;
  for(const p of rows){
   if(!near||Math.abs(p.ts-target)<Math.abs(near.ts-target))near=p;
   if(value(p)==null||(group&&p[group].capacity!==max)){prev=null;continue}
   const px=x(p.ts),y=49-42*value(p)/max;
   if(!prev||p.ts-prev.ts>gap)ctx.moveTo(px,y);else ctx.lineTo(px,y);
   prev=p;
  }
  ctx.stroke();
  reading.textContent=!near||Math.abs(target-near.ts)>gap?'断流':value(near)==null?'N/A':fmt(value(near))+'%';
  if(group&&near&&near[group].capacity!==max)reading.textContent='N/A';
 }
 const {ctx,x}=surface($('#band'),now),active=[];
 const traces=[...new Set([current?.offline,trace].filter(Boolean))];
 for(const t of traces){
  keys.filter(k=>k in t.ts&&!['ttft','det','rec'].includes(k)).forEach((k,i)=>{
   const begin=t.ts[k],end=t.ms[k]!=null?begin+t.ms[k]:now;
   if(begin<=target&&target<=end)active.push(labels[k]);
   if(end<now-30000)return;
   ctx.fillStyle=`hsl(${47*i} 70% 65%)`;ctx.fillRect(Math.max(29,x(begin)),4,Math.max(1,x(end)-Math.max(29,x(begin))),12);
  });
 }
 $('#cursor').textContent=`${clock(target)} · ${active.join(' / ')||'阶段轨 / Hover to inspect'}`;
}
for(const canvas of [...charts.map(c=>c.canvas),$('#band')]){
 canvas.onpointermove=e=>{
  if(!windowData)return;
  cursor=windowData.now-30000*Math.min(1,Math.max(0,(canvas.clientWidth-5-e.offsetX)/(canvas.clientWidth-34)));
  plots();
 };
 canvas.onpointerleave=()=>{cursor=null;if(windowData)plots()};
}
function resources({now,points}){
 windowData={now,points};if(cursor<now-30000)cursor=null;
 const last=filter=>points.findLast(p=>filter(p)&&now-p.ts<3500);
 const [cpu,,u,b]=charts.map(c=>last(c.filter)),ram=last(p=>p.source==='dram');
 $('#totals').textContent=['P','E'].map(k=>`${k} Σ ${fmt(cpu?.[k].percent)}% / ${val(cpu?.[k].capacity)}%`).join(' · ');
 $('#sampleClock').textContent=cpu?`更新 ${clock(cpu.ts)} · 原始采样 / Live`:'CPU 断流 · No signal';
 $('#memory').replaceChildren(...[['内存 RAM',cpu?.ram_gb],['UHD 共享',u?.gb],['B70 VRAM',b?.gb]].map(([name,n])=>{
  const tile=el('div',name);tile.append(el('strong',fmt(n)+' GB'));return tile;
 }));
 $('#freq').textContent=[['P 核',cpu?.P,cpu],['E 核',cpu?.E,cpu],['UHD 770',u,u],['B70',b,b]]
  .map(([name,d,p])=>`${name}　${fmt(d?.mhz,0)} MHz · ${fmt(p?.interval_ms,0)} ms`).join('\n');
 const total=ram?.read!=null&&ram.write!=null?ram.read+ram.write:null;
 $('#numbers').textContent=[`DRAM 总计 ${fmt(total,2)} GB/s`,...[['DRAM',ram],['UHD',u],['B70',b]].map(([name,p])=>
  `${name} 读 / 写　${fmt(p?.read,2)} / ${fmt(p?.write,2)}`+(name==='DRAM'?'':`\nPCIe RX / TX　${fmt(p?.rx,2)} / ${fmt(p?.tx,2)}`))].join('\n');
 $('#cores').replaceChildren(...(cpu?.cores||[]).map(c=>el('div',`${c.kind}[${c.ids}] ${fmt(c.percent)}% · ${fmt(c.mhz,0)}`)));
 plots();
}
async function refresh(){
 try{const r=await fetch('/samples',{signal:AbortSignal.timeout(3500)});if(!r.ok)throw Error();resources(await r.json())}
 catch{resources({now:Date.now(),points:[]})}
 finally{setTimeout(refresh,1000)}
}
if(samples){$('aside').hidden=false;refresh()}
init().catch(error);
