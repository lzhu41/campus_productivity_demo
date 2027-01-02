'use strict';
const $=s=>document.querySelector(s);
const labels={asr:'语音 ASR',plan:'日期解析 Plan',calendar:'日程查询 Calendar',terms:'检索词 Terms',
 query_embedding:'查询向量 Query embedding',recall:'召回 Recall',rerank:'重排 Rerank',answer:'回答与引用 Answer',ttft:'↳ 回答首字 TTFT',
 parse:'文件解析 Parse',ocr:'图文识别 OCR',det:'↳ 文字检测 Detection',rec:'↳ 文字识别 Recognition',chunk:'分块 Chunk',
 doc:'文本向量 Doc embedding',index:'向量索引 Index',save:'持久化 Persist'};
const states={waiting:'等待',running:'运行',done:'完成',skipped:'跳过',failed:'失败',stopped:'已停止',reuse:'复用'};
const keys=Object.keys(labels),online=keys.slice(0,9),offline=keys.slice(9);
// "UHD770" is the service key of the integrated GPU on every platform; people read the model this machine has.
// Service names that start with the key read "iGPU/…".
const deviceName=d=>d==='UHD770'?'iGPU '+site.igpu:d?.replace(/^UHD770\//,'iGPU/');
const ocrRoles=['det','rec'],offlineSteps=offline.filter(k=>!ocrRoles.includes(k));
const stageKey=k=>ocrRoles.includes(k)?'ocr':k;
// Stand-alone services: added after the stage lists so they never appear in the flow.
Object.assign(labels,{vllm_embedding:'向量编码 Embedding',vllm_rerank:labels.rerank,siglip:'图文编码 SigLIP',siglip_int8:'图文编码 SigLIP',whisper:labels.asr,vl_embedding:'多模态向量 VL-Embedding',vl_rerank:'多模态重排 VL-Reranker',vllm_vl_embedding:'多模态向量 VL-Embedding',vllm_vl_rerank:'多模态重排 VL-Reranker',ocr_std:'OCR 服务（官方整条） OCR pipeline',ocr_own:'OCR 服务（本项目整条） OCR pipeline',ocr_vl:'PaddleOCR-VL 版面与流程服务 OCR pipeline',ocr_vlov:'PaddleOCR-VL OpenVINO 优化流程 OCR pipeline',vllm_ocrvl:'PaddleOCR-VL 识别模型 OCR VLM',ocrvl_ov:'PaddleOCR-VL 识别模型（OpenVINO） OCR VLM',std_doc_ori:'文档方向分类 Doc orientation',std_unwarp:'扭曲矫正 Unwarping',std_det:'文字检测（官方）',std_line_ori:'行方向分类 Line orientation',std_rec:'文字识别（官方）'});
const site=(()=>{
 const base={name:'P1',cpu:'Intel Core i7-13700',cpu_short:'i7-13700',igpu:'UHD 770',third:'B70',dgpu:'Arc Pro B70',llm_remote:false,llm_local:false,llm_none:false,llm_variant:null,hub_port:null};
 try{return {...base,...JSON.parse($('#site').textContent)}}catch{return base}
})();
// Every displayed number: below 1 two decimals, one integer digit one decimal, else none; thousands separated.
const num=v=>{
 const a=Math.abs(v),digits=a>0&&a<.995?2:a<9.95?1:0;
 return v.toLocaleString('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
};
// Exact counts stay whole numbers.
const count=v=>typeof v==='number'?v.toLocaleString('en-US'):v;
const val=x=>typeof x==='number'?num(x):x??'N/A',error=e=>{
 const target=$('#editor').open?$('#nodeError'):$('#error');
 target.textContent=e.message;unfold(target);target.scrollIntoView({block:'nearest'});
};
let token=sessionStorage.workspace||'',info,current,trace,selected=-1;
function el(tag,text,cls=''){
 const node=document.createElement(tag);node.textContent=text;node.className=cls;return node;
}
async function post(path,data={}){
 const r=await fetch('/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Workspace':token,'X-Campus-UI':'1'},body:JSON.stringify(data)});
 const body=await r.text(),result=body?JSON.parse(body):{};
 if(!r.ok)throw Error(result.error||`请求失败 / HTTP ${r.status}`);
 return result;
}
let paused=false;
// Someone else may pause or resume this machine; every page follows.
function setPaused(value){
 $('#autoRefresh').checked=!value;
 if(value)$('#sampleClock').textContent='采集已暂停（对所有访问者）/ Paused';
 if(value===paused)return;
 paused=value;serviceView();if(!value)refreshServices();
}
let draftRoute={},panelKey=null,working=false;
// What library.js knows about a build: the stages at work and broken, and the picture model
// of a multimodal pipeline (undefined when the pipeline has no picture stage).
const buildState={active:[],errors:[],image:undefined,vl:undefined,pdf:undefined,chunk:undefined,cut:undefined,impl:undefined,plain:false,need:'',has:[],std:{},deploy:undefined,service:undefined,running:false};
const lampNames={green:'运行中',yellow:'待命',grey:'未启动',loading:'加载中',red:'错误'};
const steps={offline:{},online:{}};
let services=[],serviceTime=null,operator=false,fresh=false,endpointId,revision=0,jobs=[];
const llm=['plan','terms','answer'];
const messages=new Map(),badMessages=new Set(),probeResults=new Map(),serviceRows=new Map();
let retained=null;
const pending='操作进行中 / Busy',invalidDuration='请输入 1–300 整秒 / Whole seconds';
function gate(id,reason){
 const b=$('#'+id);
 b.disabled=!!reason;b.title=reason||'';
}
function text(node,value){
 if(node.textContent!==value)node.textContent=value;
}
function nodeGates(){
 if(!panelKey||current||extraRoles.includes(panelKey))return;
 const reason=working?pending:!readyStep(panelKey)?'请在 01 启动所需服务 / Start the service in 01':'';
 const duration=$('#duration').validity.valid?'':invalidDuration;
 gate('quick',reason);gate('minute',reason||duration);
 text($('#nodeHint'),reason||duration||'计时测试 · 1–300 s');
}
const routeChoice=(k,s)=>s.roles.includes(k)?s.choice:null;
const endpointFor=(k,id)=>services.find(s=>routeChoice(k,s)===id);
const ready=(k,id)=>{
 const option=info.options[k]?.[id];
 return option?.model?fresh&&endpointFor(k,id)?.state==='online':option?.state==='ready';
};
const roleOf=k=>llm.includes(k)?'answer':k;
// The route the server is sent has every step. One without a model carries a valid placeholder;
// a step that needs a model and has none is stopped by the readiness checks first.
function wireRoute(){
 const base=firstRoute();
 const wire=Object.fromEntries(Object.keys(info.options).map(k=>[k,info.options[k][draftRoute[k]]?draftRoute[k]:base[k]]));
 for(const k of llm)if(k in wire&&info.options[k][wire.answer])wire[k]=wire.answer;
 return wire;
}
const route=()=>wireRoute();
// A multimodal library is searched with the multimodal models, not with the route's two.
const vlStage={query_embedding:'vllm_vl_embedding',rerank:'vllm_vl_rerank'};
const vlIndex=id=>info.index_pipelines?.[id]==='multimodal';
const multimodalNow=()=>current?['ask','bench'].includes(current.kind)&&!!current.profile?.query_embedding?.[0]?.startsWith('Qwen3-VL'):vlIndex($('#index').value);
// The service that stands in for a stage; undefined where the route decides, null where 01 picked none.
const vlService=k=>vlStage[k]&&multimodalNow()?chainService(vlStage[k].slice(5)):undefined;
// The service a step uses: OCR as 01's setup says, every other step as picked in 02.
const effective=k=>ocrRoles.includes(k)?endpointFor(k,draftRoute[k])||null:chainService(roleOf(k));
const readyStep=k=>isModel(k)?fresh&&effective(k)?.state==='online':ready(k,route()[k]);
const peripheral=['det','rec','doc','asr','query_embedding','rerank'];
const isModel=k=>Object.values(info.options[k]||{}).some(v=>v.model);
// Speech uses the INT8 service on whichever device is picked, where the platform has it.
const defaults=uhd=>Object.fromEntries(Object.entries(info.choices).map(([k,v])=>{
 const device=uhd&&peripheral.includes(k)?'UHD770':v[0],int8=`ov_whisper:${device}`;
 return [k,k==='asr'&&info.options[k][int8]?int8:device];
}));
const available=r=>Object.keys(info.options).every(k=>ready(k,r[k]));
function visibleProfile(){
 if(current)return current.profile;
 const profile={...info.profile};
 for(const [key,id] of Object.entries(route()))profile[key]=!ocrRoles.includes(key)&&isModel(key)&&!effective(key)
  ?[noModel(roleOf(key)),'—','—','N/A','未就绪 / Offline','N/A']
  :info.options[key][id]?.profile||[...info.profile[key].slice(0,4),'未就绪 / Offline','N/A'];
 for(const key of Object.keys(vlStage)){
  const s=vlService(key);
  if(s!==undefined)profile[key]=s?[s.model,s.precision,'N/A','N/A',s.framework,deviceName(s.device)]:[noModel(vlStage[key].slice(5)),'—','—','N/A','未就绪 / Offline','N/A'];
 }
 profile.ttft=profile.answer;
 return profile;
}
const modelName=p=>p.slice(0,2).join(' · ');
function flowStatus(job){
 const draft=route(),frozen=job?.route||draft;
 const dirty=Object.keys(draft).some(k=>draft[k]!==frozen[k]);
 $('#flowMode').textContent=job?`${job.status==='running'?'运行中 · 冻结配置 / Frozen':'历史结果 / History'} · ${job.id.slice(0,6)}${dirty?' · 与 02 当前选择不同 / Differs from 02':''}`:'当前配置（模型在 02 选择）/ Current';
 $('#draft').hidden=!job||job.status==='running';
 $('#resumeDraft').hidden=$('#draft').hidden;
 $('#live').textContent=job?`${states[job.status]} / ${job.status} · ${job.phase} ${dirty?'· 新配置待应用 / Pending':''}`:'待应用 / Pending';
}
function describe(){
 indexes(info.indexes);
 if(Object.keys(draftRoute).length)localStorage.chainRoute=JSON.stringify(draftRoute);
 if(current?.status==='running'){flowStatus(current);return}
 $('#runPanel').hidden=true;
 retained=null;$('#summary').textContent='';$('#rows').replaceChildren();$('#error').textContent='';
 current=null;$('#export').disabled=true;$('#history').selectedIndex=0;historyTools();
 flow(online);flow(offline);details(online);flowStatus(null);syncSteps();
}
function preset(saved){
 const picks=Object.entries(saved).filter(([k])=>info.options[k]);
 if(!picks.every(([k,v])=>info.options[k][v])){error(Error('配置不可用，请刷新模型 / Unavailable'));return false}
 draftRoute={...draftRoute,...Object.fromEntries(picks)};
 describe();
 return true;
}
const firstChoice={doc:'UHD770',query_embedding:'UHD770',det:'UHD770',rec:'UHD770'};
const firstRoute=()=>Object.fromEntries(Object.entries(defaults(false)).map(([k,v])=>
 [k,info.options[k][firstChoice[k]]?firstChoice[k]:v]));
// The models last picked in this browser.
function storedRoute(){
 try{return JSON.parse(localStorage.chainRoute)||{}}catch{return {}}
}
function routes(saved){
 $('#inventory').replaceChildren(...Object.entries(info.inventory).map(([name,state])=>el('div',`${name} · ${state}`)));
 $('#preset').textContent=`模型目录 / Inventory · ${Object.keys(info.inventory).length} · 展开查看状态与原因`;
 $('#policy').textContent=mode==='external'?'各步骤的模型在 02 链路图上选择，候选是 01 设备框里的服务；规划、检索词与回答共用一个大模型 · 工具 CPU':
  '规则规划与回答 / Rules · 工具 CPU';
 // A model step holds a pick only; OCR and fixed steps start from the default.
 const stored=storedRoute(),base=firstRoute();
 draftRoute={};
 for(const k of Object.keys(info.options)){
  const v=[saved?.[k],stored[k]].find(v=>info.options[k][v])??(ocrRoles.includes(k)||!isModel(k)?base[k]:undefined);
  if(v!==undefined)draftRoute[k]=v;
 }
 describe();
}
const tools={
 parse:'读取 UTF-8 文本与 PDF 文本层。无文本页转 OCR。',
 chunk:'按段切分，每块最多 400 字，相邻长块重叠 40 字。',index:'在 CPU 上构建归一化向量索引。',
 save:'在当前会话隔离目录写入索引和元数据。',calendar:'按规划日期执行一次只读日程查询。',
 recall:'从当前索引召回至多 10 个候选。'
};
const isPick=k=>extraRoles.includes(k)||isModel(k);
function panel(){
 const k=panelKey,extra=extraRoles.includes(k);
 $('#editorTitle').textContent=extra?stepNames[k]:labels[stageKey(k)];
 $('#ocrRoles').hidden=!ocrRoles.includes(k);
 for(const b of document.querySelectorAll('#ocrRoles button'))b.setAttribute('aria-pressed',b.dataset.role===k);
 $('#nodePick').hidden=!isPick(k);
 $('#nodeModel').disabled=!!current||working;
 $('#panelStop').hidden=current?.status!=='running';
 $('#nodeResult').textContent='';
 if(extra){
  // these have no profile in the route and are tested from 01's device boxes
  const s=chainService(k);
  $('#editorInfo').textContent=s?`${s.model} · ${s.precision}\n${s.framework} · ${deviceName(s.device)}\n服务 / Service · ${s.name} · ${serviceStates[s.state]}\n${s.url||''}`:noModel(k);
  $('#nodeSettings').hidden=true;
  if(current)$('#nodeResult').textContent=`只读 / Read only · ${states[current.status]}`;
  return;
 }
 const p=visibleProfile()[k],model=isModel(k);
 $('#editorInfo').textContent=`${p[0]} · ${p[1]}\n${p[4]} · ${p[5]}\n`+
  (model?`参数 ${p[2]} · ${p[3]} GB`:`固定工具 / Fixed · ${tools[k]||'规则处理'}`);
 if(model){
  const s=current?endpointFor(k,current.route[k]):effective(k),id=current?current.route[k]:s?.choice;
  $('#editorInfo').textContent+=`\n服务 / Service · ${s?.name||id||'不可用'}\n${s?.url||''}`;
 }
 $('#nodeSettings').hidden=!model||!!current||working;
 if(current){
  const row=current.offline&&offline.includes(k)?current.offline:displayRow(current);
  const n=row?.nodes[k];
  if(current.kind==='probe'&&current.options.role===k){
   resultCards($('#nodeResult'),current,row);return;
  }
  $('#nodeResult').textContent=`只读 / Read only · ${states[current.status]}\n${n?states[n.state]+(n.ms==null?'':` · ${num(n.ms)} ms`):current.reused||current.kind==='probe'?'未执行':current.phase}`;
  if(ocrRoles.includes(k)&&n?.state==='failed')$('#nodeResult').textContent+='\n'+(row.error||current.problem||'');
 }else nodeGates();
}
const pickPool=k=>ocrRoles.includes(k)?[]:chainPool(roleOf(k)).filter(inBoard);
const choiceSignature=k=>JSON.stringify([known(),$('#index').value,...[effective(k),...pickPool(k)].map(s=>s&&[s.id,s.state])]);
// A query must be embedded by the model and precision that embedded the library picked in 04.
function mismatched(s){
 const id=$('#index').value,profile=info.options.query_embedding?.[s.choice]?.profile;
 return !!id&&!vlIndex(id)&&!!profile&&JSON.stringify(info.index_models?.[id])!==JSON.stringify(profile.slice(0,2));
}
const describeService=s=>`${shortModel(s)} · ${shortPrecision(s)} · ${shortEngine(s)} · ${deviceName(s.device)} · ${serviceStates[s.state]}`;
function pickView(k){
 const ocr=ocrRoles.includes(k),role=roleOf(k),select=$('#nodeModel'),button=$('#toBoard'),note=$('#nodeText');
 $('#editor').dataset.choices=choiceSignature(k);
 const s=current&&!extraRoles.includes(k)?endpointFor(k,current.route[k]):effective(k);
 const pool=current?(s?[s]:[]):pickPool(k);
 const label=x=>describeService(x)+(role==='query_embedding'&&!current&&mismatched(x)?' · 与当前资料库不匹配':'')
  +(npuPictureRisk(x)?' · ⚠ 未验证':'');
 select.hidden=ocr||!pool.length;
 select.replaceChildren(...s?[]:[new Option('选择 / Pick','')],...pool.map(x=>new Option(label(x),x.id)));
 select.value=s?.id||'';
 const absent=!ocr&&!pool.length;
 text(note,ocr?(s?describeService(s):'01 未选择 / Not picked in 01'):absent?noModel(role):'');
 button.hidden=!(ocr||absent&&!current&&known());
 button.textContent=ocr?'在 01 修改 / Change in 01':'去 01 部署 / Deploy in 01';
 if(!current&&!absent&&s?.state!=='online')$('#nodeError').textContent=ocr?'所需服务未就绪，请在 01 启动 / Not ready':'所选服务未就绪，请在 01 启动或改选 / Not ready';
 $('#constraint').textContent=ocr?'在 01 OCR 配置中选择 / Picked in 01'
  :(role==='answer'?'规划、检索词与回答共用一个大模型；':'')+'候选是 01 设备框里已部署的模型，启停在 01';
}
let opener='';
function openNode(k){
 if(k==='ocr'){
  const nodes=current?.offline?.nodes||displayRow(current)?.nodes;
  k=ocrRoles.find(r=>r===current?.options.role||['running','failed'].includes(nodes?.[r]?.state))||'det';
 }
 // a multimodal library is searched with the multimodal models, so those are what is picked
 if(!current&&vlStage[k]&&multimodalNow())k=vlStage[k].slice(5);
 const editor=$('#editor');
 if(!editor.open)opener=document.activeElement?.dataset.stage||stageKey(k);
 panelKey=k;
 $('#nodeError').textContent='';
 if(isPick(k))pickView(k);
 panel();
 if(!editor.open)editor.showModal();
}
// Scrolls to where 01 deploys what this step needs.
function toBoard(role){
 const ocr=ocrRoles.includes(role),box=$(ocr?'#ocrConfig':'#serviceList');
 unfold(box);box.scrollIntoView({block:'center'});
 (ocr?$('#ocrRows select'):box.querySelector('select.svcAdd:not([hidden])'))?.focus({preventScroll:true});
}
function setupEditor(){
 const editor=$('#editor');
 $('#duration').oninput=nodeGates;
 $('#closeEditor').onclick=()=>editor.close();
 editor.onclose=()=>{document.querySelector(`[data-stage="${opener}"]`)?.focus({preventScroll:true});panelKey=null};
 for(const b of document.querySelectorAll('#ocrRoles button'))b.onclick=()=>openNode(b.dataset.role);
 $('#nodeModel').onchange=e=>{
  const role=roleOf(panelKey),s=chainPool(role).find(x=>x.id===e.target.value);
  if(!s||current)return;
  if(role==='answer')localStorage.llmPick=s.id;
  setChain(role,s);describe();serviceView();openNode(panelKey);
 };
 $('#toBoard').onclick=()=>{const k=panelKey;editor.close();toBoard(k)};
 $('#quick').onclick=()=>start('probe',panelKey);
 $('#minute').onclick=()=>start('probe',panelKey,true);
 $('#panelStop').onclick=()=>$('#stop').click();
}
function indexes(items,preferred){
 const s=$('#index'),previous=s.value;
 const profile=info.options.query_embedding?.[route().query_embedding]?.profile||info.profile.query_embedding;
 // with no query model on 01 there is nothing to compare against; the readiness check still blocks the run
 const unpicked=!chainService('query_embedding');
 const matches=Object.entries(items).filter(([id])=>unpicked||vlIndex(id)||JSON.stringify(info.index_models?.[id])===JSON.stringify(profile.slice(0,2)));
 s.replaceChildren(new Option(matches.length?'选择资料库 / Select library':'没有可用的资料库 / No match',''),...matches.map(([id,name])=>new Option(vlIndex(id)?`${name}（多模态）`:name,id)));
 s.value=matches.some(([id])=>id===preferred)?preferred:previous;
 if(s.selectedIndex<0)s.selectedIndex=0;
 $('#noIndex').hidden=!!matches.length;
 $('#noIndex').textContent=Object.keys(items).length?'索引不匹配：请在 02 改选查询向量，或重新建库 / Rebuild':'先建库 / Build a library first';
 syncSteps();
}
const serviceStates={online:'在线',stopped:'未启动',fault:'故障',loading:'加载中'};
const selectedService=()=>services.find(s=>s.id===endpointId);
const groupName=s=>s.roles.includes('doc')?'向量编码 Embedding':labels[s.roles[0]==='plan'?'answer':s.roles[0]].replace('↳ ','');
const startable=s=>s.state==='stopped';
const actionOf=s=>startable(s)?'start':'stop';
function actionBlock(s){
 if(!fresh)return '状态过期，请刷新 / Refresh';
 if(!s.managed)return s.reason||'此服务不可启停 / Not managed';
 return working||s.busy?pending:'';
}
// The files the platform offers as test input, and the one picked for each role.
let testInputs={};
const chosenInput=JSON.parse(localStorage.getItem('testInput')||'{}');
async function loadInputs(){
 try{
  const r=await fetch('/testdata',{cache:'no-store',signal:AbortSignal.timeout(9000)});if(!r.ok)throw Error();
  testInputs=(await r.json()).roles;
 }catch{testInputs={}}
 inputView();
}
function inputView(){
 const role=$('#serviceRole').value,entry=testInputs[role],select=$('#serviceInput');
 const files=entry?.files||[],key=role+'|'+files.map(f=>f.name+f.detail).join();
 if(select.dataset.shown!==key){
  select.dataset.shown=key;
  select.replaceChildren(...files.map(f=>new Option(`${f.name} · ${f.detail}`,f.name)));
  const wanted=chosenInput[role];
  select.value=files.some(f=>f.name===wanted)?wanted:entry?.default||'';
 }
 const url=select.value?`/testdata/${role}/${encodeURIComponent(select.value)}`:'';
 const sound=entry?.folder==='asr'&&!!url,audio=$('#inputAudio');
 audio.hidden=!sound;
 if(sound&&audio.getAttribute('src')!==url)audio.src=url;
 $('#inputOpen').hidden=!url;
 if(url)$('#inputOpen').href=url;
 const kind=uploadKinds[entry?.folder];
 $('#inputUpload').disabled=!kind;$('#inputFile').accept=kind?.accept||'';
 $('#inputDelete').hidden=!files.find(f=>f.name===select.value)?.uploaded;
 if($('#inputHint').dataset.folder!==entry?.folder){$('#inputHint').dataset.folder=entry?.folder||'';$('#inputHint').textContent=kind?.hint||''}
}
// What each folder takes. The browser converts to the one format the tests read.
const textKind=(hint,build)=>({accept:'.json,.txt',hint,build});
const uploadKinds={
 asr:{accept:'audio/*',hint:'任意音频，自动转 16 kHz 单声道；最长 30 秒'},
 det:{accept:'image/*',hint:'任意图片，自动转 PNG'},
 rec:{accept:'image/*',hint:'单行文字图片，自动转 PNG'},
 match:{accept:'image/*,.json',hint:'图片（文字用默认英文描述），或 JSON'},
 llm:textKind('JSON，或 TXT：首行问题，其余为资料',l=>({question:l[0],evidence:l.slice(1).join('\n')})),
 embedding:textKind('JSON，或 TXT：每行一条，最多 32 条',l=>({texts:l})),
 rerank:textKind('JSON，或 TXT：首行问题，其余每行一个候选',l=>({query:l[0],documents:l.slice(1)}))
};
function wavFile(samples,rate){
 const view=new DataView(new ArrayBuffer(44+samples.length*2));
 const tag=(at,text)=>[...text].forEach((c,i)=>view.setUint8(at+i,c.charCodeAt(0)));
 tag(0,'RIFF');view.setUint32(4,36+samples.length*2,true);tag(8,'WAVE');tag(12,'fmt ');
 view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);view.setUint32(24,rate,true);
 view.setUint32(28,rate*2,true);view.setUint16(32,2,true);view.setUint16(34,16,true);tag(36,'data');
 view.setUint32(40,samples.length*2,true);
 samples.forEach((v,i)=>view.setInt16(44+i*2,Math.round(Math.max(-1,Math.min(1,v))*32767),true));
 return new Blob([view],{type:'audio/wav'});
}
async function toWav(file){
 const context=new AudioContext();
 let sound;
 try{sound=await context.decodeAudioData(await file.arrayBuffer())}catch{throw Error('无法解码该音频 / Unreadable audio')}finally{context.close()}
 if(sound.duration>30)throw Error(`音频 ${num(sound.duration)} 秒，超过 30 秒 / Too long`);
 const offline=new OfflineAudioContext(1,Math.floor(sound.duration*16000),16000),source=offline.createBufferSource();
 source.buffer=sound;source.connect(offline.destination);source.start();
 return wavFile((await offline.startRendering()).getChannelData(0),16000);
}
async function toPng(file){
 let image;
 try{image=await createImageBitmap(file)}catch{throw Error('无法读取该图片 / Unreadable image')}
 const scale=Math.min(1,1920/Math.max(image.width,image.height)),canvas=document.createElement('canvas');
 canvas.width=Math.max(1,Math.round(image.width*scale));canvas.height=Math.max(1,Math.round(image.height*scale));
 const context=canvas.getContext('2d');context.fillStyle='#fff';context.fillRect(0,0,canvas.width,canvas.height);
 context.drawImage(image,0,0,canvas.width,canvas.height);
 return new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
}
async function converted(folder,file){
 const stem=file.name.replace(/\.[^.]*$/,'').replace(/[^\w\u4e00-\u9fff .()-]+/g,'_').replace(/^\.+/,'').slice(0,50)||'upload';
 if(folder==='asr')return [stem+'.wav',await toWav(file)];
 if(folder==='det'||folder==='rec'||folder==='match'&&!/\.json$/i.test(file.name))return [stem+'.png',await toPng(file)];
 if(/\.json$/i.test(file.name))return [stem+'.json',file];
 const lines=(await file.text()).replace(/^\uFEFF/,'').split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
 return [stem+'.json',new Blob([JSON.stringify(uploadKinds[folder].build(lines),null,1)])];
}
async function changeInput(body){
 const role=$('#serviceRole').value;
 $('#inputHint').textContent='处理中…';
 try{
  const result=await post('upload',{role,...await body(testInputs[role].folder)});
  if(result.name){chosenInput[role]=result.name;localStorage.setItem('testInput',JSON.stringify(chosenInput))}
  await loadInputs();
  $('#serviceInput').dataset.shown='';inputView();
  $('#inputHint').textContent=result.name?`已上传 ${result.name}`:`已删除 ${result.removed}`;
 }catch(e){$('#inputHint').textContent=e.message}
}
function endpointView(){
 const s=selectedService();
 $('#endpoint').hidden=!s;
 if(!s)return;
 text($('#endpointName'),deviceName(s.name));
 text($('#endpointState'),`${serviceStates[s.state]} / ${s.state}${s.warming?' · 预热中':s.warmed?' · 已预热':' · 未预热'}${s.busy?' · 占用中 / Busy':''}`);
 $('#endpointState').dataset.state=s.state;
 text($('#endpointUrl'),s.url||'暂无地址 / No URL');
 text($('#endpointInfo'),[s.node,s.model,s.precision,s.framework,deviceName(s.device),s.reason].filter(Boolean).join(' · '));
 text($('#timings'),`启动 ${val(s.start_ms)} · 加载 ${val(s.load_ms)} · 预热客户端 ${val(s.warm_ms)} / 内部 ${val(s.internal_ms)} ms`);
 text($('#endpointError'),s.error||'');
 text($('#serviceMessage'),messages.get(s.id)||'');
 $('#serviceMessage').classList.toggle('bad',badMessages.has(s.id));
 const result=$('#serviceResult'),job=probeResults.get(s.id);
 if(result.job!==job){
  result.job=job;
  if(job)resultCards(result,job,job.rows.at(-1));else result.replaceChildren();
 }
 const role=$('#serviceRole'),n=$('#serviceN');
 if(role.dataset.id!==s.id){
  role.dataset.id=s.id;
  role.replaceChildren(...s.roles.map(k=>new Option(labels[k],k)));
  if(!n.dataset.initialized){n.value=Math.min(info.limit,4);n.dataset.initialized='1'}
 }
 const locked=!fresh?'状态过期，请刷新 / Refresh':working||s.busy?pending:s.state==='loading'?'加载中 / Loading':'';
 const unavailable=locked||(s.state!=='online'?'预热与测试需在线 / Start first':'');
 const duration=$('#serviceDuration').validity.valid?'':invalidDuration;
 const blocked=actionBlock(s);
 gate('serviceStart',blocked||(s.state==='online'?'已在线 / Online':s.state==='loading'?'加载中 / Loading':''));
 gate('serviceStop',blocked||(s.state==='stopped'?'未启动 / Not started':''));
 role.disabled=s.roles.length===1;
 inputView();
 for(const id of ['Warm','Quick'])gate('service'+id,unavailable);
 for(const id of ['Throughput','Latency'])gate('service'+id,unavailable||duration);
 testDocView(role.value);
 text($('#serviceHint'),[blocked,unavailable===blocked?'':unavailable,duration||'计时范围 1–300 s'].filter(Boolean).join(' · '));
 const risk=$('#serviceRisk');text(risk,npuPictureRisk(s)?npuPictureNote:'');risk.hidden=!npuPictureRisk(s);
 window.renderDeployment?.(s,working||!fresh||s.busy);
 const ocr=isOcr(s);
 $('#serviceStart').hidden=$('#serviceStop').hidden=ocr;
 if(ocr)$('#deployment').hidden=true;
}
// What each test sends and reports, per role. Keep in step with probe.py and extra_models.py.
const llmOutput='非空文本（流式）',llmMetrics='首字 TTFT、每 token TPOT =（总耗时 − TTFT）÷（输出 token − 1）、输出 tokens/s（含首字等待）、输入与输出长度、QPS';
const batchMetrics=unit=>`${unit}/s、QPS、单条耗时（请求平均耗时 ÷ 批大小）`;
const audioMetrics='实时率 RTF = 请求平均耗时 ÷ 音频时长、实时倍数、QPS';
const testSpecs={
 plan:['日期解析','llm/ 文件里的问题和资料；系统指令“只输出问题中的日期”','1 条提示',llmOutput,llmMetrics],
 terms:['检索词','llm/ 文件里的问题和资料；系统指令“只输出一个检索词”','1 条提示',llmOutput,llmMetrics],
 answer:['回答','llm/ 文件里的问题和资料；系统指令“根据资料简答并标记[1]”','1 条提示',llmOutput,llmMetrics],
 doc:['文本向量','embedding/ 文件里的文本，一次请求全部发出（默认 docs_8.json）','文件中的条数','每条 1 个 1,024 维向量',batchMetrics('chunks')],
 query_embedding:['查询向量','embedding/ 文件里的文本，前面加 BGE 检索指令（默认 query_1.json）','文件中的条数','每条 1 个 1,024 维向量','texts/s、QPS'],
 rerank:['重排','rerank/ 文件里的问题和候选文本（默认 docs_10.json：1 条相关、9 条无关）','文件中的对数','按相关度排序',batchMetrics('pairs')],
 asr:['语音识别','asr/ 里的中文合成语音（默认 zh_10s.wav，可选 20、30 秒），16 kHz 单声道 PCM16','1 段','非空转写文本',audioMetrics],
 whisper:['语音识别','asr/ 里的中文合成语音（默认 zh_10s.wav，可选 20、30 秒）；进程内版本最多生成 440 token','1 段','非空转写文本',audioMetrics],
 det:['文字检测','det/ 里的 PNG 页面，缩放到 736×960 并归一化，不含后处理','1 页','非空的文字概率图','pages/s、QPS'],
 rec:['文字识别','rec/ 里的单行文字 PNG，缩放到高 48，不含解码','1 行','非空的字符得分','lines/s、QPS'],
 siglip:['图文匹配','match/ 文件指定的 1 段英文和 1 张图','1 图 + 1 文','图、文各 1 个 768 维向量','pairs/s、QPS'],
 vl_embedding:['多模态向量（图文）','embedding/ 文件里的文本，补齐到 256 token（默认 query_1.json），另加 1 张图（det/notice_page.png，缩放补白到 640×480）','文件中的条数 + 1 张图','每条、每张图各 1 个 2,048 维向量','inputs/s、QPS'],
 vl_rerank:['多模态重排（图文）','rerank/ 文件（默认 docs_4.json），每对补齐到 256 token；另加 1 张图（det/notice_page.png）作候选；逐对计算','文件中的对数 + 1 张图','每对 1 个相关度分数',batchMetrics('pairs')],
 vllm_embedding:['向量（vLLM）','embedding/ 文件里的文本，不加检索指令（默认 query_1.json）','文件中的条数','每条 1 个 1,024 维向量','texts/s、QPS'],
 vllm_vl_embedding:['多模态向量（vLLM，图文）','embedding/ 文件里的文本（默认 query_1.json），另加 1 张图（det/notice_page.png）','文件中的条数 + 1 张图','每条、每张图各 1 个 2,048 维向量','inputs/s、QPS'],
 vllm_vl_rerank:['多模态重排（vLLM，图文）','rerank/ 文件（默认 docs_4.json），另加 1 张图（det/notice_page.png）作候选','文件中的对数 + 1 张图','每对 1 个相关度分数',batchMetrics('pairs')],
 vllm_ocrvl:['PaddleOCR-VL 识别模型（vLLM）','det/ 里的 PNG 页面整张送给识别模型（不做版面分析）','1 张图','识别出的文字','images/s、QPS'],
 ocrvl_ov:['PaddleOCR-VL 识别模型（OpenVINO）','det/ 里的 PNG 页面整张送给识别模型（不做版面分析）','1 张图','识别出的文字','images/s、QPS'],
 vllm_rerank:['重排（vLLM）','rerank/ 文件（默认 docs_4.json）','文件中的对数','每对 1 个相关度分数',batchMetrics('pairs')]};
testSpecs.siglip_int8=testSpecs.siglip;
for(const [role,name,input] of [['std_doc_ori','文档方向分类','det/ 里的页面缩放到 224×224'],['std_unwarp','扭曲矫正','det/ 里的页面缩放到 736×960'],
 ['std_det','文字检测（官方模型）','det/ 里的页面缩放到 736×960'],['std_line_ori','行方向分类','rec/ 里的单行文字缩放到 160×80'],['std_rec','文字识别（官方模型）','rec/ 里的单行文字缩放到 320×48']])
 testSpecs[role]=[name,input+'；只测模型本身，不含前后处理','1 张图','非空输出',role==='std_line_ori'||role==='std_rec'?'lines/s、QPS':'pages/s、QPS'];
for(const [role,name] of [['ocr_std','官方 OCR 整条服务'],['ocr_own','本项目 OCR 整条服务'],
 ['ocr_vl','PaddleOCR-VL 版面与流程服务'],['ocr_vlov','PaddleOCR-VL OpenVINO 优化流程']])
 testSpecs[role]=[name,'det/ 里的 PNG 页面，走整条 OCR 流水线（含前后处理）','1 页','识别出的文字','pages/s、QPS'];
function testDocView(role){
 const root=$('#testDocBody');
 if(root.dataset.shown===role)return;
 root.dataset.shown=role;
 const list=items=>{const ul=el('ul');ul.append(...items.map(t=>el('li',t)));return ul};
 const spec=([name,input,batch,output,metrics])=>{
  const dl=el('dl');
  for(const [term,value] of [['每个请求的输入',input],['批大小 bz',batch],['输出与校验',output],['类型指标',metrics]])
   dl.append(el('dt',term),el('dd',value));
  return [el('h4',name),dl];
 };
 const all=el('details');
 all.append(el('summary','全部类型 / All types'),...Object.entries(testSpecs).filter(([k])=>k!=='siglip_int8').flatMap(([,v])=>spec(v)));
 root.replaceChildren(
  el('h4','三种测法'),list([
   '快测：预热 1 次，再顺序请求 3 次，并发 1。',
   '延迟 ×1：预热 1 次，并发 1，在设定时长内一个接一个发请求。',
   '吞吐 ×N：预热 1 次，N 路并发（页面上的“并发 N”，1–4），每一路收到回复后立刻发下一个。',
   '时长 1–300 秒，默认 20；到时不再发新请求，等在途请求完成。']),
  el('h4','通用指标'),list([
   'P50 / P95：调用端计时的单次请求耗时（含本机传输），取最近秩。',
   'QPS = 成功请求数 ÷ 测量时长；工作量吞吐 = 处理总量 ÷ 测量时长（快测用 3 次耗时之和）。',
   '预热、模型加载不计入；输入取自仓库 testdata/ 目录（全部合成），可在“测试输入”里换文件。']),
  ...testSpecs[role]?spec(testSpecs[role]):[],
  el('h4','读数时注意'),list([
   '进程内模型（SigLIP2、Qwen3-VL、INT8 Whisper 等非 OVMS、非 vLLM 的版本）单线程逐个处理：并发 N 只是排队，耗时随 N 变长，吞吐基本不变。',
   'OVMS 和 vLLM 服务的请求按并发 N 同时发出；吞吐是否随之上升，取决于服务端的处理方式和设备是否已经跑满。',
   '这是小输入的功能短测，不评精度，不能当作正式基准。']),
  all);
}
// The orchestrator: one block per device and one row per listed model. The list and the named
// combinations are kept by the platform, so every viewer sees the same ones.
let board={list:[],active:null,combos:[]};
const kept=new Set(),failures=new Map(),blockNodes=new Map();
let startingCombo='';
const isRunning=s=>s.state!=='stopped';
function members(){
 const ids=new Set(board.list);
 // Without a combination loaded, whatever runs belongs to the list.
 if(!board.active)for(const s of services)if(isRunning(s)||kept.has(s.id))ids.add(s.id);
 // OCR services belong to 01's OCR setup: not to the device boxes, nor to what a set starts or saves.
 for(const s of services)if(isOcr(s))ids.delete(s.id);
 return ids;
}
// An answer asked for before the latest change is out of date and is dropped.
let boardRevision=0;
async function loadBoard(){
 const asked=boardRevision;
 try{
  const r=await fetch('/board',{cache:'no-store',signal:AbortSignal.timeout(9000)});if(!r.ok)throw Error();
  const data=await r.json();if(asked===boardRevision)board=data;
 }catch{}
}
async function changeBoard(data){
 boardRevision++;
 try{board=await post('board',data);boardRevision++}catch(e){error(e);return false}
 if(data.action==='load'){kept.clear();failures.clear();if(!board.list.includes(endpointId))endpointId=board.list.find(id=>!services.some(s=>s.id===id&&isOcr(s)))}
 serviceView();return true;
}
function saveCombo(){
 const ids=[...members()].filter(id=>services.some(s=>s.id===id));
 if(!ids.length)return error(Error('设备框中没有模型，先添加模型 / Add a model first'));
 const name=window.prompt('组合名称 / Name');
 if(!name?.trim())return;
 if(board.combos.some(c=>c.name===name.trim())&&!confirm(`覆盖组合“${name.trim()}”？`))return;
 changeBoard({action:'save',name:name.trim(),ids});
}
// Starts what the list holds and is not running, one at a time; nothing is ever stopped here.
async function startCombo(){
 const listed=members();
 // The large model goes last: while it loads, the card takes no other model.
 await startAll(services.filter(s=>listed.has(s.id)&&startable(s))
  .sort((a,b)=>a.roles.includes('plan')-b.roles.includes('plan')));
}
const ocrPlace=s=>window.ocrPlacement?.(s)??null;
async function startAll(wanted,settingsOf=ocrPlace){
 failures.clear();let done=0;
 busy(true);$('#stop').disabled=true;
 try{
  for(const s of wanted){
   startingCombo=`启动中 ${++done} / ${wanted.length} · ${s.model.replace('BAAI/','')}`;serviceView();
   if(!s.managed){failures.set(s.id,s.reason||'不可启停 / Not managed');continue}
   for(let attempt=0;;attempt++){
    try{const settings=settingsOf(s);await post('service',{id:s.id,action:'start',confirm:true,...settings?{settings}:{}});break}
    catch(e){
     // another action holds the platform: wait for it rather than skip the model
     if(attempt<60&&e.message.includes('Server busy')){await new Promise(go=>setTimeout(go,5000));continue}
     failures.set(s.id,e.message);break;
    }
   }
   await refreshServices();
  }
 }finally{
  startingCombo='';busy(false);await refreshServices();
 }
}
function boardView(){
 const root=$('#boards'),combo=board.combos.find(c=>c.name===board.active),listed=members();
 const modified=!!combo&&(combo.ids.length!==board.list.length||combo.ids.some(id=>!board.list.includes(id)));
 const waiting=services.filter(s=>listed.has(s.id)&&startable(s)).length;
 const signature=JSON.stringify([board.combos.map(c=>c.name),board.active,modified,waiting,startingCombo,working,fresh]);
 if(root.dataset.state===signature)return;
 root.dataset.state=signature;
 const button=(label,cls,run,off=false)=>{const b=el('button',label,cls);b.type='button';b.onclick=run;b.disabled=off;return b};
 const chips=el('div','','combos'),acts=el('div','','comboActs');
 chips.append(el('small','组合 / Sets'),...board.combos.map(c=>{
  const b=button(c.name+(c.name===board.active&&modified?' · 已修改':''),'combo',()=>changeBoard({action:'load',name:c.name}),!!startingCombo);
  b.setAttribute('aria-pressed',c.name===board.active);b.title='载入 01 设备框，不启停任何模型 / Load the list only';return b;
 }),button('＋ 保存当前组合 / Save','add',saveCombo,!!startingCombo));
 acts.append(button(`启动本组合 / Start${waiting?` (${waiting})`:''}`,'primary',startCombo,!fresh||working||!!startingCombo||!waiting));
 if(combo){
  if(modified)acts.append(button('更新本组合 / Update','',()=>changeBoard({action:'save',name:combo.name,ids:[...listed]}),!listed.size));
  acts.append(button('重命名 / Rename','',()=>{
   const to=window.prompt('新名称 / New name',combo.name);
   if(to?.trim())changeBoard({action:'rename',name:combo.name,to:to.trim()});
  }),button('删除 / Delete','',()=>{
   if(confirm(`删除组合“${combo.name}”？正在运行的模型不受影响。`))changeBoard({action:'delete',name:combo.name});
  }));
 }
 if(startingCombo)acts.append(el('small',startingCombo));
 root.replaceChildren(chips,acts);
}
// Put the children in this order without rebuilding the ones already there, so an open list stays open.
function arrange(parent,nodes){
 const keep=new Set(nodes);
 for(const child of [...parent.children])if(!keep.has(child))child.remove();
 nodes.forEach((node,i)=>{if(parent.children[i]!==node)parent.insertBefore(node,parent.children[i]||null)});
}
const shortModel=s=>s.model.replace('BAAI/','');
const shortPrecision=s=>s.precision.replace(' mixed IR','');
const shortEngine=s=>s.framework.replace('OpenVINO ','').replace(/\.0$/,'');
function modelRow(key){
 if(serviceRows.has(key))return serviceRows.get(key);
 const row=el('div','','svcRow'),name=el('div','','svcModel'),pick=el('button','','svcPick'),act=el('button','','svcAct');
 name.append(el('span',''),el('small',''));
 pick.type=act.type='button';
 const tools=el('div','','svcTools'),add=el('button','＋','svcKeep'),remove=el('button','×','svcRemove');
 add.type=remove.type='button';add.title='加入本组合 / Add to the set';remove.title='从 01 设备框移除 / Remove';
 tools.append(add,remove);
 row.append(name,el('div','','svcPrecision'),el('div','','svcEngine'),el('div','','svcParams'),el('div','','svcWeight'),
  el('div','','svcMem'),pick,act,tools,el('div','','svcNote'),el('div','OCR · 在 OCR 配置中操作','svcOcr'));
 const select=()=>{endpointId=pick.dataset.endpoint;serviceView()};
 pick.onclick=()=>{
  select();
  const s=services.find(x=>x.id===pick.dataset.endpoint);
  if(s&&isOcr(s))window.ocrJump?.(s);
 };
 row.onclick=e=>{if(!e.target.closest('button'))select()};
 act.onclick=()=>{select();serviceAction(act.dataset.action)};
 add.onclick=()=>changeBoard({action:'add',id:pick.dataset.endpoint});
 remove.onclick=()=>{
  const id=pick.dataset.endpoint;kept.delete(id);failures.delete(id);
  changeBoard({action:'remove',id});
 };
 serviceRows.set(key,row);return row;
}
function fillRow(row,s){
 const [name,precision,engine,params,weight,held,pick,act,tools,note]=row.children,blocked=actionBlock(s);
 const ocr=isOcr(s),outside=!ocr&&!!board.active&&!board.list.includes(s.id);
 text(name.firstChild,shortModel(s));
 text(name.lastChild,groupName(s).split(' ')[0]+(outside?' · 组合外':'')+(npuPictureRisk(s)?' · ⚠ 图文未验证':''));
 name.title=npuPictureRisk(s)?npuPictureNote:'';
 name.style.setProperty('--model',modelColor(s.model));
 row.dataset.run=s.state;row.toggleAttribute('data-selected',s.id===endpointId);
 text(precision,shortPrecision(s));text(engine,shortEngine(s));text(params,paramText(s));text(weight,weightText(s));
 text(held,[memoryText(s),allocation(s)].filter(Boolean).join(' · '));
 pick.dataset.endpoint=s.id;pick.dataset.state=s.state;
 pick.setAttribute('aria-pressed',s.id===endpointId);
 pick.setAttribute('aria-label',`${s.model} ${deviceName(s.device)} ${serviceStates[s.state]}`);
 text(pick,`${serviceStates[s.state]}${s.card!=null?` · ${cardName(s.card)}`:''}${s.busy?' · 占用':''}`);
 pick.title=ocr?'在 OCR 配置中定位此服务':'';
 act.dataset.action=actionOf(s);
 act.style.visibility=s.managed?'':'hidden';
 act.disabled=!!blocked;act.title=blocked;
 text(act,actionOf(s)==='start'?'启动':'停止');
 // OCR is run from the table of 01's setup; without one, what still runs is stopped here
 const tabled=ocr&&!window.ocrOff?.();
 tools.hidden=ocr;act.hidden=tabled;row.lastChild.hidden=!tabled;
 if(tabled)text(row.lastChild,'OCR · 在 OCR 配置中操作');
 tools.children[0].hidden=!outside;
 tools.children[1].hidden=isRunning(s);
 const why=!ocr&&startable(s)?failures.get(s.id)||'':'';
 text(note,why);note.hidden=!why;
}
function deployedView(){
 const root=$('#serviceList'),listed=members(),placed=new Set();
 for(const s of services)if(isRunning(s)&&!isOcr(s))kept.add(s.id);
 // Of the OCR models not running, only those the current OCR setup needs.
 const needed=new Set((window.ocrServices?.()||[]).map(s=>s.id));
 const shown=services.filter(s=>isRunning(s)||(isOcr(s)?needed.has(s.id):listed.has(s.id)||kept.has(s.id)));
 const blocks=hardwareBlocks(shown);
 for(const block of blocks)for(const s of block.models)placed.add(s.id);
 const other=shown.filter(s=>!placed.has(s.id));
 if(other.length)blocks.push({tag:'其他',name:'Other',devices:[],models:other});
 arrange(root,blocks.map(block=>{
  const key=block.tag+'|'+block.name;
  if(!blockNodes.has(key)){
   const box=el('div','','hw'),head=el('header'),select=el('select','','svcAdd'),rows=el('div','','rows');
   select.setAttribute('aria-label',`在 ${block.tag} 添加模型 / Add a model`);
   select.onchange=()=>{
    const id=select.value;select.value='';
    if(id){endpointId=id;changeBoard({action:'add',id})}
   };
   head.append(el('b',block.tag),el('span',block.name),el('small',''),select);
   box.append(head,rows,el('div','','idle'));
   blockNodes.set(key,box);
  }
  const box=blockNodes.get(key),[head,rows,idle]=box.children,[,,counts,select]=head.children;
  box.toggleAttribute('data-remote',!!block.remote);
  text(counts,`${count(block.models.length)} 个模型 · ${count(block.models.filter(s=>s.state==='online').length)} 在线`);
  // OCR models are picked and run in the OCR setup above, not added here.
  const choices=services.filter(s=>block.devices.includes(s.device)&&!shown.includes(s)&&!isOcr(s));
   // A device this platform has no service for (an NPU) offers nothing to add.
  const usable=services.some(s=>block.devices.includes(s.device));
  select.hidden=!usable;
  const signature=JSON.stringify(choices.map(s=>s.id));
  if(select.dataset.choices!==signature&&document.activeElement!==select){
   select.dataset.choices=signature;
   const groups=new Map();
   for(const s of choices){
    const group=groupName(s);
    if(!groups.has(group)){const node=el('optgroup');node.label=group;groups.set(group,node)}
    groups.get(group).append(new Option(`${shortModel(s)} · ${shortPrecision(s)} · ${shortEngine(s)} · ${paramText(s)}`,s.id));
   }
   select.replaceChildren(new Option(choices.length?'＋ 添加模型 / Add':'已全部添加 / All listed',''),...groups.values());
  }
  const order=[...new Set(services.map(groupName))];
  arrange(rows,[...block.models].sort((a,b)=>order.indexOf(groupName(a))-order.indexOf(groupName(b))).map(s=>{
   const row=modelRow(key+'|'+s.id);fillRow(row,s);return row;
  }));
  text(idle,!usable?'未部署模型 / Idle':'设备框中没有模型，用右上角下拉框添加 / Add a model');
  idle.hidden=!!block.models.length;
  return box;
 }));
 root.hidden=!services.length;
}
// 01 deploys; 02 picks, per step, one of the services in 01's device boxes; 03 shows their state.
const chainSteps=[['asr','语音识别'],['answer','大模型'],['query_embedding','查询向量'],['rerank','重排'],['doc','文本向量'],
 ['image','图像向量'],['vl_embedding','多模态向量'],['vl_rerank','多模态重排']];
const stepNames=Object.fromEntries(chainSteps);
const known=()=>fresh&&services.length>0;
const noModel=role=>known()?`01 设备框中没有${stepNames[role]}模型，请在 01 部署`:'…';
const BLINE='B70/B-Line';
const deviceRank=d=>d==='B70'?0:d==='UHD770'||d?.startsWith('UHD770/')?1:d==='NPU'?2:d==='CPU'?3:9;
const extraRoles=['image','vl_embedding','vl_rerank'];
let chainExtra={};
try{chainExtra=JSON.parse(localStorage.chainExtra||'{}')}catch{}
const inBoard=s=>members().has(s.id)||isRunning(s)||kept.has(s.id);
function chainPool(role){
 if(role==='image')return services.filter(s=>s.roles.some(r=>r==='siglip'||r==='siglip_int8'));
 // only a service that reads pictures as well as words is a multimodal model
 if(role.startsWith('vl_'))return services.filter(s=>s.roles.includes('vllm_'+role)||s.pictures&&s.roles.includes(role));
 return services.filter(s=>s.roles.includes(role)&&info.options[role]?.[s.choice]?.model&&endpointFor(role,s.choice)===s);
}
function chainService(role){
 if(!info)return null;
 const s=extraRoles.includes(role)?chainPool(role).find(x=>x.id===chainExtra[role]):endpointFor(role,draftRoute[role]);
 return s&&inBoard(s)?s:null;
}
const vlChoice=()=>{
 const e=chainService('vl_embedding'),r=chainService('vl_rerank');
 return e&&r?{vllm_vl_embedding:e.id,vllm_vl_rerank:r.id}:undefined;
};
function setChain(role,s){
 if(extraRoles.includes(role))chainExtra[role]=s?.id;
 else for(const k of role==='answer'?llm:[role]){
  if(!s)delete draftRoute[k];
  else if(info.options[k]?.[s.choice])draftRoute[k]=s.choice;
 }
 localStorage.chainExtra=JSON.stringify(chainExtra);localStorage.chainRoute=JSON.stringify(draftRoute);
}
// A pick that left 01's device boxes, or was never made, moves to one that is there.
// A pick that is still there stays, running or not. The large model is different: only one picked
// in 02's drawer is kept (llmPick); otherwise it is chosen again from the current states.
function alignPicks(){
 const rank={online:3,loading:2,fault:1,stopped:0};
 // doc first: the query is embedded by the model that embedded the library
 for(const role of ['doc',...Object.keys(stepNames).filter(k=>k!=='doc')]){
  const large=role==='answer';
  if(!extraRoles.includes(role)&&!isModel(role)||!large&&chainService(role))continue;
  const doc=role==='query_embedding'&&chainService('doc');
  const other=s=>doc&&s.model===doc.model&&s.precision===doc.precision?0:1;
  const state=s=>large&&s.state==='fault'?0:rank[s.state];
  const pool=chainPool(role).filter(inBoard);
  // between equal states vLLM goes before B-Line, which takes the most memory
  const best=large&&pool.find(s=>s.id===localStorage.llmPick)||pool.sort((a,b)=>other(a)-other(b)||
   state(b)-state(a)||(a.id===BLINE)-(b.id===BLINE)||
   deviceRank(a.device)-deviceRank(b.device)||(a.card??99)-(b.card??99)||(a.id<b.id?-1:a.id>b.id?1:0))[0];
  setChain(role,best);
 }
}
// A row with a role is picked in 02; without one it is part of 01's OCR setup.
const chips=(id,rows)=>$(id).replaceChildren(...rows.map(([name,s,role,missing])=>
 missing?el('span',`${name}：${missing}`,'lib-off'):
 el('span',`${name}：${s?`${s.model} · ${s.precision} · ${deviceName(s.device)}`:role&&!ocrRoles.includes(role)?known()?'01 未部署':'…':'01 未选择'}${s?`（${fresh?serviceStates[s.state]:'状态过期'}）`:''}`,
    s&&!fresh?'lib-stale':{online:'lib-on',loading:'lib-loading',fault:'lib-fault'}[s?.state]||'lib-off')));
// The services the question 04 is set to ask would call; they are picked in 02, not here.
function onlineModels(){
 if(!info||mode==='demo')return;
 const pictures=vlIndex($('#index').value);
 chips('#onlineModels',[...$('#onlineMode').value==='audio'?[['语音识别','asr']]:[],['大模型','answer'],
  ...pictures?[['多模态向量','vl_embedding'],['多模态重排','vl_rerank']]:[['查询向量','query_embedding'],['重排','rerank']]
 ].map(([name,role])=>[name,chainService(role),role]));
}
// Redraws 02 and 04 when a picked service or its state has changed.
let picked='';
function syncPicks(){
 if(!info||!known())return;
 alignPicks();
 const now=JSON.stringify(Object.keys(stepNames).map(role=>{const s=chainService(role);return [role,s?.id,s?.state]}));
 if(now===picked)return;
 picked=now;
 if(!current)describe();else flowStatus(current);
}
// library.js keeps the OCR rows of 01 in step with the services.
let afterServices=()=>{};
const isOcr=s=>s.roles.some(r=>r==='det'||r==='rec'||r==='vllm_ocrvl'||r==='ocrvl_ov'||r.startsWith('std_')||r.startsWith('ocr_'));
// Qwen3-VL with pictures on an NPU is offered but unproven: 358H lost SSH after such a test.
const npuPictureRisk=s=>!!s&&s.device==='NPU'&&!!s.pictures&&s.roles.some(r=>r==='vl_embedding'||r==='vl_rerank');
const npuPictureNote='⚠ NPU 图文未验证：358H 曾在 NPU 图文测试后失去 SSH，测试或多模态建库前请确认可现场重启 / Unverified on NPU';
function serviceView(){
 syncPicks();
 const n=k=>services.filter(s=>s.state===k).length;
 $('#serviceCounts').textContent=fresh?`${n('online')}/${services.length} 在线 · ${n('loading')} 加载中 · ${n('fault')} 故障 · ${clock(serviceTime)}`+(paused?' · 监控已暂停':''):'状态不可用 / Stale';
 // an OCR service is selected only by clicking its row in the OCR setup
 if(endpointId==null){const boxed=services.filter(s=>!isOcr(s));endpointId=(boxed.find(isRunning)||boxed[0])?.id}
 boardView();deployedView();endpointView();afterServices();onlineModels();
}
async function refreshServices(){
 const seq=++revision;
 try{
  const r=await fetch('/services',{cache:'no-store',signal:AbortSignal.timeout(9000)});if(!r.ok)throw Error();
  const data=await r.json();if(seq!==revision)return;
  // services and the board that says which of them 01 shows are taken over together
  await loadBoard();
  if(seq!==revision)return;
  services=data.services;serviceTime=data.observed_at;operator=data.operator;fresh=true;
 }catch{if(seq!==revision)return;fresh=false}
 const y=window.scrollY,focused=document.activeElement;
 serviceView();syncSteps();lamps();faultWatch();
 if(!current){
  for(const node of document.querySelectorAll('[data-ready-role]')){
   const k=node.dataset.readyRole;node.hidden=readyStep(k);
   if(!node.hidden)text(node,unreadyLabel(k));
   node.classList.toggle('idle',notStarted(effective(k)));
  }
  if(panelKey&&isPick(panelKey)&&$('#editor').open&&document.activeElement!==$('#nodeModel')){
   const editor=$('#editor'),top=editor.scrollTop;
   if(editor.dataset.choices!==choiceSignature(panelKey)){
    openNode(panelKey);editor.scrollTop=top;
   }
  }
 }
 if(focused.dataset.endpoint&&focused.isConnected&&focused!==document.activeElement)focused.focus({preventScroll:true});
 if(window.scrollY!==y)window.scrollTo({top:y,behavior:'instant'});
}
// What a service panel says about the last action; a refusal or failure is shown in red.
function say(id,text,bad=false){
 messages.set(id,text);badMessages[bad?'add':'delete'](id);
}
async function serviceAction(action,settings=null){
 const s=selectedService();
 // an OCR model on a B70 starts on the card picked in the OCR setup, wherever it is started from
 if(!settings)settings=ocrPlace(s);
 const restart=s.device==='B70'&&s.roles.includes('plan')?(site.llm_local?'大模型重新加载需要一些时间。':'B70 大模型重新加载需要数分钟。'):'';
 if(action==='stop'&&!window.confirm(`确认停止 ${s.model} · ${deviceName(s.device)}？\n所有正在使用它的人都会受影响。${restart}`))return;
 say(s.id,{start:'启动中 / Starting…',warm:'预热中 / Warming…',stop:'停止中 / Stopping…'}[action]);
 busy(true);$('#stop').disabled=true;serviceView();
 try{
  const result=await post('service',action==='warm'?{id:s.id,action}:{id:s.id,action,confirm:true,...settings&&action==='start'?{settings}:{}});
  if(action!=='warm')for(const [side,step] of Object.entries(steps)){
   if(step.preview?.services.some(item=>item.id===s.id)){
    step.prepared=null;$('#'+side+'Prep').textContent='服务变更 · 请重新预热 / Warm again';
   }
  }
  say(s.id,result.message);
 }catch(e){say(s.id,e.message,true)}
 finally{busy(false);await refreshServices()}
}
function serviceProbe(metric){
 const s=selectedService();
 start('probe',$('#serviceRole').value,!!metric,{s,metric,n:+$('#serviceN').value});
}
function requestPlan(side){
 const isOffline=side==='offline',modality=$(isOffline?'#offlineKind':'#onlineMode').value;
 const plan={route:route(),kind:isOffline?'build':$('#onlineKind').value,
  modality,index:isOffline?null:$('#index').value};
 // a multimodal library is searched with the multimodal models picked in 02
 if(!isOffline&&vlIndex(plan.index)&&vlChoice())plan.vl=vlChoice();
 return plan;
}
function syncSteps(){
 onlineModels();
 if(!info)return;
 for(const [side,step] of Object.entries(steps)){
  const plan=requestPlan(side),status=$('#'+side+'Prep');
  if(step.plan&&JSON.stringify(step.plan)!==JSON.stringify(plan)){
   Object.assign(step,{plan:null,preview:null,prepared:null});
   status.textContent='';
   $('#'+side+'Selection').replaceChildren();
   $('#'+side+'Result').textContent='';
  }
  const required=side==='offline'?['doc']:['query_embedding','rerank',...llm];
  if(plan.modality==='ocr')required.push(...ocrRoles);
  if(plan.modality==='audio')required.push('asr');
  const standIn=k=>side==='online'&&vlStage[k]&&vlIndex(plan.index);
  // the multimodal model picked in 02 stands in, whichever engine it runs on
  const missing=required.filter(k=>standIn(k)?chainService(vlStage[k].slice(5))?.state!=='online':!readyStep(k)||
   (ocrRoles.includes(k)||k==='asr')&&!isModel(k));
  const blocked=missing.length?'未就绪，请在模型编排中启动或更换节点 / Not ready · '+missing.map(k=>labels[k]).join(' · '):
   side==='online'&&!plan.index?'请选择资料库 / Select a library':'';
  if(blocked){
   step.prepared=null;
   if(step.preview){step.preview=null;$('#'+side+'Selection').replaceChildren();$('#'+side+'Result').textContent=''}
   if(!working)text(status,'');
  }
  const expired=step.prepared&&step.until<=Date.now();
  if(expired){step.prepared=null;$('#'+side+'Prep').textContent='准备已过期 / Warm-up expired'}
  const lock=working?pending:current?'先返回当前配置 / Back to current':blocked;
  const invalid=plan.modality==='audio'&&!$('#wav').files.length?'选择录音 / Select WAV':
   side==='online'&&plan.modality==='text'&&!$('#q').value.trim()?'输入问题 / Enter question':'';
  const next=lock||(!step.prepared?'执行前请点击链路预热 · 自动只读预检 / Warm up before running':invalid);
  for(const id of ['Preview','Trial','Warm'])gate(side+id,lock);
  if(side==='offline'){text($('#offlineNext'),lock||(step.prepared?'链路正常，可在下方建库 / Chain OK':''));continue}
  gate(side+'Run',next);
  text($('#'+side+'Next'),next||`已就绪，请执行 / Run · 预热结果还有 ${count(Math.ceil((step.until-Date.now())/1000))} s 有效`);
 }
}
// What warming or trying the chain measured, said in words and folded away.
function chainReport(ms,counts,internal,warm){
 const box=el('details',''),native=Object.values(internal||{}).some(v=>v!=null);
 box.append(el('summary',`用内置示例问题把链路${warm?'预热':'试跑'}了一遍，全程 ${val(ms.total)} ms · 点开看各环节`));
 box.append(el('small','这只用来确认各环节能跑通；这里的耗时不是你下面那个问题的耗时。'));
 const table=el('table',''),head=el('tr','');
 for(const name of ['环节',  '耗时 ms',...native?['服务内部 ms']:[]])head.append(el('th',name));
 table.append(head);
 for(const [k,v] of Object.entries(ms)){
  const row=el('tr',''),times=counts?.[k]!=null?`（${count(counts[k])} 条）`:'';
  for(const value of [k==='total'?'合计':(labels[k]||k)+times,val(v),...native?[val(internal?.[k])]:[]])row.append(el('td',value));
  table.append(row);
 }
 box.append(table);return box;
}
async function prepare(side,action){
 const step=steps[side],plan=requestPlan(side),status=$('#'+side+'Prep'),list=$('#'+side+'Selection');
 const preview=action==='preview',warm=action==='prepare',output=$('#'+side+'Result');
 let report=null;
 if(warm){step.prepared=null;window.ocrUsed?.()}
 step.plan=plan;busy(true);$('#stop').disabled=true;
 if(preview){step.preview=null;list.replaceChildren()}
 output.textContent='';
 status.classList.remove('bad');
 status.textContent=preview?'探测中 / Checking…':warm?'链路预热中 / Warming…':'链路试跑中 / Testing…';
 try{
  const check=await post('preview',plan);
  step.preview=check;
  list.replaceChildren(...check.services.map(s=>el('li',`${deviceName(s.name)} · ${serviceStates[s.state]}`)));
  if(check.problem)throw Error(check.problem);
  if(check.unsupported?.length)throw Error('不支持 / Unsupported · '+check.unsupported.map(k=>labels[k]).join(' · '));
  if(check.services.some(s=>s.state!=='online')){
   step.prepared=null;throw Error('请先启动所选服务 / Start selected services first');
  }
  if(preview){status.textContent='已预览 / Preview · '+check.services.length;return}
  const result=await post(action,{...plan,services:check.services.map(s=>s.id)});
  list.replaceChildren(...(result.services||step.preview.services).map(s=>el('li',`${deviceName(s.name)} · ${serviceStates[s.state]}`)));
  if(result.problem)throw Error(result.problem);
  const {ms,counts,internal_ms}=result.chain;
  report=chainReport(ms,counts,internal_ms,warm);
  output.replaceChildren(report);
  if(warm){step.prepared=result.token;step.until=Date.now()+result.ttl*1000}
  status.textContent=(warm?(result.reused?'复用预热 / Reused':'预热完成 / Prepared'):'试跑完成 / Trial complete')
   +` · ${list.childElementCount} 个模型服务在线`;
  report.append(list.cloneNode(true));list.replaceChildren();
 }catch(e){status.textContent=e.message;status.classList.add('bad')}
 finally{busy(false);refreshServices()}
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
// Never deployed or simply stopped: nothing is wrong, it just has not been started.
const notStarted=s=>fresh&&(!s||s.state==='stopped'||s.state==='loading');
function unreadyLabel(key){
 const s=effective(key);
 return `${ocrRoles.includes(key)?key+' · ':''}${fresh?serviceStates[s?.state]||'未部署':'待确认'} / Not ready`;
}
function stageMeta(k,profile,nodes,reuse,probe){
 const meta=el('div','','stageMeta');
 for(const key of k==='ocr'?ocrRoles:[k]){
  const [name,precision,,,engine,hardware]=profile[key];
  const device={[site.cpu+' CPU']:'CPU',['Intel '+site.igpu]:'iGPU '+site.igpu,'Intel Arc Pro B70':'B70'}[hardware]||hardware;
  const runtime=engine.replace(/ \d+\.\d+\.\d+(\.\d+)?$/,'');
  if(k==='ocr'){
   const n=nodes[key],state=reuse?'skipped':n?.state||(probe===key?current.status:null);
   const part=el('div',`${key==='det'?'文字检测':'文字识别'} · ${name}`,'ocrPart');
   part.append(el('br',''),`${precision} · ${runtime} · `,el('b',device));
   if(state){
    part.dataset.state=state;
    part.append(el('br',''),states[state]+(n?.ms!=null?` · ${num(n.ms)} ms`:''));
   }
   meta.append(part);
  }else{
   meta.append(el('span',name));
   if(precision!=='—')meta.append(el('span',precision));
   meta.append(el('span',runtime),el('b',device));
  }
  const stand=vlService(key);  // the library's own model: the route's choice does not apply
  if(stand!==undefined){
   if(stand)meta.append(specLine({spec:stand.id}));
   if(!current&&stand?.state!=='online')meta.append(el('span','未启动 / Not ready','issue idle'));
   continue;
  }
  if(isModel(key)){
   const id=current?current.route[key]:effective(key)?.choice;
   if(id){
    const badge=el('span',`${k==='ocr'?key+' · ':''}${deviceName(id)}`,'binding');
    badge.title=deviceName(endpointFor(key,id)?.name||id);
    meta.append(badge);
    meta.append(specLine({specRole:key,specChoice:id}));
   }
  }
  if(!current&&isModel(key)){
   const badge=el('span','','issue');badge.dataset.readyRole=key;badge.hidden=readyStep(key);
   if(!badge.hidden)badge.textContent=unreadyLabel(key);
   badge.classList.toggle('idle',notStarted(effective(key)));
   meta.append(badge);
  }
 }
 return meta;
}
// The name a build reports a card's work under: in a branch, with the kind of file in front.
function buildKey(node){
 const k=node.dataset.stage,branch=node.dataset.shared===undefined?node.closest('[data-branch]')?.dataset.branch:undefined;
 const stage=k==='pipeline'||k==='layout'||k==='vlrec'||k.startsWith('std_')?'ocr':k;
 return branch?`${branch}/${stage}`:stage;
}
const replaying=()=>!!current&&(current.kind==='build'||offline.includes(current.options.role));
// A build highlights the cards of 02 the way a question highlights those of the online chain.
function buildMark(node){
 // a replayed test or build record marks its own cards; a question left open does not take the diagram
 if(replaying()&&!buildState.running||node.matches('.empty'))return;
 const key=buildKey(node),state=buildState.active.includes(key)?'running':buildState.failed?.includes(key)?'failed':
  buildState.ran?.includes(key)?'done':null;
 const caption=node.querySelector('em');
 if(node.dataset.base===undefined){
  if(!state)return;
  node.dataset.base=node.className;node.dataset.said=caption.textContent;
 }
 const classes=state||node.dataset.base,words=state?`${states[state]} ${state}`:node.dataset.said;
 if(node.className!==classes)node.className=classes;
 if(caption.textContent!==words)caption.textContent=words;
}
function lampState(node){
 const k=node.dataset.stage,side=node.closest('.chain')?.id;
 let used;
 if(k==='image')used=[buildState.image];
 else if(k==='doc'&&side==='offline'&&buildState.vl!==undefined)used=[buildState.vl];
 else if(k==='ocrNeed')used=[null];  // whatever is running, the OCR this pipeline needs is not there
 else if(k==='pipeline')used=[buildState.service];
 else if(k.startsWith('std_'))used=[buildState.std[k]];
 else if(k==='layout'||k==='vlrec')used=[buildState.vlSteps[k]];
 else{
  const stand=side==='online'?vlService(k):undefined;
  used=stand!==undefined?[stand]:(k==='ocr'?ocrRoles:[k]).filter(isModel)
   .map(key=>current&&!(side==='offline'&&buildState.running)?endpointFor(key,current.route[key]):effective(key));
 }
 const build=side==='offline',stage=buildKey(node);
 if(used.some(s=>s?.state==='fault')||build&&!node.matches('.empty[data-shared]')&&buildState.errors.includes(stage)||node.classList.contains('failed'))return 'red';
 if(build&&!node.matches('.empty[data-shared]')&&buildState.active.includes(stage)||current?.status==='running'&&node.classList.contains('running'))return 'green';
 if(fresh&&used.some(s=>s?.state==='loading'))return 'loading';
 return used.every(s=>fresh&&s?.state==='online')?'yellow':'grey';
}
// What turned a lamp red stays readable after it has recovered; kept in this browser.
let errorLog=[];
try{errorLog=JSON.parse(localStorage.errorLog||'[]')}catch{}
const faulty=new Map();
function errorView(){
 localStorage.errorLog=JSON.stringify(errorLog=errorLog.slice(0,20));
 $('#errorBox').hidden=!errorLog.length;
 $('#errorBox summary').textContent=`错误记录 / Errors（${count(errorLog.length)}）`;
 const time=ts=>new Date(ts).toLocaleString();
 $('#errorList').replaceChildren(...errorLog.map(e=>el('li',`${time(e.ts)} · ${e.where} — ${e.why}`
  +(e.until?` · ${num((e.until-e.ts)/1000)} s 后恢复`:''))));
}
function noteError(id,ts,where,why){
 if(errorLog.some(e=>e.id===id))return;
 errorLog.unshift({id,ts,where,why});errorView();
 $('#errorBox').open=true;
}
$('#errorClear').onclick=()=>{errorLog=[];errorView()};
errorView();
// Faults of the services the draft or the picked record uses.
function faultWatch(){
 if(!info||!fresh)return;
 const used=new Set(Object.keys(info.options).filter(k=>!(buildState.impl==='none'&&ocrRoles.includes(k))).map(k=>current?endpointFor(k,current.route[k]):effective(k)));
 used.add(buildState.image);used.add(buildState.vl);
 for(const s of used){
  if(!s||s.state!=='fault'||faulty.has(s.id))continue;
  const id=`service|${s.id}|${Date.now()}`;
  faulty.set(s.id,id);
  noteError(id,Date.now(),`${s.model} · ${deviceName(s.device)}`,s.error||'健康检查未通过（服务繁忙时可能超时）');
 }
 for(const [service,id] of faulty){
  if(services.find(s=>s.id===service)?.state==='fault')continue;
  faulty.delete(service);
  const entry=errorLog.find(e=>e.id===id);
  if(entry){entry.until=Date.now();errorView()}
 }
}
// What 01 shows for the service behind a card: model size, memory held and how it is provisioned.
// Named by service id, or by role and choice: a card may be drawn before the services are known.
function specLine(of){
 const line=el('span','','stageSpec');Object.assign(line.dataset,of);fillSpec(line);return line;
}
function fillSpec(line){
 const {spec,specRole:role,specChoice:choice}=line.dataset,s=role?endpointFor(role,choice):services.find(s=>s.id===spec);
 const value=s?[[paramText(s),weightText(s)].filter(t=>!t.endsWith('N/A')).join(' · '),memoryText(s),allocation(s)].filter(Boolean).join('\n'):'';
 if(line.textContent!==value)line.textContent=value;
}
// Updates the lamps in place, so that cards keep their focus and position.
function lamps(){
 if(!info)return;
 for(const line of document.querySelectorAll('.stageSpec'))fillSpec(line);
 for(const node of document.querySelectorAll('.chain article')){
  if(node.closest('#offline'))buildMark(node);
  const lamp=node.querySelector('.lamp'),state=lampState(node);
  if(lamp.dataset.lamp===state)continue;
  lamp.dataset.lamp=state;lamp.title=lampNames[state];lamp.setAttribute('aria-label',lampNames[state]);
 }
}
// The PDF tools a build runs, as cards of their own: [stage, name, English, what runs, whether it does].
function pdfCards(){
 const ocr=buildState.pdf==='ocr',light=buildState.image!==undefined,layout=buildState.impl==='vl'||buildState.impl==='vlov';
 return [['pdftext','文字层抽取','PDF text layer','pdftotext · CPU',!ocr,ocr?'全部 OCR 时不执行':'有文字层的页'],
  ['render','页面渲染','Render page','pdftoppm · CPU',true,`把页面变成图片给 OCR：${ocr?'每一页':'仅无文字层的页'}`],
  ['figures',layout?'图片/图表裁剪':'插图提取','PDF figures',layout?'按版面区域裁剪 · CPU':'pdfimages · CPU',light,
   !light?'本次不需要':layout?'裁出版面分析找到的图和图表：给多模态向量和图像向量':'取出 PDF 里嵌的图片：给图像向量']]
  .map(([stage,cn,en,tool,runs,when])=>{
   const node=el('article','',runs?'waiting':'skipped'),meta=el('div','','stageMeta');
   meta.append(el('span',tool),el('span',when));
   node.dataset.stage=stage;node.tabIndex=0;node.setAttribute('role','button');
   node.onclick=()=>{unfold($('#libPdf'));$('#libPdf').scrollIntoView({block:'center'});$('#libPdf').focus({preventScroll:true})};
   node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();node.onclick()}};
   node.append(el('strong',cn),el('small',en),meta,el('em',runs?'建库时执行':'跳过 skipped'),el('span','✎ 在 01 选择','nodeAction'));
   return node;
  });
}
// A card for a part of an OCR pipeline; 01 chooses it.
function stageCard(stage,cn,en,lines,service,target){
 const node=el('article','','waiting'),meta=el('div','','stageMeta');
 for(const text of lines)meta.append(el('span',text));
 if(service)meta.append(specLine({spec:service.id}));
 if(service!==undefined){
  if(service)meta.append(el('b',deviceName(service.device)));
  if(service?.state!=='online')meta.append(el('span',service?`${serviceStates[service.state]} / Not ready`:'未部署',notStarted(service)?'issue idle':'issue'));
 }else meta.append(el('b','CPU'));
 node.dataset.stage=stage;node.tabIndex=0;node.setAttribute('role','button');
 node.onclick=()=>{
  const row=$(`#ocrRows [data-step="${stage}"]`),at=row||$(target);
  unfold(at);at.scrollIntoView({block:'center'});(row?row.querySelector('select:enabled'):at)?.focus({preventScroll:true});
 };
 node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();node.onclick()}};
 node.append(el('strong',cn),el('small',en),meta,el('em','建库时执行'),el('span','✎ 在 01 选择','nodeAction'));
 return node;
}
// The whole OCR pipeline behind one service.
function wholeCard(){
 const s=buildState.service,official=buildState.impl==='official';
 if(buildState.impl==='vl'||buildState.impl==='vlov')return stageCard('pipeline',buildState.impl==='vl'?'PaddleOCR-VL 官方流水线':'PaddleOCR-VL 优化版','OCR pipeline service',
  [buildState.impl==='vl'?'版面分析 V4 + 多模态识别':'版面分析 V3 + 成批识别',...s?[s.precision]:[]],s,'#libImpl');
 return stageCard('pipeline',official?'官方 OCR 整条服务':'本项目 OCR 整条服务','OCR pipeline service',
  [official?'页面渲染 + 5 个模型 + 前后处理':'文字检测 + 识别 + 前后处理',...s?[s.precision]:[]],s,'#libDeploy');
}
// The OCR 01 holds does not fit the pipeline: what is missing, and the state of what is there.
function needCard(){
 const node=stageCard('ocrNeed','图文识别','OCR',[],undefined,'#libImpl'),meta=node.querySelector('.stageMeta');
 meta.replaceChildren(el('span',buildState.need,'issue'),...buildState.has.map(([name,s])=>
  el('span',`${name}：${s?`${shortModel(s)}（${fresh?serviceStates[s.state]:'状态过期'}）`:'01 未部署'}`)));
 node.querySelector('em').textContent='缺模型 / Missing';
 return node;
}
// The official OCR pipeline as it is: rendering and its five models, one card each.
function officialCards(){
 return [stageCard('render','页面渲染','Render page',['pypdfium2 · 放大 2 倍'],undefined,'#libImpl'),
  ...[['std_doc_ori','文档方向分类','Doc orientation'],['std_unwarp','扭曲矫正','Unwarping'],['std_det','文字检测','Detection'],['std_line_ori','行方向分类','Line orientation'],['std_rec','文字识别','Recognition']]
   .map(([kind,cn,en])=>{const s=buildState.std[kind];return stageCard(kind,cn,en,s?[s.model,s.precision]:[],s||null,'#ocrConfig')})];
}
// The official VL pipeline split in two services.
function vlCards(){
 return [['layout','版面分析','Layout analysis'],['vlrec','识别模型','VL recognition']]
  .map(([step,cn,en])=>{const s=buildState.vlSteps[step];return stageCard(step,cn,en,s?[s.model,s.precision]:[],s||null,'#ocrConfig')});
}
// The picture encoder only takes part in building, so its card exists only for such a pipeline.
function imageCard(){
 const s=buildState.image,node=el('article','','waiting');
 const meta=el('div','','stageMeta');
 if(s)meta.append(el('span',s.model),el('span',s.precision),el('b',deviceName(s.device)),specLine({spec:s.id}));
 else meta.append(el('span',noModel('image'),'issue'));
 if(s&&s.state!=='online')meta.append(el('span',`${serviceStates[s.state]} / Not ready`,notStarted(s)?'issue idle':'issue'));
 node.dataset.stage='image';node.tabIndex=0;node.setAttribute('role','button');
 node.onclick=()=>openNode('image');
 node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();node.onclick()}};
 node.append(el('strong','图像向量'),el('small','Image embedding'),meta,
  el('em','建库时执行'),el('span','✎ 选择','nodeAction'));
 return node;
}
// The multimodal pipeline embeds text and pictures with this one model instead of the text model.
function vlCard(){
 const s=buildState.vl,node=stageCard('doc','多模态向量','Text + picture embedding',
  [...s?[s.model,s.precision]:[],'文字和图片进同一个向量空间'],s,'#serviceList');
  if(!s)node.querySelector('.stageMeta').replaceChildren(el('span',noModel('vl_embedding'),'issue'));
 node.querySelector('em').textContent='建库时执行';
 node.querySelector('.nodeAction').textContent='✎ 选择';
 node.onclick=()=>openNode('vl_embedding');
 return node;
}
// The build drawn with one pipeline to a row for each kind of input. A stage every kind goes
// through is drawn in each row; two things done side by side share the place of one card.
let splitView=localStorage.splitView!=='';
function splitRows(make){
 const multimodal=buildState.vl!==undefined,plain=buildState.plain,set=make();
 const pick=stage=>make().find(n=>n.dataset.stage===stage),last=set.at(-1).dataset.stage;
 const rest=new Set(['parse','chunk','doc','image','figures','index',last,...multimodal?['pdftext']:[]]);
 const reading=plain?[]:set.filter(n=>!rest.has(n.dataset.stage)).map(n=>n.dataset.stage);
 const items=[],edges=[],chunks=3+reading.length,vectors=chunks+1;
 ['text',...multimodal?['image']:[],...plain?[]:['pdf']].forEach((kind,n)=>{
  const empty=buildState.kinds?.[kind]===false;
  const put=(node,col,half)=>{
   node.dataset.branch=kind;
   if(empty)node.classList.add('empty');
   if(half!==undefined)node.classList.add('mini');
   if(node.tagName==='ARTICLE'){
    // the index and saving are done once for the whole build; every other stage is reported by kind of file
    if(['index',last].includes(node.dataset.stage))node.dataset.shared='';
    node.append(el('i','','lamp'));
    if(empty){node.classList.add('skipped');node.querySelector('em').replaceChildren(el('span','本次','more'),'无此类文件')}
   }
   const item={id:`${kind}/${node.dataset.stage||'tag'}`,card:node,col,row:n+1,half};
   items.push(item);return item;
  };
  const wire=(from,...to)=>{for(const next of to)edges.push({from,to:next,branch:kind,empty})};
  const tag=put(el('div',{text:'TXT / MD',image:'Image',pdf:'PDF'}[kind],'tag'),1);
  if(empty)tag.card.append(el('small','本次无此类文件'));
  let at=put(pick('parse'),2);
  wire(tag,at);
  if(kind==='pdf')reading.forEach((stage,i)=>{const card=put(pick(stage),3+i);wire(at,card);at=card});
  const crop=kind==='pdf'&&multimodal&&pick('figures'),pair=multimodal&&(kind==='image'||!!crop);
  const index=put(pick('index'),vectors+1),save=put(pick(last),vectors+2);
  const doc=(kind!=='image'||multimodal)&&put(pick('doc'),vectors,pair?0:undefined);
  const pictures=pair&&put(pick('image'),vectors,1);
  if(kind==='image'){wire(at,doc,pictures)}
  else{
   const words=put(pick('chunk'),chunks,crop?0:undefined);
   wire(at,words);wire(words,doc);
   if(crop){const cut=put(crop,chunks,1);wire(at,cut);wire(cut,pictures,doc)}
   else if(pictures)wire(at,pictures);
  }
  wire(doc,index);
  if(pictures)wire(pictures,index);
  wire(index,save);
 });
 // a low card cuts what is long; the whole of it is kept as a tooltip
 for(const {card} of items){
  const meta=card.querySelector('.stageMeta');
  if(!meta)continue;
  card.title=[...meta.children].map(n=>n.textContent).filter(Boolean).join('\n');
  // one language for a state, and on a half card a short word for a model 01 does not hold
  for(const line of meta.querySelectorAll(':scope>span.issue')){
   if(card.matches('.mini')&&line.textContent.startsWith('01 设备框中没有'))line.textContent='01 未部署';
   else line.textContent=line.textContent.replace(' / Not ready','');
  }
 }
 return {items,edges,split:true};
}
function wired(make){
 const multimodal=buildState.vl!==undefined,plain=buildState.plain,set=make();
 // one set of cards per place, as a node can only be in one
 const pick=stage=>make().find(n=>n.dataset.stage===stage),last=set.at(-1).dataset.stage;
 const rest=new Set(['parse','chunk','doc','image','figures','index',last,...multimodal?['pdftext']:[]]);
 const reading=plain?[]:set.filter(n=>!rest.has(n.dataset.stage)).map(n=>n.dataset.stage);
 const items=[],edges=[];
 const put=(node,column,row,branch)=>{
  if(branch){node.dataset.branch=branch;if(buildState.kinds?.[branch]===false)node.classList.add('empty')}
  if(node.tagName==='ARTICLE'){
   node.append(el('i','','lamp'));
   if(node.matches('.empty')){node.classList.add('skipped');node.querySelector('em').replaceChildren(el('span','本次','more'),'无此类文件')}
  }
  const item={id:`${branch||''}/${node.dataset.stage||'tag'}`,card:node,col:column,row};
  items.push(item);return item;
 };
 const tag=(kind,words,column,row)=>{
  const item=put(el('div',words,'tag'),column,row,kind);
  if(item.card.matches('.empty'))item.card.append(el('small','本次无此类文件'));
  return item;
 };
 const wire=(from,to,branch)=>edges.push({from,to,branch,empty:buildState.kinds?.[branch]===false});
 const pdfRow=multimodal?3:2,first=3,spine=multimodal?2:1;
 const parse=put(pick('parse'),1,spine);
 const chunks=plain?3:first+reading.length,models=plain?4:chunks+1;
 const text=tag('text','TXT / MD',2,1),chunk=put(pick('chunk'),chunks,1,'text');
 const doc=put(pick('doc'),models,1),index=put(pick('index'),models+1,spine),save=put(pick(last),models+2,spine);
 wire(parse,text,'text');wire(text,chunk,'text');wire(chunk,doc,'text');wire(doc,index);wire(index,save);
 let pictures;
 if(multimodal){
  const image=tag('image','Image',2,2);
  pictures=put(pick('image'),models,2);
  wire(parse,image,'image');wire(image,doc,'image');wire(image,pictures,'image');
  wire(pictures,index);
 }
 if(!plain){
  let at=tag('pdf','PDF',2,pdfRow);
  wire(parse,at,'pdf');
  reading.forEach((stage,i)=>{
   const card=put(pick(stage),first+i,pdfRow,'pdf');wire(at,card,'pdf');at=card;
  });
  const words=put(pick('chunk'),chunks,pdfRow,'pdf');
  wire(at,words,'pdf');wire(words,doc,'pdf');
  if(multimodal&&pick('figures')){
   const crop=put(pick('figures'),chunks,4,'pdf');
   wire(at,crop,'pdf');wire(crop,doc,'pdf');
   wire(crop,pictures,'pdf');
  }
 }
 return {items,edges};
}
// what the build diagram was last drawn from: the switch draws the same again, a replayed record included
let drawn=[];
$('#splitView').checked=splitView;
$('#splitView').onchange=()=>{splitView=$('#splitView').checked;localStorage.splitView=splitView?'1':'';flow(offline,...drawn)};
function flow(list,nodes={},reuse=false){
 if(list===offline)drawn=[nodes,reuse];
 const net=list===online,steps=net?online.slice(0,-1):offlineSteps;
 const probe=current?.kind==='probe'&&ocrRoles.includes(current.options.role)?current.options.role:null;
 const profile=visibleProfile();
 const titles=net?['文本 / 语音|Text / ASR','日期规划|Plan','日程工具|Calendar','检索词|Terms','查询向量|Embedding','召回|Recall','重排|Rerank','回答引用|Answer']:
  ['文件解析|Parse','图文识别|OCR','分块|Chunk','文本向量|Doc embedding','向量索引|FAISS','持久化|Persist'];
 let done=0,skip=0;
 const make=()=>{
 done=skip=0;
 const cards=steps.map((k,i)=>{
  const n=k==='ocr'?ocrNode(nodes,probe):nodes[k];
  const state=reuse?(k==='index'?'reuse':'skipped'):n?.state||'waiting';
  const node=el('article','',state),[cn,en]=titles[i].split('|');
  const text=k==='asr'&&state==='skipped'&&nodes.plan&&nodes.plan.ts;
  if(state==='done'||text)done++;
  else if(state==='skipped')skip++;
  node.dataset.stage=k;
  node.tabIndex=0;node.setAttribute('role','button');node.setAttribute('aria-haspopup','dialog');
  node.onclick=()=>openNode(k);
  node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();openNode(k)}};
  const single=k==='ocr'&&probe;
  const caption=single?`${probe} 单测 · ${states[state]}`:text?'文本 · Text':`${states[state]} ${state}`;
  let meta=stageMeta(k,profile,nodes,reuse,probe);
  // With the PDF tools on cards of their own, parsing is what is left of it.
  if(k==='parse'&&!net&&buildState.pdf!==undefined){
   meta=el('div','','stageMeta');
   meta.append(el('span','读文件、按类型分流'),el('span',buildState.plain?'TXT / MD 直读':'TXT / MD 直读 · pdfinfo 读页数'),el('b','CPU'));
  }
  if(k==='chunk'&&!net&&buildState.chunk!==undefined){
   meta=el('div','','stageMeta');
   meta.append(el('span',`按空行分段，每块 ≤${buildState.cut[0]} 字 · 重叠 ${buildState.cut[1]} 字`),el('span',buildState.chunk==='merge'?'同页短段落合并':'短段落不合并'),el('b','CPU'));
  }
  node.append(el('strong',cn),el('small',en),meta,el('em',caption));
  if(!single&&!reuse&&n?.ms!=null)node.lastChild.append(el('br',''),` ${num(n.ms)} ms`);
  const editable=k==='ocr'?ocrRoles.some(isModel):isModel(k);
  node.append(el('span',!editable?'ⓘ 说明':current?'查看 / View':k==='ocr'?'查看 · 测试':'选择 · 测试','nodeAction'));
  // The OCR models are chosen with the rest of the OCR setup in 01.
  if(k==='ocr'&&!net&&!current&&buildState.pdf!==undefined){
   node.lastChild.textContent='✎ 在 01 选择';node.removeAttribute('aria-haspopup');
   node.onclick=()=>{unfold($('#ocrConfig'));$('#ocrConfig').scrollIntoView({block:'center'});$('#ocrRows select')?.focus({preventScroll:true})};
   node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();node.onclick()}};
  }
  // A multimodal library is searched with the multimodal models picked in 02.
  if(net&&!current&&vlService(k)!==undefined)node.lastChild.textContent='多模态资料库 · 选择';
  return node;
 });
 if(!net&&buildState.vl!==undefined)cards.splice(offlineSteps.indexOf('doc'),1,vlCard());
 if(!net&&buildState.image!==undefined)cards.splice(offlineSteps.indexOf('doc')+1,0,imageCard());
 if(!net&&buildState.pdf!==undefined){
  const at=offlineSteps.indexOf('ocr'),whole=buildState.deploy==='whole';
  if(buildState.need)cards.splice(at,1,needCard());
  else if(buildState.impl==='official')cards.splice(at,1,...whole?[wholeCard()]:officialCards());
  else{
   if(buildState.plain)cards.splice(at,1);  // text files only: no OCR and no PDF tools
   else{
    if(whole)cards.splice(at,1,wholeCard());
    else if(buildState.impl==='vl')cards.splice(at,1,...vlCards());
    cards.splice(offlineSteps.indexOf('parse')+1,0,...pdfCards());
   }
  }
 }
 return cards;
 };
 const root=$(net?'#online':'#offline'),focused=document.activeElement.dataset.stage;
 const at=document.activeElement.dataset.branch;
 const branched=!net&&buildState.pdf!==undefined;
 root.classList.toggle('branched',branched);
 if(branched)pipelineChart(root,(splitView?splitRows:wired)(make));
 else{
  const cards=make(),even=n=>Array(n).fill(1);
  for(const node of cards)node.append(el('i','','lamp'));
  // Longer chains run in rows that turn back; the OCR card of the offline chain is the wider one.
  pipelineChart(root,{chain:true,items:cards.map(card=>({id:`/${card.dataset.stage}`,card})),
   columns:{wide:net?8:cards.length>6?5:6,narrow:net||cards.length>6?4:3}});
 }
 lamps();
 if(focused)(at&&root.querySelector(`[data-branch="${at}"][data-stage="${focused}"]`)
  ||root.querySelector(`[data-stage="${focused}"]`))?.focus({preventScroll:true});
 $(net?'#onProgress':'#offProgress').textContent=reuse?'复用索引 / Reused':!net&&probe?`${labels[probe]} · 单模型测试`:(!net&&!current&&buildState.pdf!==undefined?'':`${done} 完成 · ${skip} 跳过 / ${steps.length}`)+
  (net&&nodes.ttft?.ms!=null?` · TTFT ${num(nodes.ttft.ms)} ms`:'');
}
function details(list,row){
 trace=row;
 const profile=visibleProfile();
 $('#stageRows').replaceChildren(...list.map(k=>{
  const n=k==='ocr'?ocrNode(row?.nodes||{}):row?.nodes[k],[model,precision,params,size,engine,hw]=profile[k];
  const tr=el('tr','',n?.state);
  // counted things stay whole numbers; measured ones (audio seconds) follow the display rule
  const rate=n?.rate==null?'N/A':`${num(n.rate)} ${n.unit}/s\n${Number.isInteger(n.count)?count(n.count):val(n.count)} / ${num(n.ms)} ms`;
  const backend=k==='ocr'?'OpenCV 预处理 · CPU\n推理见检测与识别':`${engine}\n${hw}`;
  for(const x of [labels[k],`${model} · ${precision}\n${params} · ${val(size)} GB`,backend,val(n?.ms),val(row?.internal_ms?.[k]),
   rate+(n?.usage?.prompt_tokens!=null?`\n输入 ${count(n.usage.prompt_tokens)} tokens`:'')])tr.append(el('td',x));
  return tr;
 }));
}
// What 05 has chosen decides whether there is anything to download.
function exportReason(){
 const build=buildRecords().some(r=>'run:'+r.ts===$('#history').value);
 return working?pending:build||current||retained?'':'请选择记录 / Select a result';
}
function busy(active){
 working=active;
 for(const b of document.querySelectorAll('.run,#history'))b.disabled=active;
 for(const id of ['offlineKind','onlineKind','onlineMode','index','wav','q','parallel','total','draft','resumeDraft']){
  $('#'+id).disabled=active;
 }
 gate('stop',active?'':'无运行任务 / No active job');
 gate('export',exportReason());
 if(info&&panelKey)panel();
 syncSteps();endpointView();
}
// Probe cards follow what is usually reported for each kind of model: [label, value, headline].
// The headline ones are what that kind of model is judged by, and are highlighted.
const metricKinds={llm:['plan','terms','answer'],asr:['asr','whisper'],
 embedding:['query_embedding','vl_embedding','vllm_embedding','vllm_vl_embedding','doc'],rerank:['rerank','vl_rerank','vllm_rerank','vllm_vl_rerank'],
 det:['det','std_det','std_doc_ori','std_unwarp','ocr_std','ocr_own','ocr_vl','ocr_vlov','vllm_ocrvl','ocrvl_ov'],rec:['rec','std_rec','std_line_ori'],match:['siglip','siglip_int8']};
function modelMetrics(role,s){
 const kind=Object.keys(metricKinds).find(k=>metricKinds[k].includes(role)),batch=s.items>1;
 const qps=['请求吞吐 / QPS',s.rps];
 if(kind==='llm')return [['首字 TTFT · ms',s.ttft,true],['每 token TPOT · ms',s.tpot_ms,true],['输出 / tokens/s',s.rate,true],
  ['输入长度 / tokens',s.input_tokens],['输出长度 / tokens',s.output_tokens],qps];
 if(kind==='asr')return [['实时率 RTF',s.rtf,true],['实时倍数 / × real-time',s.rate==null||!s.audio_s?null:s.rate*s.audio_s,true],
  ['音频时长 / Audio s',s.audio_s],qps];
 const unit={embedding:role==='doc'?'分块吞吐 / chunks/s':'文本吞吐 / texts/s',rerank:'打分吞吐 / pairs/s',
  det:'页面吞吐 / pages/s',rec:'识别吞吐 / lines/s',match:'图文匹配 / pairs/s'}[kind]||`吞吐 / ${s.unit||'单位'}/s`;
 const fields=[[unit,s.rate,true]];
 if(batch)fields.push(qps,[kind==='rerank'?'单对耗时 · ms':'单条耗时 · ms',s.mean_ms==null?null:s.mean_ms/s.items,true],
  [kind==='rerank'?'每请求对数 / Pairs':'批大小 / Batch',count(s.items)]);
 return fields;
}
// The platform strip shows what was detected on this machine, not the configured labels.
// The address of this machine's own page, usable without the hub.
function directText(d){
 if(!d?.ip)return '';
 if(!d.open)return `${d.ip} · 未开放局域网，仅本机可打开`;
 const a=el('a',`http://${d.ip}:${d.port}/`);a.href=a.textContent;return a;
}
function machineItems(m){
 const size=v=>v==null?'':`${num(v)} GB`,cores=Object.entries(m.cores||{}).filter(([kind])=>kind!=='?')
  .map(([kind,n])=>`${count(n)} ${kind==='LPE'?'LP-E':kind}`).join(' + ')||
  (m.cores?.['?']?`${count(m.cores['?'])} 核`:'');
 const gpus=integrated=>(m.gpus||[]).filter(g=>g.integrated===integrated)
  .map(g=>[g.name,g.count>1?`×${count(g.count)}`:'',g.memory_gb?`· ${size(g.memory_gb)}`:''].filter(Boolean).join(' ')).join('，');
 return [['CPU',m.cpu],['核心 / 线程',cores&&`${cores} · ${count(m.threads)} 线程`],['内存 / Memory',size(m.memory_gb)],
  ['核显 / iGPU',gpus(true)],['独显 / dGPU',gpus(false)],['NPU',m.npu],
  ['磁盘可用 / Disk',m.disk_free_gb==null?'':`${size(m.disk_free_gb)} / ${size(m.disk_total_gb)}`],
  ['系统 / OS',[m.os,m.kernel&&`内核 ${m.kernel}`].filter(Boolean).join(' · ')],['版本 / Version',m.version],['直接访问 / Direct',directText(m.direct)]].filter(([,value])=>value);
}
// Which models each piece of hardware is running right now, from the same list as the table.
let detected={};
// One fixed colour per model, shown in the service table and on the hardware panel.
const modelColors={'bge-large-zh-v1.5':'#2563eb','bge-reranker-large':'#7c3aed','bge-reranker-base':'#c084fc',
 'whisper-large-v3-turbo':'#f59e0b','PP-OCRv5 mobile det':'#059669','PP-OCRv5 server det':'#84cc16',
 'PP-OCRv5 mobile rec':'#0891b2','PP-OCRv5 server rec':'#67e8f9','SigLIP2-base-patch16-224':'#ea580c',
 'Qwen3-VL-Embedding-2B':'#db2777','Qwen3-VL-Reranker-2B':'#f9a8d4','Qwen3.6-35B-A3B-AWQ':'#dc2626','Qwen4-35B-A3B-B-Line':'#ea580c','Qwen4-35B-A3B':'#f97316','Qwen3.5-9B':'#b91c1c'};
const modelColor=model=>modelColors[model.replace('BAAI/','')]||'#94a3b8';
// Cards are numbered as the device boxes name them; the services count them from 0.
const cardName=i=>`B70 #${i+1}`;
// The card a B70 model is listed under: the one it runs on, else the one it would start on.
const boxCard=s=>!startable(s)&&s.card!=null?s.card:window.ocrPlacement?.(s)?.card??s.card??0;
function hardwareBlocks(shown){
 const gpus=detected.gpus||[],integrated=gpus.find(g=>g.integrated),cards=gpus.filter(g=>!g.integrated);
 // A machine whose large model runs on the integrated GPU keeps it in the B70 column.
 const on=devices=>({devices,models:shown.filter(s=>devices.includes(s.device))});
 const blocks=[{tag:'CPU',name:detected.cpu||site.cpu_short,...on(['CPU'])}];
 if(integrated||site.llm_local)blocks.push({tag:'iGPU',name:integrated?.name||site.igpu,
  ...on(['UHD770',...site.llm_local?['B70']:[]])});
 if(detected.npu)blocks.push({tag:'NPU',name:detected.npu,...on(['NPU'])});
 // A small model is pinned to one card. A borrowed model runs on another machine, so no card
 // of this one may claim it.
 // A running vLLM takes TP×DP cards from the first one.
 const llm=shown.find(s=>isRunning(s)&&s.device==='B70'&&s.roles.includes('plan'));
 // B-Line takes every card it can use
 const spread=llm?.id===BLINE?2:(llm?.settings?.tensor_parallel_size||1)*(llm?.settings?.data_parallel_size||1);
 const local=!site.llm_local&&!site.llm_remote,none={devices:[],models:[]};
 let index=0;
 for(const g of cards)for(let n=0;n<g.count;n++,index++)blocks.push({tag:'dGPU',
  name:cards.length>1||g.count>1?`${g.name} #${index+1}`:g.name,
  ...!local?none:{devices:index?[]:['B70'],
   models:shown.filter(s=>s.device==='B70'&&(boxCard(s)===index||s===llm&&index<spread))}});
 if(site.llm_remote||!cards.length&&!site.llm_local&&!site.llm_none)
  blocks.push({tag:site.llm_remote?'远程':'dGPU',name:site.dgpu,...on(['B70']),remote:site.llm_remote});
 return blocks;
}
// How a deployed model is provisioned: cores for a CPU service, share of the card for vLLM.
function allocation(s){
 if(s.device==='CPU'){
  const c=s.settings,all=Object.values(detected.cores||{}).reduce((n,v)=>n+v,0);
  if(!c)return '';
  return c.mode==='split'?`核数 P ${count(c.p)} + E ${count(c.e)}`:c.mode==='total'?`核数 ${count(c.total)}`
   :`核数 不限${all?` · 全部 ${count(all)} 核`:''}`;
 }
 const share=s.memory_share??(s.framework.includes('vLLM')?s.settings?.gpu_memory_utilization:null);
 return share==null?'':`GPU_mem_util ${num(share*100)}%`;
}
// Parameters of what the service loads, counted from the model files (the same at every precision).
// The 35B model is quantized into packed tensors, so it keeps its published figure.
const parameterCounts={'bge-large-zh-v1.5':325522944,'bge-reranker-large':559891971,'bge-reranker-base':278044931,
 'whisper-large-v3-turbo':809e6,'PP-OCRv5 mobile det':1.19e6,'PP-OCRv5 mobile rec':4.15e6,
 'PP-OCRv5 server det':22e6,'PP-OCRv5 server rec':21.1e6,'SigLIP2-base-patch16-224':375e6,
 'Qwen3-VL-Embedding-2B':1.72e9,'Qwen3-VL-Reranker-2B':1.72e9,'Qwen3.6-35B-A3B-AWQ':35e9,'Qwen4-35B-A3B-B-Line':35e9,'Qwen4-35B-A3B':35e9,'Qwen3.5-9B':9e9};
function paramText(s){
 const name=s.model.replace('BAAI/','');
 // a Qwen3-VL service that reads pictures has the vision part loaded as well as the text part
 const whole=name.startsWith('Qwen3-VL')&&(s.pictures||s.roles.some(r=>r.startsWith('vllm_vl_')));
 const n=whole?2.13e9:parameterCounts[name];
 if(!n)return '参数 N/A';
 const note=name.startsWith('Qwen3.6')||name.startsWith('Qwen4-35B')?'（激活 3B）':name.startsWith('Qwen3-VL')&&!whole?'（文本部分）':'';
 return `参数 ${n>=1e9?num(n/1e9)+'B':num(n/1e6)+'M'}${note}`;
}
// Weight files of a model, and what its running service holds. N/A rather than a guess.
function weightText(s){
 const g=s.size_gb;
 return g==null?'权重 N/A':g<.01?`权重 ${num(g*1000)}\u00a0MB`:`权重 ${num(g)}\u00a0GB`;
}
function memoryText(s){
 if(!['online','loading'].includes(s.state)||(s.id==='B70/vLLM'&&site.llm_remote))return '';
 const gb=v=>v==null?'N/A':`${num(v)}\u00a0GB`,m=s.memory||{};
 const card=m.vram_gb>0||(s.device==='B70'&&!site.llm_local);
 return (card?`显存 ${gb(m.vram_gb)} · `:'')+`内存 ${gb(m.host_gb)}`+(m.swap_gb>=.05?` · 换出 ${gb(m.swap_gb)}`:'');
}
async function machine(){
 const response=await fetch('platform');if(!response.ok)return;
 const root=$('#machine');detected=await response.json();deployedView();
 root.replaceChildren(...machineItems(detected).map(([label,value])=>{
  const box=el('div'),dd=el('dd');box.append(el('dt',label),dd);dd.append(value);return box;
 }));
 root.hidden=false;
}
function resultCards(root,job,row){
 const {summary:s,options:o,kind}=job,probe=kind==='probe',build=kind==='build';
 const config=el('div','','resultConfig'),grid=el('div','','kpis');
 function metric(label,value,alert=false,key=false){
  const card=el('div','',alert?'issue':key?'keyMetric':'');
  card.append(el('small',label),el('strong',typeof value==='number'?num(value):value??'—'));grid.append(card);
 }
 const fields=[`${states[job.status]} · ${job.phase}`,kind];
 if(probe){
  const p=job.profile[o.role];
  fields.push(labels[o.role],modelName(p),p[4],p[5],job.route[o.role],o.spec,
   o.mode?`${o.mode} ×${o.parallel} · ${o.duration_s??60} s`:'快测 / Quick ×3');
 }else{
  for(const [k,d] of Object.entries(job.route))if((build?offline:online).includes(k))fields.push(`${labels[k]} ${d}`);
  if(!build)fields.push(`并发 ×${o.parallel} · ${o.total} 请求`);
 }
 for(const field of fields.filter(Boolean))config.append(el('span',field));
 if(build){
  metric('建库 / Total ms',s.total_ms);metric('页面 / pages/s',s.pages_s);metric('分块 / chunks/s',s.chunks_s);
 }else{
  metric('成功 / Success',count(s.ok));metric('失败 / Failed',count(s.failed),s.failed>0);
  if(probe)for(const [label,value,key] of modelMetrics(o.role,s))metric(label,value,false,key);
  else metric('吞吐 / req/s',s.rps);
  metric('延迟 P50 · ms',s.p50);metric('延迟 P95 · ms',s.p95);
  if(!probe)metric('首字 TTFT · ms',s.ttft??s.ttft_ms);
  else{
   metric('预热 / Warm ms',s.warm_ms);
   const internal=row?.internal_ms?.[o.role];if(typeof internal==='number')metric('内部 / Internal ms',internal);
   if(o.mode){
    metric('计时 / Elapsed s',s.seconds);metric('在途 / In flight',count(s.inflight));metric('尾时 / Tail s',s.tail_s);
   }
  }
 }
 for(const [key,v] of Object.entries(job.setup_ms||{}))metric(key==='preflight'?'预检 / Check ms':`${labels[key]||key} 加载 ms`,v);
 if(job.offline)metric('建库 / Index ms',job.offline.ms.total);
 root.replaceChildren(config,grid);
 if(job.problem||row?.error)root.append(el('div',job.problem||row.error,'issue'));
}
let chat=null;
function chatView(){
 const on=!!chat&&chat.index===$('#index').value&&$('#onlineKind').value==='ask';
 $('#newChat').hidden=!on;
 if($('#onlineKind').value==='ask')$('#onlineRun').textContent=on?'追问 / Follow up':'执行问答 / Ask';
 $('#q').placeholder=on?'接着问…':'';
}
function newChat(){
 chat=null;$('#onlineThread').replaceChildren();$('#onlineThread').hidden=true;
 $('#onlineAnswer').hidden=true;$('#onlineStats').replaceChildren();chatView();syncSteps();
}
// What the question cost the language model: lengths in tokens and words, first-token time and output rate.
const words=text=>[...new Intl.Segmenter('zh',{granularity:'word'}).segment(text||'')].filter(s=>s.isWordLike).length;
function llmStats(row){
 const llm=row?.llm,box=el('div','','llmStats');
 if(!llm)return box;
 const names={answer:'回答',plan:'日期解析',terms:'检索词'},keys=Object.keys(names).filter(k=>llm.calls[k]);
 const length=(tokens,wordCount)=>`${tokens==null?'N/A':count(tokens)} token · ${wordCount==null?'—':count(wordCount)} 词`;
 const sum=list=>list.some(x=>x==null)?null:list.reduce((a,b)=>a+b,0);
 // With no cache hit at all every call was read in full; with some, the server only totals them.
 const hits=(prompt,wordCount,all)=>llm.cached===0?[length(0,0),length(prompt,wordCount)]
  :llm.cached==null?['N/A','N/A']:all?[length(llm.cached,null),length(prompt==null?null:prompt-llm.cached,null)]:['见合计','见合计'];
 const lines=keys.map(k=>{
  const c=llm.calls[k],n=row.nodes?.[k],past=words(c.history),pastTokens=c.history_tokens??(c.history?null:0);
  const prompt=words(c.text),fresh=c.prompt_tokens==null||pastTokens==null?null:c.prompt_tokens-pastTokens;
  return {name:names[k],past:pastTokens,pastWords:past,fresh,prompt:c.prompt_tokens,freshWords:prompt,allWords:past+prompt,
   output:c.completion_tokens,outputWords:words(c.reply),ms:n?.ms,
   cells:[length(pastTokens,past),length(fresh,prompt),...hits(c.prompt_tokens,past+prompt),length(c.completion_tokens,words(c.reply)),
    k==='answer'?val(row.ms?.ttft):'—',val(n?.rate)]};
 });
 const all=key=>sum(lines.map(l=>l[key])),ms=all('ms'),output=all('output');
 lines.push({name:'合计',cells:[length(all('past'),all('pastWords')),length(all('fresh'),all('freshWords')),...hits(all('prompt'),all('allWords'),true),
  length(output,all('outputWords')),'—',val(output==null||!ms?null:output/ms*1000)]});
 const table=el('table',''),head=el('tr',''),body=el('tbody',''),thead=el('thead','');
 head.append(...['模型调用','历史','新 prompt','缓存命中','需 prefill','输出','TTFT ms','输出 token/s'].map(x=>el('th',x)));
 for(const line of lines){const tr=el('tr','');tr.append(...[line.name,...line.cells].map(x=>el('td',x)));body.append(tr)}
 thead.append(head);table.append(thead,body);
 const scroll=el('div','','scroll');scroll.append(table);
 box.append(el('small',`你的问题 ${length(llm.question_tokens,llm.question==null?null:words(llm.question))}（已包含在新 prompt 里）`),scroll,
  el('small',`本轮带了 ${count(llm.turns??0)} 轮历史（最多 6 轮，且不超过上下文上限的 40%）。新 prompt = 系统指令 + 问题 + 日程 + 检索到的资料；需 prefill = 历史 + 新 prompt − 缓存命中。token 数和缓存命中来自服务端；词数由浏览器对发送和生成的文字分词得出，不含对话模板标记。输出 token/s 含首字等待，和 05 一致。`));
 return box;
}
// The services a question was warmed on and ran with, whatever is picked or online now.
function boundModels(job){
 const bound=Object.values(job.deployment||{}),by=(...roles)=>bound.find(d=>d.roles.some(r=>roles.includes(r)));
 const pictures=by('vl_embedding','vllm_vl_embedding');
 const rows=[['语音识别',by('asr')],['大模型',by('answer')],
  ...pictures?[['多模态向量',pictures],['多模态重排',by('vl_rerank','vllm_vl_rerank')]]
   :[['查询向量',by('query_embedding')],['重排',by('rerank')]]].filter(([,d])=>d);
 $('#onlineBound').replaceChildren(...rows.length?[el('b','本次任务绑定的模型：'),
  ...rows.map(([name,d])=>el('span',`${name}：${d.model} · ${d.precision} · ${deviceName(d.device)}`))]:[]);
}
// The answer of a question, shown under the button that asked it.
function answerView(job,row){
 if(job.kind!=='ask'&&job.kind!=='bench')return;
 const box=$('#onlineAnswer'),running=job.status==='running',failed=!running&&(job.problem||row?.error);
 box.hidden=false;
 const s=job.summary,bench=job.kind==='bench';
 $('#onlineAnswerState').textContent=bench?(running?`并发基准进行中 · 已完成 ${count(s.ok+s.failed)} / ${count(job.options.total)}`
   :`并发基准结果 · 并发 ${count(job.options.parallel)} · 成功 ${count(s.ok)} / ${count(job.options.total)} · 总耗时 ${val(s.wall_ms)} ms · QPS ${val(s.rps)} · 单次耗时 P50 ${val(s.p50)} ms / P95 ${val(s.p95)} ms${s.ttft_ms!=null?` · 首字平均 ${val(s.ttft_ms)} ms`:''}`)
  :running?'回答生成中… / Answering':failed?'没有得到回答 / Failed'
  :`回答 / Answer${row?.ms?.total!=null?` · 全程 ${val(row.ms.total)} ms`:''}${row?.ms?.ttft!=null?` · 首字 ${val(row.ms.ttft)} ms`:''}`;
 $('#onlineAnswerText').textContent=running?'':job.problem||row?.answer||row?.error||'';
 const thread=job.options?.thread||[],earlier=$('#onlineThread');
 earlier.hidden=!thread.length;
 earlier.replaceChildren(...thread.flatMap(([q,a],n)=>[el('b',`第 ${n+1} 轮 · 问：${q}`),el('div',a)]));
 earlier.scrollTop=earlier.scrollHeight;
 const asked=row?.llm?.question;
 $('#onlineAsked').textContent=asked?`第 ${thread.length+1} 轮 · 问：${asked}`:'';
 boundModels(job);
 $('#onlineStats').replaceChildren(...running?[]:[llmStats(row)]);
}
function render(job){
 retained=null;
 current=job;
 flowStatus(job);
 const {summary:s,rows,options:o,status}=job,build=job.kind==='build';
 const row=displayRow(job);
 flow(offline,build||offline.includes(o.role)?row?.nodes:job.offline?.nodes,job.reused);
 flow(online,build?{}:row?.nodes);
 $('#runPanel').hidden=!o.mode;
 const probe=job.kind==='probe';
 if(probe)$('#summary').replaceChildren();else resultCards($('#summary'),job,row);
 if(o.mode){
  const duration=o.duration_s??60;
  $('#minuteStats').textContent=`${labels[o.role]} · ${o.mode} ×${o.parallel} · ${val(s.seconds)} / ${duration} s · 在途 ${count(s.inflight)??'N/A'} · 尾时 ${val(s.tail_s)} s`;
  $('#probeProgress').max=duration;$('#probeProgress').value=Math.min(duration,s.seconds||0);
 }
 if(status!=='running'&&(job.problem||row?.error))$('#error').textContent=job.problem||row.error;
 answerView(job,row);
 $('#rows').replaceChildren(...(probe?[]:rows).map((r,i)=>{
  const b=el('button',`${r.warm?'预热':'#'}${i+1} · ${r.error||(r.ok?'成功':'运行中')} · ${val(r.ms.total)} ms`);
  b.onclick=()=>{selected=i;render(job)};return b;
 }));
 if(job.offline){
  const b=el('button','建库 / Index');b.onclick=()=>details(offline,job.offline);$('#rows').prepend(b);
 }
 if(probe)$('#stageRows').replaceChildren();
 else if(job.offline&&!row)details(offline,job.offline);
 else details(build?offline:online,row);
 if(panelKey)panel();
}
// 02 shows the draft. Only a record picked from the history, or a running job, may show other models there.
async function watch(id,source,newRun=false,keepDraft=newRun){
 busy(true);selected=-1;
 try{
  let data;
  do{
   data=await post('poll',{id});render(data.job);
   if(source){
    messages.delete(source.id);probeResults.set(source.id,data.job);
    endpointView();
   }
   if(data.job.status==='running')await new Promise(resolve=>setTimeout(resolve,350));
  }while(data.job.status==='running');
  const session=await post('session');
  jobs=session.jobs;info.index_models=session.index_models;info.indexes=session.indexes;info.index_pipelines=session.index_pipelines;
  const built=newRun&&data.job.kind==='build'&&data.job.status==='done';
  if(newRun&&data.job.kind==='ask'&&data.job.status==='done'){
   chat={id,index:data.job.options.index};
   if(!$('#q').hidden)$('#q').value='';
  }
  indexes(info.indexes,built?id:null);
  historyList(id);chatView();
  if(data.job.kind==='probe')loadResults();
  const differs=Object.entries(data.job.route).some(([k,id])=>route()[k]!==id);
  if(newRun&&data.job.status==='done'&&data.job.kind!=='probe'||keepDraft&&differs){
   retained=data.job;current=null;
   flowStatus(null);flow(offline);flow(online);
   if(built)$('#live').textContent=$('#index').value===id?'建库完成 · 已选新索引，请预热在线链路 / Ready for online warmup':'建库完成 · 请匹配查询向量模型 / Match query model';
  }
  if(data.job.problem?.includes('Service changed')){
   steps[data.job.kind==='build'?'offline':'online'].prepared=null;
  }
 }catch(e){if(source)say(source.id,e.message,true);error(e)}finally{busy(false);refreshServices()}
}
// Pin, rename and delete buttons of a kept record; the same three wherever records are listed.
function recordTools(name,pinned,{pin,rename,remove,chart}){
 return [...chart?[['📈','系统负载 / Load','record-chart',chart]]:[],['📌',pinned?'取消置顶 / Unpin':'置顶 / Pin','record-pin',pin],['✎','改名 / Rename','',rename],['×','删除记录 / Delete record','run-drop',remove]].map(([glyph,title,cls,act])=>{
  const b=el('button',glyph,`run-rename ${cls}`.trim());b.type='button';b.title=title;b.setAttribute('aria-label',`${title} ${name}`);
  if(cls==='record-pin')b.setAttribute('aria-pressed',!!pinned);
  b.onclick=e=>{e.stopPropagation();act()};return b;
 });
}
const pinnedFirst=rows=>[...rows].sort((a,b)=>!!b.pinned-!!a.pinned);
// Tasks and test results: a single-model test is in both lists under one name and pin.
async function changeRecord(list,id,change){
 const shown=$('#history').value;
 try{
  jobs=(await post('record',{list,id,...change})).jobs;
  historyList(shown);
  if(change.delete&&list==='task'&&(id===shown||current?.id===id))describe();
  await loadResults();
 }catch(e){error(e)}
}
function recordActions(list,record,name){
 return {
  pin:()=>changeRecord(list,record.id,{pinned:!record.pinned}),
  rename:()=>{const to=prompt('记录名称（留空恢复默认）/ Name',record.label??'');if(to!==null)changeRecord(list,record.id,{label:to.trim()})},
  remove:()=>{if(confirm(`删除记录“${record.label||name}”？\n删除后无法恢复。`))changeRecord(list,record.id,{delete:true})}};
}
const kindNames={ask:'问答',bench:'并发基准',build:'建库'};
// The records of the builds are the library's (03); 05 lists them beside its own as run:<time>.
const buildRecords=()=>window.libraryRuns?.()||[];
let historyRun=null,listedBuilds='';
function historyBuilds(){
 const seen=JSON.stringify(buildRecords().map(r=>[r.ts,r.name,r.pinned,r.status]));
 if(seen===listedBuilds)return;
 listedBuilds=seen;historyList($('#history').value);
}
// The load of a build, under the buttons that keep, rename or delete its record.
function buildTools(box){
 const run=buildRecords().find(r=>'run:'+r.ts===$('#history').value);
 if(!run){
  if(historyRun===null)return;
  if(loadShown?.kind==='run'&&loadShown.id===historyRun)hideLoad();
  historyRun=null;$('#export').disabled=true;return;
 }
 const title=`建库 · ${run.name}`,act=window.libraryRunActions;
 historyRun=run.ts;gate('export',exportReason());
 box.replaceChildren(...recordTools(run.name,run.pinned,{pin:()=>act.pin(run),rename:()=>act.rename(run),remove:()=>act.remove(run),
  chart:()=>showLoad('run',run.ts,title,true)}));
 if(!openResults.size)showLoad('run',run.ts,title);
}
function historyTools(){
 const record=jobs.find(j=>j.id===$('#history').value),box=$('#historyTools');
 const title=record&&(record.label||`${kindNames[record.kind]} · ${record.id.slice(0,6)}`);
 box.replaceChildren(...record&&record.status!=='running'?recordTools(record.label||record.id.slice(0,6),record.pinned,
  {...recordActions('task',record,record.id.slice(0,6)),chart:()=>showLoad('task',record.id,title,true)}):[]);
 buildTools(box);
 if(openResults.size)return;  // the panel is under the open row of 06
 // the chosen task's load comes up with it
 if(record&&record.status!=='running')showLoad('task',record.id,title);
 else if(loadShown?.kind==='task')hideLoad();
}
// Finished single-model tests, kept by the platform for every viewer.
let results=[],resultSkew=0;
const openResults=new Set();
const testNames={quick:'快测',latency:'延迟',throughput:'吞吐'};
function settingText(c){
 if(!c)return '';
 const parts=[];
 if(c.cpus)parts.push(`${count(c.cpus)} 线程绑定`);else if(c.mode==='auto')parts.push('CPU 不限核');
 if(c.gpu_memory_utilization!=null)parts.push(`GPU_mem_util ${num(c.gpu_memory_utilization*100)}%`);
 if(c.tensor_parallel_size!=null)parts.push(`TP${c.tensor_parallel_size}/DP${c.data_parallel_size??1}`);
 if(c.kv_pool_tokens!=null){
  const k=v=>v?`${count(v/1024)}k`:'默认';
  parts.push(`上下文 ${k(c.max_context)} · 缓存 ${k(c.kv_pool_tokens)}`);
  if(c.vram_cap_gib)parts.push(`显存预算 ${num(c.vram_cap_gib)} GiB`);
  if(c.reserve_gib>.25)parts.push(`预留 ${num(c.reserve_gib)} GiB`);
 }
 return parts.join(' · ');
}
async function loadResults(){
 try{
  const r=await fetch('/results',{cache:'no-store',signal:AbortSignal.timeout(9000)});if(!r.ok)throw Error();
  const data=await r.json();results=data.rows;resultSkew=Date.now()-data.now;
  $('#resultNote').textContent='';
 }catch{$('#resultNote').textContent='读取失败 / Unavailable';return}
 const select=$('#resultModel'),chosen=select.value,models=[...new Set(results.map(r=>r.model))].sort();
 select.replaceChildren(new Option('全部 / All',''),...models.map(m=>new Option(m,m)));
 select.value=models.includes(chosen)?chosen:'';
 resultTable();
}
// Everything kept about one test. Records written before a field existed show a dash.
function resultDetail(r){
 const grid=el('div','','kpis');
 const item=(label,value,unit='',cls='')=>{
  const card=el('div','',cls);
  card.append(el('small',label),el('strong',value==null||value===''?'—':(typeof value==='number'?num(value):value)+unit));
  grid.append(card);
 };
 // The headline figures of this kind of model come first. The clip length follows from RTF.
 for(const [label,value,key] of modelMetrics(r.role,{rps:r.rps,rate:r.rate,ttft:r.ttft_ms,tpot_ms:r.tpot_ms,rtf:r.rtf,
  audio_s:r.rtf&&r.mean_ms?r.mean_ms/1000/r.rtf:null,items:r.items,mean_ms:r.mean_ms,unit:r.rate_unit}))
  if(key)item(label,value,'','keyMetric');
 item('输入 / 每请求',r.spec);
 item('参数量',paramText(r).replace('参数 ',''));
 item('权重',typeof r.weight_gb==='number'?weightText({size_gb:r.weight_gb}).replace('权重 ',''):null);
 item('并发',count(r.parallel));
 item('设定时长',r.duration_s,' s');item('实际计时',r.seconds,' s');item('尾时',r.tail_s,' s');
 item('预热',r.warm_ms,' ms');
 item('最短',r.min_ms,' ms');item('平均',r.mean_ms,' ms');item('P50',r.p50_ms,' ms');item('P90',r.p90_ms,' ms');
 item('P95',r.p95_ms,' ms');item('P99',r.p99_ms,' ms');item('最长',r.max_ms,' ms');
 item('引擎内部平均',r.internal_ms,' ms');
 item('每请求数量',r.items==null?null:count(r.items));
 item('配置',settingText(r.settings));
 // what the summary text above does not already cover, under its launch-option name
 const covered=['mode','cpus','p','e','total','gpu_memory_utilization','tensor_parallel_size','data_parallel_size'];
 for(const [key,value] of Object.entries(r.settings||{}))if(!covered.includes(key))item(key,typeof value==='boolean'?String(value):value);
 item('记录编号',r.id.slice(0,6));
 if(r.problem)item('错误',r.problem);
 return grid;
}
function resultTable(){
 const model=$('#resultModel').value,shown=results.filter(r=>!model||r.model===model);
 const value=v=>v==null?'—':num(v);
 parkLoad();
 if(!shown.some(r=>openResults.has(r.id)))openResults.clear();
 let open=null;
 $('#resultRows').replaceChildren(...pinnedFirst(shown).map(r=>{
  const row=el('tr'),extra=[];
  if(r.ttft_ms!=null)extra.push(`TTFT ${num(r.ttft_ms)} ms`);
  if(r.tpot_ms!=null)extra.push(`TPOT ${num(r.tpot_ms)} ms`);
  if(r.rtf!=null)extra.push(`RTF ${num(r.rtf)}`);
  if(r.status!=='done')extra.push(`${states[r.status]||r.status}${r.problem?' · '+r.problem:''}`);
  for(const cell of [new Date(r.time+resultSkew).toLocaleString('zh-CN',{hour12:false}),
   `${r.model.replace('BAAI/','')} · ${r.precision.replace(' mixed IR','')}`,`${r.engine} · ${deviceName(r.device)}`,
   settingText(r.settings)||'—',
   `${testNames[r.test]||r.test} ×${r.parallel}${r.duration_s?` · ${r.duration_s} s`:''}`,
   `${count(r.ok)} / ${count(r.failed)}`,value(r.p50_ms),value(r.p95_ms),value(r.rps),
   r.rate==null?'—':`${num(r.rate)} ${r.rate_unit}/s`,extra.join(' · ')||'—'])row.append(el('td',cell));
  // The first cell carries the record's name and its buttons.
  const stamp=row.firstChild.textContent,tools=el('span','','recordTools');
  tools.append(...recordTools(r.label||stamp,r.pinned,recordActions('test',r,stamp)));
  row.firstChild.replaceChildren(...r.label?[el('b',r.label)]:[],el('span',stamp),tools);
  if(r.failed>0||r.status!=='done')row.className='issue';
  const detail=el('tr',''),cell=el('td',''),shownNow=openResults.has(r.id);
  cell.colSpan=11;detail.className='resultDetail';detail.append(cell);detail.hidden=!shownNow;
  row.setAttribute('aria-expanded',shownNow);row.firstChild.dataset.mark=shownNow?'▾':'▸';
  if(shownNow){
   const host=el('div','','resultOpen'),bar=el('div','','resultBar');
   // the task record, and with it the curves, is kept for the newest 50 tests and the pinned ones
   if(jobs.some(j=>j.id===r.id)){
    const save=el('button','下载 JSON');save.type='button';
    save.onclick=async()=>{try{downloadJob((await post('export',{id:r.id})).job)}catch(e){error(e)}};
    bar.append(save);
   }else bar.append(el('small','这条记录较早，只保留了指标，没有负载曲线和 JSON。'));
   host.append(resultDetail(r),bar);cell.append(host);
   open={host,row,r,title:r.label||`单模型测速 · ${r.model.replace('BAAI/','')} · ${r.id.slice(0,6)}`,kept:jobs.some(j=>j.id===r.id)};
  }
  row.tabIndex=0;row.title='点击查看详情和负载曲线';
  row.onclick=()=>{
   const was=openResults.has(r.id);openResults.clear();if(!was)openResults.add(r.id);
   resultTable();
   const again=$(`#resultRows tr[data-id="${r.id}"]`);again.focus({preventScroll:true});again.scrollIntoView({block:'nearest'});
   if(was)historyTools();
  };
  row.dataset.id=r.id;
  row.onkeydown=e=>{if(e.target===row&&(e.key==='Enter'||e.key===' ')){e.preventDefault();row.onclick()}};
  return [row,detail];
 }).flat());
 if(open){
  // the table scrolls sideways; what is opened keeps to the width in view
  open.host.style.width=$('#resultRows').closest('.scroll').clientWidth-24+'px';
  if(open.kept)showLoad('task',open.r.id,open.title,false,open.host);
 }
 if(!shown.length){const row=el('tr'),cell=el('td','暂无记录 / No results yet');cell.colSpan=11;row.append(cell);$('#resultRows').append(row)}
}
function historyList(id){
 const history=$('#history');
 const items=[...jobs.filter(j=>['ask','bench'].includes(j.kind)),
  ...buildRecords().map(r=>({id:'run:'+r.ts,kind:'build',status:r.status,ts:r.ts,pinned:r.pinned,label:r.name}))].sort((a,b)=>(b.ts||0)-(a.ts||0));
 history.replaceChildren(new Option(items.length?'选择记录 / Select result':'本次会话没有记录 / No records',''),...pinnedFirst(items).map(j=>new Option(`${j.pinned?'📌 ':''}${j.label?j.label+' · ':''}${j.ts?new Date(j.ts).toLocaleString()+' · ':''}${kindNames[j.kind]} · ${states[j.status]||j.status}${j.kind==='build'?'':` · ${j.id.slice(0,6)}`}`,j.id)));
 if(id&&items.some(j=>j.id===id))history.value=id;
 historyTools();
 return pinnedFirst(items);
}
function downloadJob(job){
 const a=el('a','');a.download=`${job.kind}-${job.id}.json`;
 a.href=URL.createObjectURL(new Blob([JSON.stringify(job)],{type:'application/json'}));
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
function encoded(file){
 return new Promise((resolve,reject)=>{
  const reader=new FileReader();reader.onerror=()=>reject(Error('文件读取失败'));
  reader.onload=()=>resolve(reader.result.split(',')[1]);reader.readAsDataURL(file);
 });
}
async function start(kind,role,timed=false,probe){
 if(kind==='probe'&&!probe&&current&&Object.keys(current.route).some(k=>current.route[k]!==route()[k])){
  error(Error('请先返回当前配置或复制历史配置 / Back to current first'));return;
 }
 if(probe){probeResults.delete(probe.s.id);say(probe.s.id,'测试中 / Testing…')}
 busy(true);$('#stop').disabled=true;$('#error').textContent='';
 $('#nodeError').textContent='';
 try{
  const data={kind,route:route()};
  if(probe){
   for(const key of llm.includes(role)?llm:[role])data.route[key]=probe.s.choice;
   if($('#serviceInput').value)data.input=$('#serviceInput').value;
  }
  if(kind!=='probe'){
   const step=steps.online;
   if(!step.prepared||step.until<=Date.now())throw Error('准备已失效 / Prepare again');
   data.prepared=step.prepared;
  }
  if(timed){
   const input=$(probe?'#serviceDuration':'#duration');
   if(!input.validity.valid)throw Error(invalidDuration);
   data.duration_s=input.valueAsNumber;
   data.mode=probe?.metric||$('#metric').value;
   data.parallel=data.mode==='latency'?1:probe?.n??+$('#workers').value;
  }
  if(kind==='probe')data.role=role;
  else{
   const bench=kind==='bench',audio=$('#onlineMode').value==='audio',wav=audio&&$('#wav').files[0];
   if(audio&&!wav)throw Error('请选择录音 / Select WAV');
   // more in flight than requests would not mean anything
   if(bench&&$('#total').validity.valid&&+$('#total').value<+$('#parallel').value)$('#total').value=$('#parallel').value;
   if(bench&&!($('#parallel').validity.valid&&$('#total').validity.valid&&+$('#parallel').value&&+$('#total').value>=+$('#parallel').value))
    throw Error('并发数 1–64，总请求数 1–256 / Check bench numbers');
   if(kind==='ask'&&chat&&chat.index===$('#index').value)data.follow=chat.id;
   Object.assign(data,{question:audio?'语音提问 / Audio':$('#q').value,index:$('#index').value,total:bench?+$('#total').value:1,
    parallel:bench?+$('#parallel').value:1,warm:0});
   if(wav){if(wav.size>1000000)throw Error('WAV 过大');data.wav=await encoded(wav)}
  }
  const {id}=await post('start',data);
  await watch(id,probe?.s,true);
 }catch(e){
  if(probe)say(probe.s.id,e.message,true);
  if(e.message.includes('Prepare again'))steps.online.prepared=null;
  busy(false);error(e)
 }
}
// Typed text becomes the clip of the speech input, made on the machine itself (CPU).
async function speak(){
 const text=$('#ttsText').value.trim()||$('#q').value.trim(),state=$('#ttsState'),button=$('#ttsMake');
 if(!text||button.disabled)return;
 button.disabled=true;state.classList.remove('bad');state.textContent='正在生成… / Generating';
 try{
  const {wav,seconds}=await post('tts',{text});
  const bytes=Uint8Array.from(atob(wav),c=>c.charCodeAt(0)),file=new File([bytes],'speech.wav',{type:'audio/wav'});
  const files=new DataTransfer();files.items.add(file);$('#wav').files=files.files;
  const audio=$('#ttsAudio');if(audio.src)URL.revokeObjectURL(audio.src);
  audio.src=URL.createObjectURL(file);audio.hidden=false;
  state.textContent=`已生成 ${seconds.toFixed(1)} 秒语音，并设为本次输入：“${text}”`;
  syncSteps();
 }catch(e){state.textContent=e.message;state.classList.add('bad')}
 finally{button.disabled=false}
}
// The hub lists the platforms; each one serves this same page on its own port.
async function platforms(){
 for(const node of document.querySelectorAll('[data-site]'))node.textContent=site[node.dataset.site];
 if(!site.hub_port)return;
 const host=`${location.protocol}//${location.hostname}`,hub=`${host}:${site.hub_port}`,bar=$('#platforms');
 const tag=(name,href,current)=>{
  const a=el('a',name);a.href=href;
  if(current)a.setAttribute('aria-current','page');
  return a;
 };
 // Reserve the row at once, so the page does not move when the list arrives.
 bar.replaceChildren(tag(site.name,'#',true));bar.hidden=false;
 try{
  const list=await (await fetch(hub+'/platforms',{signal:AbortSignal.timeout(5000)})).json();
  const add=tag('＋ 添加 / Add',hub+'/');add.className='add';
  const models=tag('模型配置 / Models',hub+'/config');models.className='add';
  bar.replaceChildren(...list.map(p=>tag(p.name,`${host}:${p.port}/`,p.name===site.name)),add,models);
  sortable(bar,hub);
 }catch{}
}
// Drag a platform tag to reorder; the hub keeps the order for every page and visitor.
function sortable(bar,hub){
 let dragged=null,before='';
 const tags=()=>[...bar.querySelectorAll('a:not(.add)')],names=()=>tags().map(a=>a.textContent);
 for(const a of tags()){
  a.draggable=true;a.title='拖动排序 / Drag to reorder';
  a.ondragstart=e=>{dragged=a;before=names().join('\n');e.dataTransfer.effectAllowed='move';e.dataTransfer.setData('text/plain',a.textContent)};
  a.ondragend=async()=>{
   dragged=null;
   if(names().join('\n')===before)return;
   try{
    const r=await fetch(hub+'/order',{method:'POST',headers:{'Content-Type':'application/json','X-Campus-UI':'1'},body:JSON.stringify({names:names()})});
    if(!r.ok)throw Error();
   }catch{platforms()}  // Not saved: show the order the hub still has.
  };
 }
 bar.ondragover=e=>{
  if(!dragged)return;
  e.preventDefault();
  const over=e.target.closest('a:not(.add)');
  if(!over||over===dragged)return;
  const box=over.getBoundingClientRect();
  bar.insertBefore(dragged,e.clientX<box.left+box.width/2?over:over.nextSibling);
 };
 bar.ondrop=e=>e.preventDefault();
}
async function init(){
 platforms();machine().catch(()=>{});
 $('#reportLinks').hidden=!report;busy(true);info=await post('session');token=sessionStorage.workspace=info.token;
 setupEditor();routes();indexes(info.indexes);
 $('#checkServices').onclick=refreshServices;
 $('#serviceDuration').oninput=endpointView; $('#serviceRole').onchange=e=>{testDocView(e.target.value);inputView()};
 $('#serviceInput').onchange=e=>{
  chosenInput[$('#serviceRole').value]=e.target.value;localStorage.setItem('testInput',JSON.stringify(chosenInput));inputView();
 };
 $('#inputUpload').onclick=()=>$('#inputFile').click();
 $('#inputFile').onchange=e=>{
  const file=e.target.files[0];e.target.value='';
  if(file)changeInput(async folder=>{
   const [name,blob]=await converted(folder,file);
   return {name,data:await encoded(blob)};
  });
 };
 $('#inputDelete').onclick=()=>{
  const name=$('#serviceInput').value;
  if(confirm(`删除上传的文件 ${name}？所有访问者都将看不到它。`))changeInput(async()=>({name}));
 };
 loadInputs();
 for(const action of ['Start','Stop','Warm'])$('#service'+action).onclick=()=>serviceAction(action.toLowerCase());
 $('#serviceQuick').onclick=()=>serviceProbe();
 $('#serviceLatency').onclick=()=>serviceProbe('latency');
 $('#serviceThroughput').onclick=()=>serviceProbe('throughput');
 for(let n=1;n<=info.limit;n++)$('#serviceN').add(new Option(n,n));
 $('#resumeDraft').onclick=$('#draft').onclick=describe;
 for(const side of ['offline','online']){
  $('#'+side+'Preview').onclick=()=>prepare(side,'preview');
  $('#'+side+'Trial').onclick=()=>prepare(side,'trial');
  $('#'+side+'Warm').onclick=()=>prepare(side,'prepare');
 }
 $('#onlineRun').onclick=()=>start($('#onlineKind').value);
 $('#offlineKind').onchange=syncSteps;
 $('#onlineKind').onchange=()=>{
  const bench=$('#onlineKind').value==='bench';$('#benchOptions').hidden=!bench;
  $('#onlineRun').textContent=bench?'执行基准 / Bench':'执行问答 / Ask';chatView();syncSteps();
 };
 $('#onlineMode').onchange=()=>{
  $('#audioOptions').hidden=$('#onlineMode').value==='text';$('#q').hidden=!$('#audioOptions').hidden;syncSteps();
 };
 for(const id of ['index','wav'])$('#'+id).onchange=()=>{if(id==='index'){if(chat&&chat.index!==$('#index').value)newChat();if(!current)flow(online)}syncSteps()};
 $('#newChat').onclick=newChat;
 $('#ttsMake').onclick=speak;
 $('#ttsText').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();speak()}};
 // a file picked by hand replaces the generated clip, so its player goes away
 $('#wav').addEventListener('change',e=>{if(e.isTrusted){$('#ttsAudio').hidden=true;$('#ttsState').textContent=''}});
 $('#q').oninput=syncSteps;
 // Sampling and status queries cost the machine CPU, so a measurement can pause both.
 $('#autoRefresh').onchange=async e=>{
  const pause=!e.target.checked;
  try{setPaused((await post('sampling',{paused:pause})).paused)}
  catch(err){e.target.checked=pause;error(err)}
 };
 refreshServices();setInterval(()=>{if(!paused)refreshServices()},10000);setInterval(syncSteps,1000);
 $('#refresh').onclick=async()=>{
  busy(true);$('#stop').disabled=true;$('#live').textContent='刷新 / Discovering';
  try{
   const saved={...draftRoute};info=await post('refresh');routes(saved);
   for(const [side,step] of Object.entries(steps)){
    if(step.prepared&&!info.prepared?.includes(step.prepared)){
     Object.assign(step,{prepared:null,preview:null});
     $('#'+side+'Prep').textContent='模型变化 · 请重新预热 / Warm again';
     $('#'+side+'Selection').replaceChildren();
    }
   }
   refreshServices();
  }
  catch(e){error(e)}finally{busy(false)}
 };
 for(let n=1;n<=info.limit;n++)$('#workers').add(new Option(n,n));
 $('#metric').onchange=()=>{
  const single=$('#metric').value==='latency';
  $('#workers').disabled=single;$('#workers').value=single?1:Math.min(2,info.limit);
 };
 $('#resultModel').onchange=resultTable;$('#resultReload').onclick=loadResults;loadResults();
 $('#history').onchange=e=>{if(openResults.size){openResults.clear();resultTable()}const value=e.target.value;
  if(value.startsWith('run:')){if(current)describe();e.target.value=value;historyTools()}
  else{historyTools();if(value)watch(value);else describe()}};
 $('#stop').onclick=()=>{if(current)post('stop',{id:current.id}).catch(error)};
 $('#export').onclick=async()=>{
  try{
   const run=buildRecords().find(r=>'run:'+r.ts===$('#history').value);
   if(run){downloadJob({...run,kind:'build',id:run.ts});return}
   downloadJob((await post('export',{id:(current||retained).id})).job);
  }catch(e){error(e)}
 };
 jobs=info.jobs;
 // Only a task still running takes 02 over; finished ones wait in the history list, so 02 opens ready to configure.
 if(jobs[0]?.status==='running')await watch(jobs[0].id,null,false,true);else{historyList();busy(false)}
}
const fmt=n=>Number.isFinite(n)?num(n):'N/A';
const clock=t=>new Date(t).toLocaleTimeString('en-GB',{hour12:false});
let cursor=null,windowData;
// Bus 00 holds the integrated GPU; any other GPU is a discrete card.
const integrated=p=>!!p.pci&&p.pci.startsWith('0000:00:'),discrete=p=>!!p.pci&&!integrated(p);
const host=p=>p.source==='cpu',npu=p=>p.source==='npu';
// One block per piece of hardware, each headed by the device it measures.
// Each hardware card folds away by its title; this browser remembers which ones.
const folded=new Set(JSON.parse(localStorage.getItem('foldedCards')||'[]'));
// How many charts sit side by side; the panel widens with it. This browser remembers the choice.
function loadLayout(){
 const columns=['1','2','3'].includes(localStorage.loadColumns)?localStorage.loadColumns:'2';
 $('#loadCols').value=columns;
 $('main').dataset.loadCols=columns;
 $('aside').style.setProperty('--load-cols',columns);
}
$('#loadCols').onchange=()=>{localStorage.loadColumns=$('#loadCols').value;loadLayout();if(windowData)plots()};
loadLayout();
// The whole panel folds to a strip, giving the page its width; this browser remembers it.
function loadFold(){
 const folded=localStorage.loadCollapsed==='1',button=$('#loadFold');
 $('aside').classList.toggle('collapsed',folded);
 $('main').toggleAttribute('data-load-folded',folded);
 button.textContent=folded?'展开实时负载':'收起';
 button.setAttribute('aria-expanded',!folded);
}
$('#loadFold').onclick=()=>{
 localStorage.loadCollapsed=localStorage.loadCollapsed==='1'?'':'1';loadFold();
 if(windowData)plots();  // a chart that was hidden has no size until now
};
loadFold();
const groups=Object.fromEntries([['cpu','CPU',site.cpu_short],['mem','系统内存',''],['igpu','核显',site.igpu],['npu','NPU',''],['dgpu','独显',site.dgpu]].map(([key,title,device])=>{
 const box=el('div','','hardware'),head=el('h3',title),body=el('div','','charts');
 box.dataset.hw=key;if(device&&device!==title)head.append(el('small',device));
 if(key==='igpu')head.append(el('small',' · 内存含在系统内存中'));
 box.append(head,body);$('#plots').append(box);
 head.tabIndex=0;head.setAttribute('role','button');
 const show=()=>{box.classList.toggle('folded',folded.has(key));head.setAttribute('aria-expanded',!folded.has(key))};
 head.onclick=()=>{
  if(!folded.delete(key))folded.add(key);
  localStorage.setItem('foldedCards',JSON.stringify([...folded]));show();
  if(windowData)plots();  // a chart that was hidden has no size until now
 };
 head.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();head.click()}};
 show();
 return [key,{title,box,body}];
}));
const charts=[
 {hw:'cpu',name:'P 核',color:'#58f4c1',filter:host,value:p=>p.P.percent,group:'P',gap:500},
 {hw:'cpu',name:'E 核',color:'#83baff',filter:host,value:p=>p.E.percent,group:'E',gap:500},
 {hw:'cpu',name:'LP-E 核',color:'#c7b8ff',filter:host,value:p=>p.LPE?.percent,group:'LPE',gap:500},
 {hw:'igpu',name:'利用率',color:'#ffd060',filter:integrated,value:p=>p.percent},
 {hw:'npu',name:'利用率',color:'#8ee6ff',filter:npu,value:p=>p.percent},
 {hw:'npu',name:'占用内存',color:'#ffc2d8',filter:npu,value:p=>p.mb,unit:'MB'},
 {hw:'dgpu',name:'利用率',color:'#ff96d2',filter:discrete,value:p=>p.percent},
 {hw:'mem',name:'占用',color:'#c9f27a',filter:host,value:p=>p.ram_gb,unit:'GB',total:p=>p.ram_total_gb,gap:500},
 {hw:'mem',name:'带宽 读/写',color:'#7ad7ff',filter:p=>p.source==='dram',value:p=>p.read,second:p=>p.write,unit:'GB/s',gap:500},
 {hw:'igpu',name:'已分配内存',color:'#ffb27a',filter:integrated,value:p=>p.gb,unit:'GB',shared:true},
 {hw:'dgpu',name:'显存',color:'#d3a6ff',filter:discrete,value:p=>p.gb,unit:'GB',total:p=>p.total_gb},
 {hw:'dgpu',name:'显存带宽 读/写',color:'#ff9d9d',filter:discrete,value:p=>p.read,second:p=>p.write,unit:'GB/s'},
 {hw:'cpu',name:'P 核频率',color:'#58f4c1',filter:host,value:p=>p.P?.mhz,core:'P',unit:'MHz',gap:500},
 {hw:'cpu',name:'E 核频率',color:'#83baff',filter:host,value:p=>p.E?.mhz,core:'E',unit:'MHz',gap:500},
 {hw:'cpu',name:'LP-E 核频率',color:'#c7b8ff',filter:host,value:p=>p.LPE?.mhz,core:'LPE',unit:'MHz',gap:500},
 {hw:'igpu',name:'频率',color:'#ffd060',filter:integrated,value:p=>p.mhz,unit:'MHz'},
 {hw:'npu',name:'频率',color:'#8ee6ff',filter:npu,value:p=>p.mhz,unit:'MHz'},
 {hw:'dgpu',name:'频率',color:'#ff96d2',filter:discrete,value:p=>p.mhz,unit:'MHz'}
].map(chart=>{
 const fig=el('figure',''),caption=el('figcaption',''),legend=el('span',chart.name),reading=el('strong',''),canvas=el('canvas','');
 caption.append(legend);
 reading.style.color=chart.color;caption.append(reading);fig.append(caption,canvas);groups[chart.hw].body.append(fig);
 canvas.ariaLabel=`${groups[chart.hw].title} ${chart.name}`;
 return {unit:'%',gap:2200,...chart,fig,canvas,reading,legend};
});
// With several cards each chart draws one line per card, listed again as text below.
const cardColors=['#ff96d2','#ffd060','#58f4c1','#83baff','#ff9d9d','#c9f27a','#d3a6ff','#8ee6ff'];
const cardList=el('div','','cards');groups.dgpu.box.append(cardList);
function surface(canvas,now){
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
 canvas.width=w*dpr;canvas.height=h*dpr;
 const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
 const x=t=>29+(w-34)*(1+(t-now)/30000);
 if(cursor!=null){ctx.fillStyle='#ffffff80';ctx.fillRect(x(cursor),0,1,h)}
 return {ctx,x,w,h};
}
function plots(){
 if($('aside').classList.contains('collapsed'))return;
 const {now,points}=windowData;
 const target=cursor??now;
 const ramTotal=points.findLast(p=>p.ram_total_gb)?.ram_total_gb;
 // Hide the card charts on a platform whose samples only name an integrated GPU.
 const cardless=points.some(p=>p.pci)&&!points.some(discrete);
 groups.dgpu.box.hidden=cardless;
 groups.igpu.box.hidden=points.some(p=>p.pci)&&!points.some(integrated);
 const cards=[...new Set(points.filter(discrete).map(p=>p.pci))].sort(),many=cards.length>1;
 const cardModel=points.findLast(p=>discrete(p)&&p.name)?.name||site.dgpu;
 groups.dgpu.box.querySelector('h3').replaceChildren('独显',el('small',cardModel+(many?' × '+cards.length:'')));
 const cores=points.findLast(host);
 // Only machines with an NPU send its samples.
 groups.npu.box.hidden=!points.some(npu);
 for(const {canvas,color,value,second,filter,reading,gap,legend,name,group,unit,shared,total,hw,fig,core} of charts){
  // A core type this processor does not have gets no chart.
  if(group||core)fig.hidden=!!cores&&!cores[group||core]?.capacity;
  if(groups[hw].box.hidden||folded.has(hw)||fig.hidden)continue;
  const {ctx,x,w}=surface(canvas,now),rows=points.filter(filter);
  const peak=()=>Math.max(1,...rows.map(p=>Math.max(value(p)||0,second?.(p)||0)));
  // Capacity where it is known, otherwise the peak rounded up.
  const size=unit==='GB'?(shared?ramTotal:rows.map(total).findLast(v=>v)):null;
  // The most the figure can reach, where the machine or the product sheet says.
  const limits=detected.limits||{};
  const top=unit==='MHz'?(core?limits.cpu_mhz?.[core]:limits[hw+'_mhz']):null;
  const band=unit==='GB/s'?(hw==='mem'?limits.dram_gbs:limits.dgpu_gbs):null;
  const max=group?rows.at(-1)?.[group]?.capacity:unit==='%'?100:top?Math.max(top,peak()):size||(unit==='GB'?8:unit==='MHz'?1000:5)*Math.ceil(peak()/(unit==='GB'?8:unit==='MHz'?1000:5));
  // One line each: capacities and limits are those of all cards, like the figure beside them.
  const all=hw==='dgpu'&&many?cards.length:1;
  legend.textContent=group?`${name} Σ · ${max?'0–'+num(max)+'%':'N/A'}`:unit==='%'?name+' · 0–100%':
   size?`${name} · 共 ${fmt(size*all)} GB`:top?`${name} · 上限 ${fmt(top)}`:
   band?`${name} ${unit} · 上限 ${fmt(band*all)}`:`${name} · ${unit}`;
  // A bandwidth caption is too long for half a column, so its chart takes the whole row.
  fig.classList.toggle('band',!!band);
  fig.title=top?(core?'这类核心的最高睿频（单核能达到的值，多核满载时通常低于它）':'驱动给出的最高频率'):
   band?(hw==='mem'?'按内存位宽 × 速率算出的理论值，读和写合计不超过它':'产品规格值（系统不提供），每卡读和写合计不超过它'+(many?'；这里是两张卡合计':'')):'';
  if(!max){reading.textContent=rows.length?'N/A':'断流';continue}
  ctx.font='10px system-ui';ctx.fillStyle='#c1d7e9';
  for(const v of [0,max/2,max]){
   const y=49-42*v/max;
   ctx.fillText(num(v),1,y+3);ctx.fillRect(29,y,w-34,.25);
  }
  ctx.fillText('−30s',29,66);ctx.fillText('−15s',x(now-15000)-10,66);ctx.fillText('0s',w-16,66);
  // A bandwidth limit is drawn once the axis reaches it; far below it, the caption has to do.
  if(band&&band<=max){ctx.save();ctx.strokeStyle='#ff6b6b';ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(29,49-42*band/max);ctx.lineTo(w-5,49-42*band/max);ctx.stroke();ctx.restore()}
  ctx.lineWidth=1.2;
  const lines=hw==='dgpu'&&many?cards.map(c=>rows.filter(p=>p.pci===c)):[rows];
  const nearest=lines.map((line,i)=>{
   let near;
   ctx.strokeStyle=lines.length>1?cardColors[i%8]:color;
   // The second series (write) is drawn dashed over the first (read).
   for(const [read,style,alpha] of [[value,[],1],...(second?[[second,[4,3],.6]]:[])]){
    let prev;ctx.globalAlpha=alpha;ctx.setLineDash(style);ctx.beginPath();
    for(const p of line){
     if(!near||Math.abs(p.ts-target)<Math.abs(near.ts-target))near=p;
     if(read(p)==null||(group&&p[group]?.capacity!==max)){prev=null;continue}
     const px=x(p.ts),y=49-42*read(p)/max;
     if(!prev||p.ts-prev.ts>gap)ctx.moveTo(px,y);else ctx.lineTo(px,y);
     prev=p;
    }
    ctx.stroke();
   }
   return near&&Math.abs(target-near.ts)<=gap?near:null;
  });
  ctx.globalAlpha=1;
  const silent=nearest.every(p=>!p);
  // Over several cards: mean utilization and clock, summed memory and bandwidth.
  const mean=unit==='%'||unit==='MHz';
  const combine=read=>{
   const values=nearest.map(p=>p&&read(p));
   if(values.some(v=>v==null))return null;
   const sum=values.reduce((a,b)=>a+b,0);
   return mean?sum/values.length:sum;
  };
  const show=read=>combine(read)==null?'N/A':fmt(combine(read));
  // Next to a capacity, say that the figure is what is in use.
  const prefix=size?'已用 ':lines.length>1&&!band?(mean?'均 ':'合计 '):'';
  // Bandwidth counters that the host does not expose are unavailable, not zero.
  reading.textContent=silent?(second?'N/A':'断流'):second?`${prefix}${show(value)} / ${show(second)}`:
   combine(value)==null?'N/A':prefix+show(value)+(unit==='%'?'%':' '+unit);
  if(group&&nearest[0]&&nearest[0][group]?.capacity!==max)reading.textContent='N/A';
 }
 cardList.replaceChildren(...(many?cards:[]).map((pci,i)=>{
  const p=points.findLast(q=>q.pci===pci&&q.ts<=target+1100);
  const row=el('div',`${cardName(i)} · ${pci.slice(5,7)}　${fmt(p?.percent)}% · ${fmt(p?.gb)} / ${fmt(p?.total_gb)} GB · ${fmt(p?.read)} / ${fmt(p?.write)} GB/s · ${fmt(p?.mhz)} MHz`);
  row.style.color=cardColors[i%8];return row;
 }));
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
 const cpu=last(host),u=last(integrated),b=last(discrete),n=last(npu),ram=last(p=>p.source==='dram');
 $('#totals').textContent=['P','E','LPE'].filter(k=>!cpu||cpu[k]?.capacity).map(k=>`${k} Σ ${fmt(cpu?.[k].percent)}% / ${val(cpu?.[k].capacity)}%`).join(' · ');
 $('#sampleClock').textContent=cpu?`更新 ${clock(cpu.ts)} · 原始采样 / Live`:'CPU 断流 · No signal';
 $('#freq').textContent=[['P 核',cpu?.P,cpu],['E 核',cpu?.E,cpu],...(cpu?.LPE?.capacity?[['LP-E 核',cpu.LPE,cpu]]:[]),['核显',u,u],['独显',b,b],...(n?[['NPU',n,n]]:[])]
  .map(([name,d,p])=>`${name}　${fmt(d?.mhz)} MHz · ${fmt(p?.interval_ms)} ms`).join('\n');
 const total=ram?.read!=null&&ram.write!=null?ram.read+ram.write:null;
 $('#numbers').textContent=[`DRAM 总计 ${fmt(total)} GB/s`,...[['DRAM',ram],['核显',u],['独显',b]].map(([name,p])=>
  `${name} 读 / 写　${fmt(p?.read)} / ${fmt(p?.write)}`+(name==='DRAM'?'':`\nPCIe RX / TX　${fmt(p?.rx)} / ${fmt(p?.tx)}`))].join('\n');
 $('#cores').replaceChildren(...(cpu?.cores||[]).map(c=>el('div',`${c.kind}[${c.ids}] ${fmt(c.percent)}% · ${fmt(c.mhz)}`)));
 plots();
}
// The last 30 s of samples, so that each request only brings what is new and a lost one clears nothing.
let feed={points:[]},missed=false;
const recent=(points,now)=>points.filter(p=>p.ts>=now-30000);
async function refresh(){
 try{
  let data;
  // only a lost request is forgiven here: a fault in drawing has to show as one
  try{
   // Asking again for the last second catches rows another collector wrote late. After a lost
   // request all 30 s are asked for again, which also brings rows that were later still.
   const since=!missed&&feed.points.length?feed.points.reduce((a,p)=>Math.max(a,p.ts),0)-1000:null;
   // All 30 s take a slow link longer than the second since the last.
   const r=await fetch(since==null?'/samples':`/samples?since=${since}`,{signal:AbortSignal.timeout(since==null?20000:3500)});if(!r.ok)throw Error();
   data=await r.json();
  }catch{}
  missed=!data;
  if(data)setPaused(!!data.paused);
  // The curves stay as they were while nothing is being collected.
  if(paused)return;
  if(data){
   const kept=data.since==null?[]:feed.points.filter(p=>p.ts<=data.since);
   feed={now:data.now,at:performance.now(),points:recent(kept.concat(data.points),data.now)};
   resources(feed);
  }else{
   // the server's clock, carried on from its last answer
   const now=feed.at==null?Date.now():feed.now+Math.round(performance.now()-feed.at);
   resources({now,points:recent(feed.points,now)});
  }
 }
 finally{setTimeout(refresh,paused?2000:1000)}
}
// The chosen length of the metrics download is remembered in this browser.
const exportMinutes=$('#metricsExport input');
exportMinutes.value=localStorage.getItem('exportMinutes')||5;
exportMinutes.onchange=()=>{if(exportMinutes.checkValidity())localStorage.setItem('exportMinutes',exportMinutes.value)};
// Nothing asynchronous starts until every script has run: an answer that came back sooner would
// reach functions and state that a later script has yet to define.
const whenLoaded=start=>addEventListener('DOMContentLoaded',start);
if(samples){$('aside').hidden=false;whenLoaded(refresh)}
// The strip's thin bar: the build's or the single-model test's share done, or a sweep for a task that has none.
function progressView(){
 const bar=$('#taskProgress'),build=$('#libProgress'),test=!$('#runPanel').hidden&&!$('#stop').disabled;
 const source=!build.hidden?build:test?$('#probeProgress'):null;
 bar.hidden=!source&&$('#stop').disabled;
 if(source?.hasAttribute('value')){bar.max=source.max;bar.value=source.value}else bar.removeAttribute('value');
 $('#barNote').textContent=build.hidden?'':`${$('#libState').textContent}${build.hasAttribute('value')?` · ${count(build.value)} / ${count(build.max)}`:''}`;
}
const barChanged=new MutationObserver(progressView);
for(const id of ['libProgress','probeProgress','runPanel','stop','libState'])barChanged.observe($('#'+id),{attributes:true,childList:true});
// The sticky rows stack under each other at whatever height they currently have.
const stickyRows=new ResizeObserver(()=>{
 const chips=$('#platforms').offsetHeight,root=document.documentElement.style;
 root.setProperty('--chips',chips+'px');root.setProperty('--head-top',chips+$('#overview').offsetHeight+'px');
});
for(const id of ['platforms','overview'])stickyRows.observe($('#'+id));
// Every card folds at its title; which ones are folded is remembered in this browser.
const foldedSections=new Set((()=>{try{return JSON.parse(localStorage.foldedSections)}catch{return []}})());
function fold(card,on){
 card.classList.toggle('collapsed',on);card.querySelector('h2').setAttribute('aria-expanded',!on);
 foldedSections[on?'add':'delete'](card.id);localStorage.foldedSections=JSON.stringify([...foldedSections]);
}
// A link into a folded card opens it first.
function unfold(node){const card=node.closest('section.collapsed');if(card)fold(card,false)}
for(const card of document.querySelectorAll('main section[id]')){
 const title=card.querySelector('h2');let head=title;
 while(head.parentNode!==card)head=head.parentNode;
 head.classList.add('foldHead');title.classList.add('foldTitle');
 title.tabIndex=0;title.setAttribute('role','button');title.title='点击折叠或展开 / Fold';
 title.onclick=()=>fold(card,!card.classList.contains('collapsed'));
 title.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();title.onclick()}};
 fold(card,foldedSections.has(card.id));
}
// The result tables of 03 fold one by one at their own headings; each takes what follows it up to the next.
for(const [name,selector] of [['perf','#libPerfBox>h3'],['kind','#libKindBox>h3'],['load','#libLoadBox>h3'],['compare','#libCompareBox>h3']]){
 const title=$(selector),key='lib-'+name,body=[];
 for(let n=title.nextElementSibling;n&&!n.querySelector('h3');n=n.nextElementSibling)body.push(n);
 const show=on=>{
  title.parentNode.classList.toggle('collapsedBlock',on);title.setAttribute('aria-expanded',!on);
  for(const n of body)n.classList.toggle('foldedAway',on);
  foldedSections[on?'add':'delete'](key);localStorage.foldedSections=JSON.stringify([...foldedSections]);
 };
 title.classList.add('foldTitle');title.tabIndex=0;title.setAttribute('role','button');title.title='点击折叠或展开 / Fold';
 title.onclick=()=>show(!foldedSections.has(key));
 title.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();title.onclick()}};
 show(foldedSections.has(key));
}
whenLoaded(()=>init().catch(error));
