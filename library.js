'use strict';
// Dataset libraries: pick folders on the test machine, build, search words or a picture.
// Uses the helpers and the draft route of workbench.js, which loads first.
(()=>{
const imageRoles=['siglip','siglip_int8'],buildRoles=['det','rec','doc'];
const pipelineNames={plain:'纯文本',textpdf:'文本 PDF',multimodal:'多模态',text:'文本型（旧）',light:'轻量多模态（旧）'};
const pipelines=['plain','textpdf','multimodal'];
const pipeline=()=>$('#libPipeline').value;
// 'light' and 'text' are only met in what was made before; neither can be built any more.
const hasImage=p=>p==='multimodal'||p==='light';
const ocrImpls={plain:[],textpdf:['official','own'],multimodal:['vl','vlov']};
// The two Qwen3-VL services of the multimodal pipeline, as picked in 02.
const vlEmbed=()=>chainService('vl_embedding'),vlRank=()=>chainService('vl_rerank');
const imagePick=()=>chainService('image');
let multimodalLabel='';
const pdfMode=()=>$('#libPdf').value;
const pdfName=r=>r.pipeline==='plain'?'不处理 PDF':r.ocr_used===false?'本次无 PDF':r.impl==='none'?'只读文字层':r.pdf==='ocr'?'全部 OCR':'优先文字层';
const chunking=()=>$('#libChunk').value;
const chunkName=r=>r.chunking==='merge'?'合并短段落':'不合并';
const sizeOf=r=>[r.size??400,r.overlap??40];
const cutName=r=>sizeOf(r).join(' / ');
const stdKinds=[['std_doc_ori','文档方向分类','Doc orientation'],['std_unwarp','扭曲矫正','Unwarping'],['std_det','文字检测','Detection'],['std_line_ori','行方向分类','Line orientation'],['std_rec','文字识别','Recognition']];
const impl=()=>pipeline()==='plain'?'none':$('#libImpl').value,official=()=>impl()==='official';
const implNames={official:'PP-OCRv5 · PaddleOCR 官方流程',own:'PP-OCRv5 · 本项目流程',vl:'PaddleOCR-VL 1.8 · PaddleOCR 官方流程',vlov:'PaddleOCR-VL 1.8 · OpenVINO 优化流程（zhaohb）',none:'不使用 OCR'};
const noOcr=()=>impl()==='none';
const implName=v=>implNames[v]||implNames.own;
const isVl=v=>v==='vl'||v==='vlov',vl=()=>isVl(impl());
const wholeRoles={official:'ocr_std',own:'ocr_own',vl:'ocr_vl',vlov:'ocr_vlov'};
const stdService=(kind,device)=>services.find(s=>s.roles.includes(kind)&&s.device===device);
// How an implementation can be deployed on this machine. The official VL pipeline is one process only on
// an integrated GPU; zhaohb's calls its models in-process and cannot be split.
function deployModes(){
 if(noOcr())return [];
 if(impl()==='vlov')return ['whole'];
 if(!vl())return ['whole','split'];
 const one=stdService('ocr_vl','UHD770');
 return [...one?['whole']:[],...stdService('ocr_vl','CPU')||!one?['split']:[]];
}
const deploy=()=>{const modes=deployModes();return modes.includes(localStorage.ocrDeploy)?localStorage.ocrDeploy:modes[0]??null};
const whole=()=>deploy()==='whole',ownSplit=()=>impl()==='own'&&!whole();
const deployName=v=>v===null?'—':v==='whole'?'整条一个服务':'拆分多个模型服务';
const deployLabels={whole:'整条流水线一个服务',split:'拆分成多个模型服务'};
const wholeRole=()=>wholeRoles[impl()];
// The role whose services offer the one device of a whole pipeline.
const deviceRole=()=>whole()?wholeRole():'';
const wholeServices=()=>services.filter(s=>s.roles.includes(deviceRole())&&(impl()!=='vl'||s.device==='UHD770'));
// The recogniser of the split VL pipeline on a device; it has none for the CPU.
const vlRecogniser=device=>device==='B70'?stdService('vllm_ocrvl','B70'):stdService('ocrvl_ov',device);
// The device each step of a split pipeline was given; one never picked follows the whole pipeline's.
let stepDevices={};
try{stepDevices=JSON.parse(localStorage.ocrStepDevices||'{}')}catch{}
function pickDevice(step,devices,order){
 const stored=stepDevices[`${impl()}:${step}`]??localStorage.ocrDevice;
 return [stored,...order,devices[0]].find(d=>devices.includes(d))||'';
}
const cut=()=>({size:+$('#libSize').value,overlap:+$('#libOverlap').value});
const types={text:'文本',pdf:'PDF',image:'图片',other:'不支持',unusable:'空或超过 50 MB'};
const stageNames={warmup:'预热（不计入吞吐）/ Warm-up',parse:'文件解析 / Parse',pdftext:'文字层抽取 / pdftotext',render:'页面渲染 / Render',doc_ori:'↳ 文档方向分类 / Doc orientation',unwarp:'↳ 扭曲矫正 / Unwarping',line_ori:'↳ 行方向分类 / Line orientation',figures:'插图提取 / pdfimages',ocr:'图文识别合计 / OCR total',det:'↳ 文字检测 / Detection',rec:'↳ 文字识别 / Recognition',
 chunk:'分块 / Chunk',doc:'文本向量 / Doc embedding',vlimage:'图片的多模态向量 / VL picture embedding',image:'图像向量 / Image embedding',save:'写索引与元数据 / Index & manifest'};
const stageModel={det:'det',rec:'rec',doc:'doc',vlimage:'vllm_vl_embedding',image:'image'};
// The model behind a stage of one recorded build.
const modelOfStage=(run,key)=>run.pipeline==='multimodal'&&key==='doc'?'vllm_vl_embedding':stageModel[key];
// Stages that run no model: say what does the work instead.
const stdStage={doc_ori:'std_doc_ori',unwarp:'std_unwarp',det:'std_det',line_ori:'std_line_ori',rec:'std_rec'};
const stageTool={parse:'读文件、按类型分流 · Python / pdfinfo · CPU',pdftext:'读取 PDF 文字层 · CPU（不用模型）',
 render:'PDF 页渲染成图，长边 2,000 像素 · CPU',figures:'取出 PDF 内嵌图片 · CPU',ocr:'只处理扫描页；有文字层的页不做 OCR',
 chunk:'按字符切分 ≤400 字，重叠 40 字 · CPU（不用模型）',save:'FAISS + JSON · CPU'};
// input limits in tokens of the text models this demo deploys
const tokenLimits={'Qwen3-VL-Embedding-2B':8192,'Qwen3-VL-Reranker-2B':8192,'bge-large-zh-v1.5':512,'bge-reranker-large':512,'bge-reranker-base':512};
function cutView(doc,rank,docRole,rankRole){
 const {size,overlap}=cut(),sized=Number.isInteger(size)&&size>=100&&size<=500,half=sized?Math.floor(size/2):250;
 const lapped=Number.isInteger(overlap)&&overlap>=0&&overlap<=half;
 $('#libOverlap').max=half;$('#libOverlapRange').textContent=`0–${half}`;
 $('#libSize').setAttribute('aria-invalid',!sized);$('#libOverlap').setAttribute('aria-invalid',!lapped);
 $('#libCutError').textContent=[sized?'':'每块字数须为 100–500 的整数',lapped?'':`重叠字数须为 0–${half} 的整数（不超过每块字数的一半）`].filter(Boolean).join('；');
 const limit=s=>tokenLimits[s?.model?.split('/').pop()],unknown=(name,s,role)=>s?`${name} ${s.model}：上限未知`:noModel(role);
 const lines=['按字符计；超过每块字数的段落才切开，相邻两块重叠。',
  limit(doc)?`文本向量 ${doc.model}：单块上限 ${limit(doc)} token（汉字约一字一个 token，实测 500 字 = 502 token），超出会报错、建库失败。`:unknown('文本向量',doc,docRole),
  limit(rank)?`重排 ${rank.model}（检索和问答时）：问题 + 文本块合计 ${limit(rank)} token，超出部分直接截掉、不报错。${sized?`当前每块 ${size} 字，问题超过约 ${Math.max(0,limit(rank)-size-4)} 字时块尾可能被截掉。`:''}`:unknown('重排',rank,rankRole)];
 $('#libCutNote').replaceChildren(...lines.map(t=>el('div',t)));
 return sized&&lapped;
}
const statuses={done:'完成',stopped:'已取消',failed:'失败',running:'进行中'};
const busy=status=>['running','cancelling','committing'].includes(status);
const ended=job=>job.id&&['done','failed','stopped'].includes(job.status);
const unsearchable=found=>['unpublished','broken'].includes(found?.state);
// Answers arrive in any order: the server numbers its job snapshots and its lists. A restarted server starts over.
// asked is the instance known when the request left: a late answer never brings an earlier one back.
let boot,seq=0,listVer=0;
const wrapped=new Set(),retired=new Set();
function adopt(next,asked){
 if(next.boot!==boot){
  if(retired.has(next.boot)||asked!==boot)return;
  if(boot!==undefined)retired.add(boot);
  boot=next.boot;seq=listVer=0;wrapped.clear();
 }
 if(next.seq!==undefined){if(next.seq<=seq)return;seq=next.seq}
 job=next;
}
let stdSeen='';
let data=null,job={status:'idle'},picked=new Set(JSON.parse(localStorage.libraryFolders||'[]')),models='';
const fail=e=>{const node=$('#libError');node.textContent=e?e.message:'';if(e)unfold(node);if(e)node.scrollIntoView({block:'nearest'})};
async function get(path){
 const r=await fetch(path);
 if(!r.ok)throw Error(`请求失败 / HTTP ${r.status}`);
 return r.json();
}
const extraRole=role=>['image','vl_embedding','vl_rerank'].includes(role);
const imageServices=()=>services.filter(s=>s.roles.some(r=>imageRoles.includes(r)));
// 01 holds the OCR setup, one row per step of the chosen pipeline; 02 and 03 follow it.
let ocrNeeded=[],ocrShown='';
const ocrFields=['model','precision','framework','device'];
const fieldText=(field,s)=>({model:shortModel(s),precision:shortPrecision(s),framework:shortEngine(s),device:deviceName(s.device)})[field];
// One entry per step: {step, name, s: its service, device, devices: where it may move}. This demo's own
// det and rec have instead a pool of services of every model and precision (role, picked in the route).
function ocrSteps(){
 if(noOcr())return [];
 if(whole()){const std=$('#libStd').value;return [{step:'whole',name:'整条 OCR',s:stdService(wholeRole(),std),device:std}]}
 if(official())return stdKinds.map(([kind,name])=>{
  const devices=services.filter(s=>s.roles.includes(kind)).map(s=>s.device),device=pickDevice(kind,devices,['UHD770','CPU']);
  return {step:kind,name,s:stdService(kind,device),device,devices};
 });
 if(vl()){
  const devices=['B70','UHD770'].filter(vlRecogniser),device=pickDevice('vlrec',devices,['B70','UHD770']);
  return [{step:'layout',name:'版面分析',s:stdService('ocr_vl','CPU'),device:'CPU'},
   {step:'vlrec',name:'识别模型',s:vlRecogniser(device),device,devices}];
 }
 return [['det','文字检测'],['rec','文字识别']].map(([role,name])=>({step:role,name,s:effective(role),role,
  pool:services.filter(s=>s.roles.includes(role)&&info.options[role]?.[s.choice]?.model&&endpointFor(role,s.choice)===s)}));
}
// What a build and a saved configuration say about OCR: this demo's own det and rec are in the route.
function ocrSetup(){
 const steps={};
 if(!ownSplit())for(const {step,s,device} of ocrSteps())steps[step]={device:device||'CPU',...s&&choosesCard(s)?{card:cardOf(s)}:{}};
 return {impl:impl(),deploy:deploy(),steps};
}
// Saved before every step had its own device: one std for all of them, and the official VL pipeline
// called whole even where its recogniser was a service of its own. The server reads them the same way.
function normalOcr(c){
 if(c.ocr)return c.ocr;
 const impl=c.impl||'own',std=c.std||'CPU';
 const deploy=impl==='vl'?std==='UHD770'?'whole':'split':impl==='vlov'?'whole':c.deploy||'split';
 const names=deploy==='whole'?['whole']:impl==='official'?stdKinds.map(([kind])=>kind):impl==='vl'?['layout','vlrec']:[];
 return {impl,deploy,steps:Object.fromEntries(names.map(step=>[step,{device:step==='layout'?'CPU':std}]))};
}
// The device boxes show, besides what runs, the services the current setup needs.
window.currentOcr=ocrSetup;window.readOcr=normalOcr;
window.ocrServices=()=>info?ocrSteps().map(o=>o.s).filter(Boolean):[];
function chooseStep(role,pool,current,field,value){
 // the service with that value which keeps the most of the other choices
 const kept=s=>ocrFields.filter(f=>f!==field&&s[f]===current?.[f]).length;
 const next=pool.filter(s=>s[field]===value).sort((a,b)=>kept(b)-kept(a))[0];
 if(!next)return;
 endpointId=next.id;document.activeElement.blur();
 preset({...draftRoute,[role]:next.choice});serviceView();modelView();chipView();
}
// A search uses the models picked in 02, shown here with their state like the build's.
function searchModels(rows){
 const pictures=rows.some(r=>r[0]==='图像向量'),multimodal=rows.some(r=>r[0]==='多模态重排');
 text($('#libSearchNote'),multimodal?'文字查询：多模态向量召回文本和图片，再重排成一个列表。以图搜图：多模态向量和 SigLIP2 两路召回图片，合并后'+(vlRank()&&!vlRank().roles.includes('vllm_vl_rerank')?'按两路名次排列（Runtime 版重排模型一次只能看一张图）。':'重排。'):(pictures?'查询向量和图像向量都在 02 选择。'
  :'查询向量和重排都在 02 选择。')+'查询向量要和建库时的文本向量一致。');
 chips('#libSearchModels',rows);
}
// A row with a role is picked in 02; without one it is part of 01's OCR setup.
const chips=(id,rows)=>$(id).replaceChildren(...rows.map(([name,s,role])=>
 el('span',`${name}：${s?`${s.model} · ${s.precision} · ${deviceName(s.device)}`:role&&!ocrRoles.includes(role)?known()?'01 未部署':'…':'01 未选择'}${s?.state==='online'?'':s?'（未启动）':''}`,
    s?.state==='online'?'lib-on':'lib-off')));
// The picked folders hold no PDF, so a build of them has no page for OCR to read.
const noPdf=()=>{
 const rows=data?.folders.filter(f=>picked.has(f.id))||[];
 return !noOcr()&&rows.length>0&&rows.every(f=>!f.pdf);
};
window.ocrSkips=s=>noPdf()&&ocrSteps().some(o=>o.s?.id===s.id);
function ocrView(){
 if(!info)return;
 const steps=ocrSteps();
 ocrNeeded=steps.map(o=>o.s).filter(Boolean);
 moveOldCard();
 for(const id of ['#libDeployBox','#libImplBox','#libPdfBox','#libImplNote','#libPdfNote','#ocrRows','#ocrConfig .ocrActs'])$(id).hidden=noOcr();
 $('#ocrPlain').hidden=!noOcr();
 $('#ocrUnused').hidden=!noPdf();
 if(noOcr()){ocrShown='';$('#libStdBox').hidden=true;$('#libOcrSummary').textContent='不使用 OCR';$('#ocrRows').replaceChildren();deployedView();return}
 const where=steps.map(o=>o.s?deviceName(o.s.device):'无');
 $('#libOcrSummary').textContent=`OCR：${deployName(deploy())} · ${implName(impl())} · `
  +(whole()?deviceName($('#libStd').value)||'无此服务':official()&&new Set(where).size===1?where[0]
   :steps.map((o,i)=>`${o.name} ${where[i]}`).join('、'))+(noPdf()?'（本次输入无 PDF，不使用）':'');
 $('#ocrStartAll').disabled=!fresh||working||!!startingCombo||!ocrNeeded.some(s=>startable(s)&&s.managed);
 $('#ocrStartAll').textContent=startingCombo||'全部启动';
 $('#ocrStopAll').disabled=!fresh||working||!!startingCombo||!ocrNeeded.some(s=>s.state!=='stopped'&&s.managed);
 $('#ocrLinkBox').hidden=whole();
 $('#ocrLinked').checked=localStorage.ocrLinked!=='0';
 const root=$('#ocrRows');
 if(root.contains(document.activeElement)&&document.activeElement.tagName==='SELECT')return;
 const signature=JSON.stringify([fresh,working,endpointId,linked(),flashStep,noPdf(),steps.map(({name,s,pool,device,devices})=>[name,device,devices,s?.id,s?.state,s?.busy,s&&actionBlock(s),s&&failures.get(s.id),pool?.length,s?.card,s?.cards,s&&cardOf(s)])]);
 if(signature===ocrShown)return;
 ocrShown=signature;
 const head=el('div','','ocrRow head');
 const cards=ocrNeeded.some(choosesCard);
 root.classList.toggle('ocrCards',cards);
 head.append(...['步骤','模型','精度','框架','设备',...cards?['卡']:[],'状态',linked()?'':'操作'].map(t=>el('span',t)));
 root.replaceChildren(head,...steps.map(({step,name,s,pool,role,device,devices})=>{
  const row=el('div','','ocrRow');
  row.dataset.step=step;row.toggleAttribute('data-flash',step===flashStep);
  row.append(el('b',name));
  for(const field of ocrFields){
   if(field==='device'&&devices?.length){row.append(deviceSelect(step,name,device,devices));continue}
   if(!pool){row.append(el('span',s?fieldText(field,s):'—'));continue}
   const select=el('select',''),values=[...new Map(pool.map(x=>[x[field],fieldText(field,x)]))];
   select.setAttribute('aria-label',`${name} ${field}`);select.dataset.field=`${role}-${field}`;
   select.replaceChildren(...values.map(([value,label])=>new Option(label,value)));
   select.value=s?.[field]??'';
   select.onchange=()=>chooseStep(role,pool,s,field,select.value);
   row.append(select);
  }
  if(cards)row.append(s&&choosesCard(s)?cardSelect(name,s):el('span','—'));
  if(!s){row.append(el('span','无此服务'),el('span',''));return row}
  row.dataset.state=s.state;row.toggleAttribute('data-selected',s.id===endpointId);
  const act=el('button',actionOf(s)==='start'?'启动':'停止'),blocked=actionBlock(s);
  act.type='button';act.disabled=!!blocked;act.title=blocked;act.style.visibility=s.managed&&!linked()?'':'hidden';
  act.onclick=()=>{endpointId=s.id;serviceView();serviceAction(actionOf(s),ocrCard(s))};
  const state=el('span',serviceStates[s.state]+(s.card!=null?` · ${cardName(s.card)}`:''),'ocrState');state.dataset.state=s.state;
  row.append(state,act);
  if(startable(s)&&failures.get(s.id))row.append(el('small',failures.get(s.id)));
  // the test panel below follows the row clicked
  row.onclick=e=>{if(!e.target.closest('button,select')){endpointId=s.id;serviceView()}};
  return row;
 }));
 deployedView();
}
function setStepDevice(step,device){
 stepDevices[`${impl()}:${step}`]=device;localStorage.ocrStepDevices=JSON.stringify(stepDevices);
}
function deviceSelect(step,name,device,devices){
 const select=el('select','');
 select.setAttribute('aria-label',`${name} device`);select.dataset.field=`${step}-device`;
 select.replaceChildren(...devices.map(d=>new Option(deviceName(d),d)));
 select.value=device;select.disabled=devices.length<2;
 select.onchange=()=>{setStepDevice(step,select.value);select.blur();modelView();chipView()};
 return select;
}
// On a machine with several B70 cards, each OCR model on a B70 starts on the card picked in its row.
const choosesCard=s=>s.device==='B70'&&s.cards>1;
let ocrCards={};
try{ocrCards=JSON.parse(localStorage.ocrCards||'{}')}catch{}
function setCard(s,card){ocrCards[s.id]=card;localStorage.ocrCards=JSON.stringify(ocrCards)}
// the one card picked for all of them, as saved before each had its own
let oldCard=localStorage.ocrCard;
function cardOf(s){
 const card=+(ocrCards[s.id]??oldCard??0);
 return Number.isInteger(card)&&card>=0&&card<s.cards?card:0;
}
function moveOldCard(){
 const able=services.filter(choosesCard);
 if(!localStorage.ocrCard||!able.length)return;
 for(const s of able)ocrCards[s.id]??=cardOf(s);
 localStorage.ocrCards=JSON.stringify(ocrCards);
 localStorage.removeItem('ocrCard');oldCard=undefined;
}
const ocrCard=s=>s.cards>1?{card:cardOf(s)}:null;
// for starts made outside the OCR table: the test panel
window.ocrPlacement=s=>choosesCard(s)&&isOcr(s)?ocrCard(s):null;
const shownCard=s=>!startable(s)&&s.card!=null?s.card:cardOf(s);
function cardSelect(name,s){
 const select=el('select',''),running=!startable(s);
 select.setAttribute('aria-label',`${name} 卡`);select.dataset.card=s.id;
 select.replaceChildren(...Array.from({length:s.cards},(_,i)=>new Option(cardName(i),i)));
 select.value=shownCard(s);
 select.disabled=running;
 select.title=running?`已在 ${s.card!=null?cardName(s.card):'B70'} 上运行；换卡请先停止`:'启动时用这张卡';
 select.onchange=()=>{setCard(s,+select.value);select.blur();ocrView()};
 return select;
}
// Linked, the services of a split pipeline start and stop together and their rows have no buttons.
const linked=()=>!whole()&&localStorage.ocrLinked!=='0';
async function stopAll(){
 const running=ocrNeeded.filter(s=>s.state!=='stopped'&&s.managed);
 if(!confirm(`确认停止 ${running.length} 个 OCR 服务？所有正在使用它们的人都会受影响。`))return;
 failures.clear();busy(true);$('#stop').disabled=true;
 try{
  for(const s of running){
   try{await post('service',{id:s.id,action:'stop',confirm:true})}catch(e){error(e)}
   await refreshServices();
  }
 }finally{busy(false);await refreshServices()}
}
// The status button of an OCR row in a device box switches this setup to that service. What the setup was
// before the first such switch can be put back until it is changed by hand or used.
let jumped=null,flashStep='',flashTimer;
const savedKeys=['ocrImpl','ocrDeploy','ocrDevice','ocrStepDevices','ocrCards','libraryPdf'];
function setupOf(s){
 const has=role=>s.roles.includes(role),std=stdKinds.find(([kind])=>has(kind));
 if(has('ocr_own'))return {impl:'own',deploy:'whole',step:'whole'};
 if(has('ocr_std'))return {impl:'official',deploy:'whole',step:'whole'};
 if(has('ocr_vlov'))return {impl:'vlov',deploy:'whole',step:'whole'};
 if(has('ocr_vl'))return s.device==='CPU'?{impl:'vl',deploy:'split',step:'layout'}:{impl:'vl',deploy:'whole',step:'whole'};
 if(std)return {impl:'official',deploy:'split',step:std[0]};
 if(has('vllm_ocrvl')||has('ocrvl_ov'))return {impl:'vl',deploy:'split',step:'vlrec'};
 const step=['det','rec'].find(has);
 return step?{impl:'own',deploy:'split',step}:null;
}
function setupText(){
 if(noOcr())return implName('none');
 const one=o=>o.s?[...o.pool?[shortModel(o.s),shortPrecision(o.s),shortEngine(o.s)]:[],
  choosesCard(o.s)?cardName(cardOf(o.s)):deviceName(o.s.device)].join(' '):'无此服务';
 const steps=ocrSteps();
 return `${implName(impl())} · ${deployName(deploy())} · `+(whole()?one(steps[0]):steps.map(o=>`${o.name} ${one(o)}`).join('、'))
  +(impl()==='own'?` · ${pdfMode()==='ocr'?'PDF 全部 OCR':'PDF 读文字层'}`:'');
}
function forgetJump(){jumped=null;$('#ocrJumped').hidden=true}
window.ocrUsed=forgetJump;
window.ocrImpl=impl;
// Saves as the dropdowns do, without the change events that mark a change made by hand.
function switchTo(s,to){
 const pick=(selector,value)=>{if($(selector).value!==value){$(selector).value=value;$(selector).onchange()}};
 pick('#libImpl',to.impl);
 if(deploy()!==to.deploy)pick('#libDeploy',to.deploy);
 if(to.step==='whole')pick('#libStd',s.device);
 else if(to.impl==='own'){if(draftRoute[to.step]!==s.choice)preset({...draftRoute,[to.step]:s.choice})}
 else if(to.step!=='layout')setStepDevice(to.step,s.device);
 if(choosesCard(s)&&s.card!=null)setCard(s,s.card);
}
window.ocrJump=s=>{
 const to=setupOf(s);
 if(!to||!info)return;
 if(!ocrImpls[pipeline()].includes(to.impl)){
  const owner=pipelines.find(p=>ocrImpls[p].includes(to.impl));
  $('#ocrForced').textContent=`该 OCR 属于“${pipelineNames[owner]}”流水线，请先在 02 切换建库流水线`;
  $('#ocrForced').hidden=false;
  unfold($('#ocrConfig'));$('#ocrConfig').scrollIntoView({block:'nearest'});
  return;
 }
 const current=impl()===to.impl&&deploy()===to.deploy&&ocrSteps().find(o=>o.step===to.step)?.s?.id===s.id
  &&(!choosesCard(s)||s.card==null||cardOf(s)===s.card);
 if(!current){
  const before=jumped||{text:setupText(),impl:impl(),choices:{det:draftRoute.det,rec:draftRoute.rec},
   stored:savedKeys.map(key=>[key,localStorage.getItem(key)])};
  switchTo(s,to);modelView();chipView();
  jumped=before;
  text($('#ocrJumped span'),`已切换到 ${setupText()}（原为 ${before.text}）`);
  $('#ocrJumped').hidden=false;
 }
 flashStep=to.step;clearTimeout(flashTimer);flashTimer=setTimeout(()=>{flashStep='';ocrView()},1600);
 ocrView();
 unfold($('#ocrConfig'));
 $('#ocrConfig').scrollIntoView({block:'nearest'});
};
function restore(){
 const {impl:was,choices,stored}=jumped;
 forgetJump();
 for(const [key,value] of stored)value===null?localStorage.removeItem(key):localStorage.setItem(key,value);
 stepDevices=JSON.parse(localStorage.ocrStepDevices||'{}');ocrCards=JSON.parse(localStorage.ocrCards||'{}');
 $('#libImpl').value=was;stdSeen='';
 const back=Object.entries(choices).filter(([role,choice])=>choice&&choice!==draftRoute[role]);
 if(back.length)preset(Object.fromEntries(back));
 modelView();chipView();
}
$('#ocrJumped button').onclick=restore;
$('#ocrConfig').addEventListener('change',e=>{if(e.target.id!=='ocrLinked')forgetJump()},true);
// Each pipeline has its OCR implementations; it gets back the one it was last used with.
function fitOcr(){
 // A machine without Qwen3-VL services that read pictures cannot run the multimodal pipeline.
 const able=!services.length||!!(chainPool('vl_embedding').length&&chainPool('vl_rerank').length),  // unknown until the services are listed
      option=$('#libPipeline option[value="multimodal"]');
 multimodalLabel||=option.textContent;
 option.disabled=!able;text(option,able?multimodalLabel:'多模态 · 本机没有能处理图片的 Qwen3-VL 向量和重排模型');
 if(!able&&services.length&&pipeline()==='multimodal'){$('#libPipeline').value='textpdf';forgetJump()}
 const allowed=ocrImpls[pipeline()],select=$('#libImpl');
 for(const o of select.options)o.hidden=o.disabled=!!allowed.length&&!allowed.includes(o.value);
 if(!allowed.length)return;
 const key='ocrImpl_'+pipeline();
 if(!allowed.includes(select.value)){
  const chosen=localStorage.ocrImpl;
  select.value=localStorage.ocrImpl=allowed.includes(localStorage[key])?localStorage[key]:allowed[0];
  stdSeen='';forgetJump();
  if(chosen){
   $('#ocrForced').textContent=`${pipelineNames[pipeline()]}流水线的 OCR 实现已切换为 ${implName(impl())}`;
   $('#ocrForced').hidden=false;
  }
 }
 localStorage[key]=select.value;
}
function modelView(){
 if(!info)return;
 fitOcr();
 const picture=imagePick();
 const modes=deployModes(),deploys=$('#libDeploy');
 if(deploys.dataset.modes!==String(modes)){deploys.dataset.modes=modes;deploys.replaceChildren(...modes.map(m=>new Option(deployLabels[m],m)))}
 deploys.value=deploy();deploys.disabled=modes.length<2;
 const role=deviceRole(),devices=wholeServices(),seen=JSON.stringify([role,devices.map(s=>s.device)]);
 if(seen!==stdSeen){
  stdSeen=seen;
  const stored=localStorage.ocrDevice;
  $('#libStd').replaceChildren(...devices.map(s=>new Option(deviceName(s.device),s.device)));
  $('#libStd').value=[stored,'UHD770','CPU',devices[0]?.device].find(d=>d&&devices.some(s=>s.device===d))||'';
 }
 $('#libStdBox').hidden=!role;
 $('#libPdf').disabled=impl()!=='own';
 $('#libPdf').value=noOcr()?'text':impl()!=='own'?'ocr':localStorage.libraryPdf==='text'?'text':'ocr';
 const sample=$('#offlineKind option[value="ocr"]');
 sample.disabled=noOcr();
 if(noOcr()&&$('#offlineKind').value==='ocr'){$('#offlineKind').value='text';syncSteps()}
 // only the official PP-OCRv5 pipeline renders with its own pypdfium2
 text($('#libPdf option[value="ocr"]'),`全部页面做 OCR（${official()?'pypdfium2':'pdftoppm'} 渲染 + ${vl()?'PaddleOCR-VL':'PP-OCRv5'}）`);
 text($('#libPdfSummary'),noOcr()?'不处理 PDF':'PDF 处理：'+$('#libPdf').selectedOptions[0].text);
 ocrView();
 const steps=ocrSteps(),missing=role&&!devices.length||steps.some(o=>!o.s&&!o.pool)?'本机没有这种 OCR 服务。':'';
 $('#libImplNote').textContent=noOcr()?'':(vl()
  ?(impl()==='vl'?'PaddleOCR 官方 PaddleOCRVL 流水线（v1.8）：版面模型 PP-DocLayoutV4 在 CPU 上找出各区域，PaddleOCR-VL-1.8 识别正文、表格和公式，输出 Markdown；版面里的图和图表区域裁出来进图像索引。'
     +(whole()?'整条部署时版面和识别（OpenVINO，FP16）在同一个进程，只支持核显。':'识别模型单独一个服务：B70 上用 vLLM（FP16），核显上用 OpenVINO（FP16），没有 CPU 版。')
    :'zhaohb/paddleocr_vl_ov 的整条 OpenVINO 流水线：同一页的区域成批识别（每批 8 个）；版面模型是它的 PP-DocLayoutV3（OpenVINO），不是官方的 V4，结果会有差别。')+'PDF 每页渲染后整页识别；扫描页另外整页进图像索引，图片文件和插图不做 OCR。'
  :official()
  ?`PaddleOCR 3.8.0 通用 OCR 流水线原样执行：pypdfium2 放大 2 倍渲染 → 方向分类 → 扭曲矫正 → PP-OCRv5 mobile 检测 → 行方向分类 → 识别；${whole()?'全部在一个服务进程内执行':'只有推理交给模型服务'}。`
  :`本项目实现：固定尺寸输入、长行切段、pdftoppm 渲染。${whole()?'检测、识别和前后处理在一个服务进程内；渲染仍在建库程序内。':''}`)+missing;
 const used=(ownSplit()?buildRoles:['doc']).map(k=>[labels[k].replace('↳ ',''),effective(k),k]);
 if(!ownSplit())used.unshift(...steps.map(o=>[whole()?'OCR 服务':o.name,o.s]));
 text($('#libPipelineName'),'流水线：'+pipelineNames[pipeline()]);
 const multimodal=pipeline()==='multimodal',light=hasImage(pipeline());
 if(multimodal){
  const at=used.findIndex(([name])=>name===labels.doc.replace('↳ ',''));
  used.splice(at,1,['多模态向量',vlEmbed(),'vl_embedding']);
 }
 if(light)used.push(['图像向量',picture,'image']);
 // Only worth saying when the task 02 is showing ran these roles differently from what a build would use now.
 $('#libHistory').hidden=!current||current.status==='running'||
  !['det','rec','doc','query_embedding','rerank'].some(k=>current.route?.[k]&&current.route[k]!==route()[k]);
 $('#libImageWorkers').hidden=!light;
 $('#libPdfNote').textContent=noOcr()?'':impl()!=='own'?'只有 PP-OCRv5 · 本项目流程能读文字层；当前实现每页都做 OCR':pdfMode()==='ocr'
  ?`不使用 pdftotext：pdftoppm 把每一页渲染成长边 2,000 像素的图 → PP-OCRv5 检测（整页缩到 736×960，保持比例）→ 从原图裁出文字行，长行在空白处切段 → 逐行识别 → 按空行和 ${cut().size} 字分块。`
  :'pdftotext 抽取文字层；没有文字层的页才用 pdftoppm 渲染后做 OCR。PDF 插图不提取。OCR 为 PP-OCRv5 检测 + 识别。';
 const unused=noPdf(),ocrEntry=([,s,role])=>role==='det'||role==='rec'||role===undefined&&steps.some(o=>o.s===s);
 const needed=unused?used.filter(row=>!ocrEntry(row)):used;
 chips('#libModels',needed);
 if(unused)$('#libModels').append(el('span','OCR：本次输入无 PDF，不使用','lib-on'));
 // Searching follows the pipeline of the library picked, which may differ from the form's.
 const found=data?.libraries.find(l=>l.name===$('#libSelect').value),searched=found?found.pipeline||'light':pipeline();
 const query=['查询向量',effective('query_embedding'),'query_embedding'];
 searchModels(searched==='multimodal'?[['多模态向量',vlEmbed(),'vl_embedding'],['图像向量',picture,'image'],['多模态重排',vlRank(),'vl_rerank']]
  :[query,hasImage(searched)?['图像向量',picture,'image']:['重排',effective('rerank'),'rerank']]);
 const fits=multimodal?cutView(vlEmbed(),vlRank(),'vl_embedding','vl_rerank'):cutView(effective('doc'),effective('rerank'),'doc','rerank');
 gates(needed.every(([,s])=>s?.state==='online'),fits);
 pipelineView(picture);
}
// 02 shows what a build is doing: its stage lamps and, for a multimodal pipeline, the picture card.
let shown02='';
function pipelineView(picture){
 const running=busy(job.status),shown=running?job.pipeline:pipeline(),light=hasImage(shown);
 buildState.vl=shown==='multimodal'?vlEmbed()||null:undefined;
 buildState.active=job.active||[];
 buildState.errors=job.errors||[];
 for(const e of job.error_log||[])noteError(`build|${e.ts}|${e.stage}`,e.ts,`建库 · ${stageNames[e.stage]||e.stage}`,e.message);
// 02 lists what the build will really do: which of the PDF tools run depends on 03's choices.
 buildState.pdf=running?job.pdf||'text':pdfMode();
 buildState.chunk=running?job.chunking||'paragraph':chunking();
 buildState.cut=running?sizeOf(job):[cut().size,cut().overlap];
 buildState.image=light?picture||null:undefined;
 const setup=running?normalOcr(job):ocrSetup(),device=step=>setup.steps[step]?.device;
 buildState.impl=setup.impl;
 buildState.deploy=setup.deploy;
 buildState.std=Object.fromEntries(stdKinds.map(([kind])=>[kind,stdService(kind,device(kind))]));
 buildState.vlSteps={layout:stdService('ocr_vl','CPU'),vlrec:vlRecogniser(device('vlrec'))};
 buildState.service=setup.deploy==='whole'?stdService(wholeRoles[setup.impl],device('whole'))||null:undefined;
 const signature=JSON.stringify([buildState.impl,buildState.deploy,buildState.service?.choice,buildState.service?.state,Object.values(buildState.std).map(s=>[s?.choice,s?.state]),Object.values(buildState.vlSteps).map(s=>[s?.choice,s?.state]),buildState.cut,buildState.chunk,buildState.pdf,light,picture?.id,picture?.state,shown,buildState.vl?.id,buildState.vl?.state]);
 if(signature!==shown02){
  shown02=signature;
  const build=current&&(current.kind==='build'||offline.includes(current.options.role));
  flow(offline,current?(build?displayRow(current)?.nodes:current.offline?.nodes):{},current?.reused);
 }else lamps();
}
function gates(online,fits){
 const running=busy(job.status);
 gate('libClear',running?'正在建库':!data?.libraries.length?'没有资料库':'');
 gate('libBuild',running?'正在建库 / Building':!picked.size?'请勾选目录 / Pick a folder':!fits?'分块参数超出范围 / Fix the chunk size':!online?'请先在模型编排中启动未启动的模型 / Start the models first':'');
 $('#libCancel').hidden=job.status!=='running';
 const none=!$('#libSelect').value,found=data?.libraries.find(l=>l.name===$('#libSelect').value);
 gate('libSearch',none?'请先建库 / Build a library first':unsearchable(found)?'该资料库还没有可检索的版本 / Nothing published':'');
 gate('libPictureButton',none?'请先建库 / Build a library first':unsearchable(found)?'该资料库还没有可检索的版本 / Nothing published':found&&!hasImage(found.pipeline||'light')?'该资料库没有图像索引 / No picture index':'');
 gate('libDelete',none?'没有资料库':running?'正在建库':'');
}
function folderView(){
 $('#libRoot').textContent=data.datasets+'/';
 const present=new Set(data.folders.map(f=>f.id));
 picked=new Set([...picked].filter(id=>present.has(id)));
 $('#libFolders').replaceChildren(...data.folders.map(f=>{
  const label=el('label','','lib-folder'),box=el('input','');
  box.type='checkbox';box.value=f.id;box.checked=picked.has(f.id);
  box.onchange=()=>{box.checked?picked.add(f.id):picked.delete(f.id);localStorage.libraryFolders=JSON.stringify([...picked]);modelView();deployedView()};
  const counts=Object.entries(types).filter(([k])=>f[k]).map(([k,name])=>`${name} ${count(f[k])}`).join(' · ');
  label.append(box,el('b',f.id==='sample'?'示例数据 / sample':f.id),el('small',counts||'空目录'));
  return label;
 }));
}
function libraryList(){
 const select=$('#libSelect'),chosen=job.status==='done'?job.name:select.value;
 const marks={unpublished:'（未发布，可续建）',pending:'（有未完成的重建，可续建）',broken:'（损坏）'};
 select.replaceChildren(...data.libraries.map(l=>new Option(l.name+(pipelines.includes(l.pipeline)?'':'（旧）')+(marks[l.state]||''),l.name)));
 if(data.libraries.some(l=>l.name===chosen))select.value=chosen;
 selected();libraryInfo();
}
function libraryInfo(){
 const found=data.libraries.find(l=>l.name===$('#libSelect').value);
 $('#libInfo').textContent=found?.state==='broken'?'资料库损坏，只能删除 / Broken, delete only':found?`${pipelineName(found)} · ${count(found.files)} / ${count(found.total)} 个文件 · 文本 ${count(found.chunks)} 块 · 图片 ${count(found.images)} 张`
  +`${found.complete?'':' · 未建完'} · ${new Date(found.updated).toLocaleString()} · ${found.dirs.join('、')}`:'';
}
function jobView(){
 const running=busy(job.status),bar=$('#libProgress');
 bar.hidden=!running;
 if(job.total){bar.max=job.total;bar.value=job.done}else bar.removeAttribute('value');
 const states={running:'建库中 / Building',cancelling:'正在取消 / Cancelling',committing:'正在发布 / Publishing',done:'建库完成 / Built',stopped:'已取消 / Cancelled',failed:'建库失败 / Failed'};
 $('#libState').textContent=states[job.status]?`${job.name} · ${states[job.status]}`:'';
 $('#libSummary').textContent=job.status==='idle'?'':
  `文件 ${count(job.done)} / ${count(job.total)}（沿用缓存 ${count(job.reused||0)}）· 文本 ${count(job.chunks||0)} 块 · 图片 ${count(job.images||0)} 张`+noText(job)
  +(job.hint?` · ${job.hint}`:'')+(job.note?` · ${job.note}`:'')+(running&&job.elapsed_s!=null?` · 已用 ${num(job.elapsed_s)} s`:'')+(running&&job.current?` · ${job.current}`:'')+(job.message?` · ${job.message}`:'');
 const rows=[...(job.failed||[]).map(r=>['失败',r]),...(job.warnings||[]).map(r=>['提示',r]),...(job.skipped||[]).map(r=>['跳过',r])];
 const box=$('#libProblems');box.hidden=!rows.length;
 box.querySelector('summary').textContent=`失败 ${count(job.failed?.length||0)} · 跳过 ${count(job.skipped_count||0)} · 提示 ${count(job.warnings?.length||0)}`;
 box.querySelector('ul').replaceChildren(...rows.map(([kind,r])=>el('li',`${kind}：${r.file} — ${r.reason}`)));
}
const active=r=>r.busy_ms??r.ms;
const rate=(stages,key)=>{const row=stages.find(r=>r.key===key);return row&&active(row)?num(row.count*1000/active(row)):'—'};
const noText=r=>r.no_text_pages?` · 跳过 ${count(r.no_text_pages)} 页无文字层`:'';
const noRead=r=>r.impl==='none'||r.ocr_used===false;
const modeName=r=>r.mode==='parallel'?`并行（${noRead(r)?'解析':'OCR'} ${r.workers.ocr} · 文本 ${r.workers.doc}${hasImage(r.pipeline||'light')?` · 图像 ${r.workers.image}`:''}）`:'串行';
const pipelineName=r=>pipelineNames[r.pipeline||'light']+(r.impl==='none'&&r.pipeline!=='plain'?' · 不使用 OCR':'')+(r.ocr_used===false&&r.impl!=='none'?' · 无 PDF':r.pdf==='ocr'?' · PDF 全部 OCR':'')+(r.chunking==='merge'?' · 合并短段落':'')+(cutName(r)==='400 / 40'?'':` · ${cutName(r)} 字`);
const workers=()=>$('#libMode').value==='serial'?null:Object.fromEntries([...document.querySelectorAll('[data-stage-workers]')].map(s=>[s.dataset.stageWorkers,+s.value]));
// Stage times of the running build, else of the latest recorded one.
function perfView(){
 const last=data?.runs[0],live=busy(job.status);
 const warm=(job.stages||[]).find(r=>r.key==='warmup')?.ms||0;
 const run=live?{name:job.name,stages:job.stages||[],pipeline:job.pipeline,impl:job.impl,ocr_used:job.ocr_used,deploy:job.deploy,pdf:job.pdf,chunking:job.chunking,size:job.size,overlap:job.overlap,mode:job.mode,workers:job.workers,seconds:Math.max(0,(job.elapsed_s||0)-warm/1000),models:last?.name===job.name?last.models:{}}:last;
 $('#libPerfBox').hidden=!run?.stages.length;
 if(run?.stages.length)reportView(live?{...run,kinds:job.kinds}:run);
 if(!run?.stages.length)return;
 $('#libPerfOf').textContent=`${run.name} · ${pipelineName(run)} · ${modeName(run)} · 总耗时（不含预热）${num(run.seconds||0)} s${live?'（进行中）':` · ${count(run.files)} 个文件${run.reused?`，沿用缓存 ${count(run.reused)}`:''}`}`+noText(run);
 const total=(run.seconds||0)*1000;
 const rows=[...run.stages],spent=rows.filter(r=>!['warmup','doc_ori','unwarp','det','line_ori','rec'].includes(r.key)).reduce((a,r)=>a+active(r),0);
 // Stages overlap in a parallel build, so only a serial one has a remainder.
 if(run.mode!=='parallel'&&total>spent)rows.push({key:'other',ms:total-spent});
 $('#libPerf').replaceChildren(...rows.map(r=>{
  const line=el('tr',''),timed=r.key!=='warmup';
  for(const cell of [r.key==='other'?'其他（缩略图、缓存读写等）/ Other':stageNames[r.key],run.models?.[run.impl==='vl'&&run.deploy!=='whole'&&r.key==='ocr'?run.models.vllm_ocrvl?'vllm_ocrvl':'ocrvl_ov':run.deploy==='whole'&&r.key==='ocr'?wholeRoles[run.impl||'own']:run.impl==='official'&&stdStage[r.key]||modelOfStage(run,r.key)]||(run.deploy==='whole'&&stdStage[r.key]?'在整条 OCR 服务内执行':run.impl==='official'&&r.key==='render'?'pypdfium2 放大 2 倍渲染（官方 PDF 读取）· CPU':r.key==='ocr'&&run.impl==='official'?'官方流水线整页识别（含前后处理）':r.key==='ocr'&&run.pdf==='ocr'?'PDF 每页渲染后整页识别，不读文字层'
    :r.key==='chunk'?`${run.chunking==='merge'?'合并同页短段落，':''}按字符切分 ≤${sizeOf(run)[0]} 字，重叠 ${sizeOf(run)[1]} 字 · CPU（不用模型）`:stageTool[r.key])||'',
    r.count==null?'':`${count(r.count)} ${r.unit}`,num(r.ms/1000),num(active(r)/1000),r.count?num(r.ms/r.count):'',
    r.count&&active(r)&&timed?num(r.count*1000/active(r)):'',total&&timed?`${num(active(r)*100/total)}%`:''])line.append(el('td',cell));
  return line;
 }));
}
const kindNames={pdf:'PDF',image:'图片 / Image',text:'MD / TXT',total:'合计 / Total'};
const kindRows=run=>{
 const rows=Object.entries(run.kinds||{});
 if(rows.length>1){
  const total={};
  for(const [,r] of rows)for(const [k,v] of Object.entries(r))total[k]=(total[k]||0)+v;
  rows.push(['total',total]);
 }
 return rows;
};
const seconds=ms=>num((ms||0)/1000);
function reportView(run){
 const kinds=kindRows(run),load=run.resources||[];
 $('#libKindBox').hidden=!kinds.length;$('#libLoadBox').hidden=!load.length;
 const row=cells=>{const line=el('tr','');for(const cell of cells)line.append(el('td',cell));return line};
 $('#libKinds').replaceChildren(...kinds.map(([kind,r])=>{
  const pages=r.pages||0;
  return row([kindNames[kind],count(r.files),pages?count(pages):'—',pages?count(r.page_ocr??r.scan_pages??0):'—',count(r.ocr_images||0),
   count(r.chunks||0),r.chunks?num(r.chars/r.chunks):'—',count(r.images||0),seconds(r.parse_ms),seconds(r.pdftext_ms),seconds(r.render_ms),seconds(r.figures_ms),seconds(r.ocr_ms),seconds(r.doc_ms),
   seconds(r.image_ms),seconds(r.total_ms),r.files?num(r.total_ms/r.files):'—',pages?num(r.total_ms/pages):'—']);
 }));
 const value=v=>v==null?'—':num(v);
 $('#libLoad').replaceChildren(...load.map(r=>row([r.name,value(r.idle),value(r.mean),value(r.peak)])),
  ...load.some(r=>r.name.startsWith('DRAM'))?[]:[row(['DRAM 带宽 GB/s','—','未采到','—'])]);
}
// Builds side by side: one column per chosen record, the best of each measure highlighted.
const chosen=new Set();
function compareView(){
 const list=data.runs.filter(r=>chosen.has(r.ts)).reverse(),box=$('#libCompareBox');
 box.hidden=list.length<2;
 if(box.hidden)return;
 const lines=[];
 const head=el('tr','');head.append(el('th','指标'),...list.map(r=>el('th',`${new Date(r.ts).toLocaleTimeString()} · ${r.name}`)));
 lines.push(head);
 const group=name=>{const line=el('tr','','group'),cell=el('td',name);cell.colSpan=list.length+1;line.append(cell);lines.push(line)};
 const add=(name,read,better,show=num)=>{
  const values=list.map(read);
  if(values.every(v=>v==null||v===''))return;
  const numbers=values.filter((v,i)=>typeof v==='number'&&sample(list[i]));
  const best=better&&numbers.length>1&&new Set(numbers).size>1?Math[better](...numbers):null;
  const line=el('tr','');line.append(el('td',name),...values.map((v,i)=>el('td',v==null||v===''?'—':typeof v==='number'?show(v):v,v===best&&sample(list[i])?'best':'')));
  lines.push(line);
 };
 const short=(r,k)=>r.models?.[k]||null;
 group('配置');
 add('流水线',r=>pipelineNames[r.pipeline||'light']);add('OCR 部署',r=>deployName(r.deploy));add('OCR 实现',r=>implName(r.impl));add('PDF 处理',pdfName);add('分块',chunkName);add('每块 / 重叠字数',cutName);add('执行方式',modeName);
 for(const [k,name] of [...stdKinds.map(([kind,label])=>[kind,`官方${label}模型`]),['ocr_std','官方 OCR 整条服务'],['ocr_own','本项目 OCR 整条服务'],['ocr_vl','PaddleOCR-VL 版面与流程服务'],['ocr_vlov','PaddleOCR-VL 优化版服务'],['vllm_ocrvl','PaddleOCR-VL 识别模型（vLLM）'],['ocrvl_ov','PaddleOCR-VL 识别模型（OpenVINO）'],['det','文字检测模型'],['rec','文字识别模型'],['doc','文本向量模型'],['vllm_vl_embedding','多模态向量模型'],['image','图像向量模型']])add(name,r=>short(r,k));
 add('目录',r=>r.dirs.map(d=>d.split('/').pop()).join('、'));
 group('整体');
 add('文件',r=>r.files,null,count);add('文本块',r=>r.chunks,null,count);add('总耗时 s（不含预热）',r=>r.seconds,'min');
 add('文件 /s',r=>r.seconds?r.files/r.seconds:null,'max');
 const pages=r=>Object.values(r.kinds||{}).reduce((a,k)=>a+(k.pages||0),0)||null;
 add('PDF 页数',pages,null,count);add('PDF 页 /s',r=>pages(r)&&r.seconds?pages(r)/r.seconds:null,'max');
 group('各阶段单项 ms');
 for(const key of Object.keys(stageNames).filter(k=>k!=='warmup'))
  add(stageNames[key],r=>{const s=r.stages.find(x=>x.key===key);return s?.count?active(s)/s.count:null},'min');
  // A file's own time includes queueing when others are in flight, so only runs of one
 // execution mode can be ranked by it.
 const same=new Set(list.map(modeName)).size===1?'min':null;
 group(`按文件类型，每文件 ms${same?'':'（并行含排队等待，不评优；跨执行方式请看上面的总耗时）'}`);
 for(const kind of ['pdf','image','text'])add(kindNames[kind],r=>{const k=r.kinds?.[kind];return k?.files?k.total_ms/k.files:null},same);
 add('PDF 每页 ms',r=>{const k=r.kinds?.pdf;return k?.pages?k.total_ms/k.pages:null},same);
 group('资源占用（整机平均）');
 for(const name of new Set(list.flatMap(r=>(r.resources||[]).map(x=>x.name))))add(name,r=>r.resources?.find(x=>x.name===name)?.mean??null);
 $('#libCompare').replaceChildren(...lines);
}
// What one recorded build ran: its pipeline step by step, with the model and device of each.
const opened=new Set();
function runDetail(r){
 const official=r.impl==='official',none=noRead(r),whole=r.deploy==='whole',light=hasImage(r.pipeline||'light'),multimodal=r.pipeline==='multimodal';
 const model=(name,key)=>{const [m,precision,device]=(r.models[key]||'').split(' · ');return [name,m||'未记录',precision||'—',device||'—']};
 const tool=(name,what)=>[name,what,'—','CPU'];
 const ocr=none?[]:whole?[...r.models?.vllm_ocrvl?[model('识别模型（vLLM）','vllm_ocrvl')]:[],model('整条 OCR 服务（含前后处理）',wholeRoles[r.impl||'own'])]
  :official?stdKinds.map(([kind,name])=>model(name,kind))
  :r.impl==='vl'?[model('版面分析与流程服务','ocr_vl'),r.models.vllm_ocrvl?model('识别模型（vLLM）','vllm_ocrvl'):model('识别模型（OpenVINO）','ocrvl_ov')]
  :[model('文字检测','det'),model('文字识别','rec')];
 const steps=[tool('文件解析',r.pipeline==='plain'?'Python':'Python / pdfinfo'),
  ...r.pipeline==='plain'||r.ocr_used===false?[]:none?[tool('文字层抽取','pdftotext'),...light?[tool('插图提取','pdfimages'),tool('扫描页渲染（给图像向量）','pdftoppm')]:[]]:official?whole?[]:[tool('页面渲染','pypdfium2 放大 2 倍')]:isVl(r.impl)?[...light&&r.pipeline==='multimodal'?[tool('扫描页判断','pdftotext')]:[],tool('页面渲染','pdftoppm'),...light?[tool('插图与图表裁剪','按版面分析区域')]:[]]:[...r.pdf==='ocr'?[]:[tool('文字层抽取','pdftotext')],tool('页面渲染','pdftoppm'),...light||r.pipeline==='text'?[tool('插图提取','pdfimages')]:[]],
  ...ocr,tool('分块',`${chunkName(r)} · 每块 ${sizeOf(r)[0]} 字 · 重叠 ${sizeOf(r)[1]} 字`),
  multimodal?model('多模态向量（文字与图片）','vllm_vl_embedding'):model('文本向量','doc'),...light?[model('图像向量','image')]:[],produced(r)||r.status!=='done'?tool('索引与元数据','FAISS + JSON'):tool('索引与元数据','未写入：没有可索引内容')];
 const box=el('div','','run-detail');
 if(r.note)box.append(el('p',r.note));
 box.append(el('p',`流水线：${pipelineNames[r.pipeline||'light']} · OCR 部署：${deployName(r.deploy)} · OCR 实现：${implName(r.impl)}${r.ocr_used===false&&r.impl!=='none'?'（本次输入无 PDF，未使用）':''} · PDF：${pdfName(r)} · ${modeName(r)} · 目录：${r.dirs.join('、')}`));
 for(const [i,cells] of [['步骤','模型 / 工具','精度','设备'],...steps].entries()){
  const line=el('div','',i?'run-step':'run-step head');
  line.append(...cells.map(c=>el('span',c)));box.append(line);
 }
 return box;
}
function runsView(){
 const box=$('#libRunsBox');box.hidden=!data.runs.length;
 box.querySelector('summary').textContent=`建库记录 / Build history（${count(data.runs.length)}，清库后保留）`;
 const device=v=>v?.split(' · ').pop().replace(/^Intel (Core .+ (?=CPU$))?/,'')||'—';
 $('#libRuns').replaceChildren(...pinnedFirst(data.runs).flatMap(r=>{
  const line=el('tr',''),pick=el('input',''),first=el('td','');
  pick.type='checkbox';pick.checked=chosen.has(r.ts);pick.setAttribute('aria-label','加入对比');
  pick.onchange=()=>{pick.checked?chosen.add(r.ts):chosen.delete(r.ts);compareView()};
  first.append(pick);line.append(first);
  const when=new Date(r.ts),short=when.toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false});
  for(const cell of [short,r.name,pipelineName(r),modeName(r),(statuses[r.status]||r.status)+(produced(r)||r.status!=='done'?'':' · 无可索引内容'),
    `${count(r.files)} / ${count(r.failed)}`,count(r.chunks),count(r.images),num(r.seconds),
    rate(r.stages,'ocr'),rate(r.stages,'doc'),rate(r.stages,'image'),`${device(r.models.doc||r.models.vllm_vl_embedding)} / ${device(r.models.image)}`])line.append(el('td',cell));
  line.children[1].title=when.toLocaleString();
  // Records are told apart by their time, so a name is free to change or repeat.
  const tools=el('span','','recordTools');
  tools.append(...recordTools(r.name,r.pinned,{pin:()=>pinRun(r),rename:()=>renameRun(r),remove:()=>deleteRun(r),
   chart:()=>showLoad('run',r.ts,`建库 · ${r.name}`,true)}));
  line.children[2].append(tools);
  // The pipeline cell opens what this build ran.
  const cell=line.children[3],show=el('button',`${opened.has(r.ts)?'▾':'▸'} ${cell.textContent}`,'run-open');
  show.type='button';show.title='查看流水线与模型部署';show.setAttribute('aria-expanded',opened.has(r.ts));
  show.onclick=()=>{if(!opened.delete(r.ts))opened.add(r.ts);runsView()};
  cell.replaceChildren(show);
  if(!opened.has(r.ts))return [line];
  const detail=el('tr',''),wide=el('td','');
  wide.colSpan=line.children.length;wide.append(runDetail(r));detail.append(wide);
  return [line,detail];
 }));
 compareView();
}
async function renameRun(r){
 const name=prompt('记录名称 / Name',r.name)?.trim();
 if(!name||name===r.name)return;
 fail();
 try{data.runs=(await post('library',{action:'rename_run',ts:r.ts,name})).runs;runsView();perfView()}catch(e){fail(e)}
}
async function pinRun(r){
 fail();
 try{data.runs=(await post('library',{action:'pin_run',ts:r.ts,pinned:!r.pinned})).runs;runsView()}catch(e){fail(e)}
}
async function deleteRun(r){
 if(!confirm(`删除记录“${r.name}”（${new Date(r.ts).toLocaleString()}）？\n只删除这条记录，已建好的资料库和原始文件保留。删除后无法恢复。`))return;
 fail();
 try{data.runs=(await post('library',{action:'delete_run',ts:r.ts})).runs;chosen.delete(r.ts);opened.delete(r.ts);runsView();perfView();chipView()}catch(e){fail(e)}
}
function csv(){
 const keys=Object.keys(stageNames),quote=v=>`"${String(v??'').replaceAll('"','""')}"`;
 const head=['time','name','pipeline','pdf','chunking','chunk_size','chunk_overlap','mode','ocr_workers','doc_workers','image_workers','status','dirs','files','failed','skipped','reused','chunks','images','seconds',
  'det_model','rec_model','doc_model','image_model',...keys.flatMap(k=>[`${k}_count`,`${k}_ms`,`${k}_busy_ms`])];
 const fields=['files','pages','page_ocr','ocr_images','chunks','images','parse_ms','pdftext_ms','render_ms','figures_ms','ocr_ms','doc_ms','image_ms','total_ms'];
 const kinds=['pdf','image','text'],measures=[...new Set(data.runs.flatMap(r=>(r.resources||[]).map(x=>x.name)))];
 head.push(...kinds.flatMap(k=>fields.map(f=>`${k}_${f}`)),...measures.flatMap(m=>[`${m} idle`,`${m} mean`,`${m} peak`]));
 const lines=data.runs.map(r=>[new Date(r.ts).toISOString(),r.name,r.pipeline||'light',r.pdf||'text',r.chunking||'paragraph',...sizeOf(r),r.mode||'serial',r.workers?.ocr,r.workers?.doc,r.workers?.image,r.status,r.dirs.join(' '),r.files,r.failed,r.skipped,r.reused,
  r.chunks,r.images,r.seconds,r.models.det,r.models.rec,r.models.doc||r.models.vllm_vl_embedding,r.models.image,
  ...keys.flatMap(k=>{const s=r.stages.find(x=>x.key===k);return [s?.count,s?.ms,s&&active(s)]}),
  ...kinds.flatMap(k=>fields.map(f=>r.kinds?.[k]?.[f])),
  ...measures.flatMap(m=>{const x=r.resources?.find(v=>v.name===m);return [x?.idle,x?.mean,x?.peak]})]);
 const a=el('a','');a.download='library-builds.csv';
 a.href=URL.createObjectURL(new Blob(['\ufeff'+[head,...lines].map(l=>l.map(quote).join(',')).join('\r\n')],{type:'text/csv'}));
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
// A configuration is what decides how a build runs: models, devices and concurrency.
// The services a build of the current setup would call, as the server records them: [service, device, card].
function placements(){
 const ocr=noOcr()||noPdf()?[]:ownSplit()?['det','rec'].map(effective):ocrSteps().map(o=>o.s);
 const used=[...ocr,pipeline()==='multimodal'?vlEmbed():effective('doc'),...hasImage(pipeline())?[imagePick()]:[]];
 return [...new Map(used.filter(Boolean).map(s=>[s.id,[s.id,s.device,s.cards>1?s.card??cardOf(s):null]])).values()]
  .sort((a,b)=>a[0]<b[0]?-1:1);
}
const currentConfig=()=>({route:route(),image:hasImage(pipeline())?imagePick()?.id||'':'',workers:workers(),pipeline:pipeline(),pdf:pdfMode(),chunking:chunking(),...cut(),impl:impl(),deploy:deploy(),ocr:ocrSetup(),services:placements()});
// What was saved before the services were recorded does not say what it ran on: it has no key
// to compare by, except without them (placed=false).
const configKey=(c,placed=true)=>{
 if(placed&&!c.services)return null;
 const kind=c.pipeline||'light',light=hasImage(kind),ocr=normalOcr(c);
 const [det,rec]=ocr.impl==='none'?[]:[c.route.det,c.route.rec];
 return JSON.stringify([kind,placed?c.services:[det,rec,c.route.doc,light&&c.image,
   Object.keys(ocr.steps).sort().map(step=>[step,ocr.steps[step].device])],
  c.workers&&[c.workers.ocr,c.workers.doc,light&&c.workers.image],c.pdf||'text',c.chunking||'paragraph',...sizeOf(c),ocr.impl,ocr.deploy]);
};
// Whether two configurations say the same, as far as the saved one says anything.
const sameConfig=(saved,now)=>configKey(saved,!!saved.services)===configKey(now,!!saved.services);
// A build that indexed nothing has no time worth comparing.
const produced=r=>!r.note&&(r.chunks||0)+(r.images||0)>0;
// only a published build measures what a configuration does
const sample=r=>r.published!==false&&produced(r);
function chipView(){
 if(!data||!info)return;
 const now=currentConfig();
 $('#libChips').replaceChildren(...data.presets.map(p=>{
  const chip=el('span','','lib-chip'),use=el('button',p.name),drop=el('button','×');
  const over=el('button','覆盖'),rename=el('button','改名');over.type=rename.type='button';
  const key=configKey(p),run=key&&data.runs.find(r=>r.status==='done'&&!r.reused&&sample(r)&&r.config&&configKey(r.config)===key);
  const wire=route(),same=sameConfig(p,now)&&(!!p.services||Object.entries(p.route).every(([k,v])=>wire[k]===v||noOcr()&&(k==='det'||k==='rec')));
  use.type=drop.type='button';use.setAttribute('aria-pressed',same);
  use.append(el('small',run?`${num(run.seconds)} s / ${count(run.files)} 文件`:'未实测'));
  use.title=run?`最近实测 ${new Date(run.ts).toLocaleString()} · ${run.dirs.join('、')}`:'用此配置建库后显示耗时';
  use.onclick=()=>applyPreset(p);
  if(!pipelines.includes(p.pipeline)){
   use.disabled=over.disabled=rename.disabled=true;
   use.lastChild.textContent='旧配置（已停用流水线）';use.title='这种流水线不再建库，只能删除';
  }
  drop.title='删除此配置';drop.onclick=()=>{if(confirm(`删除配置 ${p.name}？`))storePreset(p.name,null)};
  over.title='用当前 02 和 03 的设置覆盖此配置';
  over.onclick=()=>{if(confirm(`用当前设置覆盖配置 ${p.name}？`))storePreset(p.name,currentConfig())};
  rename.title='改名';
  rename.onclick=()=>{const to=prompt('新名称',p.name);if(to?.trim()&&to.trim()!==p.name)storePreset(p.name,null,to.trim())};
  chip.append(use,over,rename,drop);return chip;
 }));
}
// Applies what a saved configuration says about the build itself; models and OCR stay as 01 has them.
function applyPreset(p){
 fail();forgetJump();
 $('#libPipeline').value=localStorage.libraryPipeline=p.pipeline;
 if(normalOcr(p).impl!=='none')$('#libPdf').value=localStorage.libraryPdf=p.pdf||'text';
 $('#libChunk').value=localStorage.libraryChunk=p.chunking||'paragraph';
 [$('#libSize').value,$('#libOverlap').value]=sizeOf(p);localStorage.libraryCut=JSON.stringify(sizeOf(p));
 $('#libMode').value=p.workers?'parallel':'serial';$('#libWorkers').hidden=!p.workers;
 if(p.workers)for(const s of document.querySelectorAll('[data-stage-workers]'))s.value=p.workers[s.dataset.stageWorkers];
 modelView();chipView();
 // a note beside the chips, not an error in 03
 text($('#libPresetNote'),!sameConfig(p,currentConfig())?'提示：此配置保存时用的模型或 OCR 与当前选择不同；建库按当前选择执行，要完全复现请先改选（模型在 02，OCR 在 01）。':'');
}
async function storePreset(name,config,rename){
 fail();
 try{data.presets=(await post('library',{action:'preset',name,config,rename})).presets;chipView()}catch(e){fail(e)}
}
function savePreset(){
 const config=currentConfig(),w=config.workers;
 const roles=ownSplit()?buildRoles:['doc'];
 const used=roles.map(effective).concat(Object.values(config.ocr.steps),config.image?imagePick():[]);
 const how=w?`并行 ${w.ocr}/${w.doc}${hasImage(config.pipeline)?`/${w.image}`:''}`:'串行';
 const name=prompt('配置名称',`${pipelineNames[config.pipeline]}${config.pdf==='ocr'?' · PDF 全部 OCR':''}${config.chunking==='merge'?' · 合并短段落':''}${cutName(config)==='400 / 40'?'':` · ${cutName(config)} 字`} · ${how} · ${[...new Set(used.map(s=>s?.device&&deviceName(s.device)).filter(Boolean))].join('+')}`);
 if(name?.trim())storePreset(name.trim(),config);
}
// The online chain offers each library as an index.
async function syncIndexes(){
 const session=await post('session');
 info.indexes=session.indexes;info.index_models=session.index_models;info.index_pipelines=session.index_pipelines;indexes(info.indexes);
}
async function reload(changed=false){
 const asked=boot,next=await get('/library');
 adopt(next.job,asked);
 if(next.list_ver===undefined||next.boot===boot&&next.list_ver>=listVer){
  // what had ended before the page was opened needs no wrapping up
  if(!data&&ended(job))wrapped.add(job.id);
  listVer=next.list_ver||0;data=next;
 }
 folderView();libraryList();jobView();runsView();perfView();modelView();chipView();
 if(changed)await syncIndexes();
}
// Once for every job seen to have ended, whether or not it was seen running.
async function wrapUp(){
 if(!data||!ended(job)||wrapped.has(job.id))return false;
 const id=job.id;wrapped.add(id);
 try{await reload(job.published===true)}catch(e){wrapped.delete(id);throw e}
 return true;
}
let timer;
async function poll(){
 clearTimeout(timer);
 try{
  const before=job.status;
  const asked=boot;
  adopt((await get('/library/job')).job,asked);
  jobView();
  if(!job.id&&busy(before)&&!busy(job.status))await reload(true);
  else if(!await wrapUp()){perfView();modelView()}
 }catch{}
 clearTimeout(timer);timer=setTimeout(poll,busy(job.status)||job.active?.length?1000:5000);
}
function results(found,library=''){
 $('#libResults').scrollTop=0;
 const steps={text:'文本检索',rerank:'重排',image:'图像检索',vl:'多模态召回'};
 $('#libNote').textContent=[...found.notes,...Object.entries(found.ms).map(([k,v])=>`${steps[k]} ${num(v)} ms`)].join(' · ');
 const name=encodeURIComponent(library),gen=encodeURIComponent(found.gen||'');
 const source=r=>{
  const image=el('img','');image.src=`/library/thumb?name=${name}&gen=${gen}&id=${r.thumb}`;image.alt=r.file;image.loading='lazy';
  image.onerror=()=>image.replaceWith(el('small','结果已过期，请重新检索 / Results expired'));
  return image;
 };
 const where=r=>`${r.file}${r.origin==='file'?'':` · 第 ${r.page} 页`}${{scan:' · 扫描页',figure:' · 插图'}[r.origin]||''}`;
 const scored=r=>r.recall==null?num(r.score):`重排 ${num(r.score)} · 召回 ${num(r.recall)}`;
 $('#libImages').replaceChildren(...found.images.map(r=>{
  const card=el('figure','');
  card.append(source(r),el('figcaption',`${where(r)} · ${num(r.score)}`));
  return card;
 }));
 // A multimodal library answers with one list: passages and pictures in the order of their scores.
 // Each recall route of a picture has a score on its own scale, so they are named one by one.
 const recalled=r=>`${r.recall==null?'':`重排 ${num(r.score)} · `}${Object.entries(r.routes).map(([route,score])=>`${route} 召回 ${num(score)}`).join(' · ')}`;
 $('#libTexts').replaceChildren(...[...found.mixed||[],...found.text].map(r=>{
  const item=el('li','');
  if(r.kind==='picture')item.append(el('small',`图片 · ${where(r)} · ${recalled(r)}`),source(r));
  else item.append(el('small',`${r.file} · 第 ${r.page} 页 · ${scored(r)}`),el('div',r.text));
  return item;
 }));
}
const vlMissing='请在 02 选择多模态向量 / 重排（01 需先部署）';
let searches=0,shown='';
// Whichever way another library comes to be selected, what was found or is still asked for belongs to the one before.
function selected(){
 if($('#libSelect').value===shown)return;
 shown=$('#libSelect').value;searches++;results({notes:[],ms:{},images:[],text:[]});
}
async function search(extra){
 // A step the search needs and has no model is stopped here, before the server picks one itself.
 const kind=data?.libraries.find(l=>l.name===$('#libSelect').value)?.pipeline||'light';
 const absent=(kind==='multimodal'?['vl_embedding','vl_rerank']:extra.picture?['image']:['query_embedding',hasImage(kind)?'image':'rerank'])
  .filter(role=>(extraRole(role)||isModel(role))&&!chainService(role));
 if(absent.length){$('#libNote').textContent='';return fail(Error(kind==='multimodal'?vlMissing:absent.map(noModel).join('；')))}
 fail();$('#libNote').textContent='检索中 / Searching';
 const name=$('#libSelect').value,number=++searches;
 try{
  const found=await post('library',{action:'search',name,route:route(),image:imagePick()?.id||'',...vlChoice()?{vl:vlChoice()}:{},...extra});
  if(number===searches)results(found,name);
 }catch(e){if(number===searches){$('#libNote').textContent='';fail(e)}}
}
$('#libPipeline').value=!localStorage.libraryPipeline?'multimodal':pipelines.includes(localStorage.libraryPipeline)?localStorage.libraryPipeline:'textpdf';
$('#libPdf').value=localStorage.libraryPdf==='text'?'text':'ocr';
$('#libImpl').value=implNames[localStorage.ocrImpl]&&localStorage.ocrImpl!=='none'?localStorage.ocrImpl:'official';
$('#libDeploy').onchange=()=>{localStorage.ocrDeploy=$('#libDeploy').value;modelView();chipView()};
$('#libImpl').onchange=()=>{localStorage.ocrImpl=impl();$('#ocrForced').hidden=true;modelView();chipView()};
// The recogniser of the split VL pipeline is started before the layout service that calls it.
$('#ocrStartAll').onclick=async()=>{await startAll((vl()&&!whole()?[...ocrNeeded].reverse():ocrNeeded).filter(s=>startable(s)&&s.managed),ocrCard);ocrView()};
$('#ocrLinked').onchange=()=>{localStorage.ocrLinked=$('#ocrLinked').checked?'1':'0';ocrView()};
$('#ocrStopAll').onclick=()=>stopAll();
// The model chips of 03 (build and search) follow every service refresh, like the OCR rows of 01.
afterServices=modelView;
$('#libStd').onchange=()=>{localStorage.ocrDevice=$('#libStd').value;modelView();chipView()};
$('#libChunk').value=localStorage.libraryChunk==='paragraph'?'paragraph':'merge';
try{[$('#libSize').value,$('#libOverlap').value]=JSON.parse(localStorage.libraryCut)}catch{}
$('#libSize').oninput=$('#libOverlap').oninput=()=>{localStorage.libraryCut=JSON.stringify([cut().size,cut().overlap]);modelView();chipView()};
$('#libChunk').onchange=()=>{localStorage.libraryChunk=chunking();modelView();chipView()};
$('#libPdf').onchange=()=>{localStorage.libraryPdf=pdfMode();modelView();chipView()};
$('#libPipeline').onchange=()=>{localStorage.libraryPipeline=pipeline();forgetJump();$('#ocrForced').hidden=true;modelView();chipView();deployedView()};
$('#libMode').onchange=()=>{$('#libWorkers').hidden=$('#libMode').value==='serial';chipView()};
for(const s of document.querySelectorAll('[data-stage-workers]'))s.onchange=chipView;
$('#libSavePreset').onclick=savePreset;
$('#libDraft').onclick=()=>{describe();modelView()};
$('#libReload').onclick=()=>reload().catch(fail);
$('#libSelect').onchange=()=>{selected();libraryInfo();modelView()};
$('#libBuild').onclick=async()=>{
 // a build only embeds; the reranker is needed when the library is searched
 if(pipeline()==='multimodal'&&!vlEmbed())return fail(Error('请在 02 选择多模态向量（01 需先部署）'));
 forgetJump();fail();gate('libBuild','启动中');
 try{
  const asked=boot;
  adopt((await post('library',{action:'build',pipeline:pipeline(),pdf:pdfMode(),chunking:chunking(),...cut(),ocr:ocrSetup(),name:$('#libName').value.trim(),dirs:[...picked],route:route(),image:imagePick()?.id||'',...pipeline()==='multimodal'?{vl:{vllm_vl_embedding:vlEmbed().id}}:{},
   reuse:$('#libReuse').checked,workers:workers()})).job,asked);
  // A short build may already be over before the first poll.
  if(busy(job.status)){jobView();poll()}
  else if(!job.id)await reload(true);
  else await wrapUp();
 }catch(e){fail(e)}
 modelView();
};
$('#libCancel').onclick=()=>post('library',{action:'cancel',job_id:job.id}).catch(fail);
$('#libDelete').onclick=async()=>{
 const name=$('#libSelect').value;
 if(!confirm(`删除资料库 ${name}？原始文件不受影响。`))return;
 fail();
 try{await post('library',{action:'delete',name});results({notes:[],ms:{},images:[],text:[]});await reload(true)}catch(e){fail(e)}
};
$('#libClear').onclick=async()=>{
 if(!confirm(`清库：删除全部 ${data.libraries.length} 个资料库？原始文件和建库记录保留。`))return;
 fail();
 try{await post('library',{action:'clear'});results({notes:[],ms:{},images:[],text:[]});await reload(true)}catch(e){fail(e)}
};
$('#libCsv').onclick=csv;
const words=()=>{const query=$('#libQuery').value.trim();if(query&&$('#libSelect').value)search({query})};
$('#libSearch').onclick=words;
$('#libQuery').onkeydown=e=>{if(e.key==='Enter')words()};
$('#libPictureButton').onclick=()=>$('#libPicture').click();
$('#libPicture').onchange=async e=>{
 const file=e.target.files[0];e.target.value='';
 if(!file)return;
 if(file.size>4*1024**2)return fail(Error('查询图片不超过 4 MB / Picture too large'));
 search({picture:await encoded(file)});
};
whenLoaded(()=>{
 reload().catch(fail);
 timer=setTimeout(poll,1000);setInterval(()=>{modelView();chipView()},2000);
});
})();
