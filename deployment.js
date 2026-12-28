'use strict';
// Keep one live form per service so edits survive health updates and selection changes.
(() => {
 const drafts = new Map();
 let topology;
 function create(tag,text=''){
  const node=document.createElement(tag);
  node.textContent=text;
  return node;
 }
 function profile(s){
  const root=create('details'), fields=create('div'), effective=create('small'), message=create('div');
  const preview=create('button','生成配置 / Export'),apply=create('button','应用并重新加载 / Apply');
  const cpu=s.device==='CPU', bline=s.engine==='BLINE', initial=s.settings||s.defaults;
  const heading=create('summary',cpu?'CPU 核心配置 / Affinity':bline?'B-Line 启动配置 / Launch':'vLLM 启动配置 / Launch');
  root.append(heading,effective,fields);
  fields.className='toolbar';
  message.setAttribute('role','status');
  message.style.overflowWrap='anywhere';
  let read;
  function field(name,label,control){
   control.id='deployment-'+name;
   const wrapper=create('label',label+' ');
   wrapper.append(control);fields.append(wrapper);return control;
  }
  function number(name,label,value,min,max,step=1){
   return field(name,label,Object.assign(create('input'),{type:'number',value,min,max,step,required:true}));
  }
  function select(name,label,choices,value){
   const control=field(name,label,create('select'));
   for(const [key,text] of Object.entries(choices))control.add(new Option(text,key));
   control.value=String(value);return control;
  }
  if(cpu){
   const mode=select('mode','分配',{auto:'系统自动',total:'物理核总数',split:'分别指定 P / E'},initial.mode);
   const total=number('total','物理核',initial.total??1,1,1);
   const p=number('p','P 核',initial.p??1,0,1),e=number('e','E 核',initial.e??0,0,1);
   const mapping=create('small');
   root.append(mapping);
   const show=()=>{
    total.parentElement.hidden=mode.value!=='total';
    p.parentElement.hidden=e.parentElement.hidden=mode.value!=='split';
   };
   mode.onchange=show;show();
   if(!topology)topology=fetch('/topology',{cache:'no-store'}).then(async r=>{
    if(!r.ok)throw Error('无法读取核心拓扑 / Unavailable');
    return r.json();
   });
   topology.then(t=>{
    total.max=t.total;p.max=t.p;e.max=t.e;
    mode.querySelector('[value=split]').disabled=t.p+t.e!==t.total;
    mapping.textContent=`可用 ${t.total} 物理核 · P ${t.p} / E ${t.e} · 同核 SMT 一并分配 · `+
     t.cores.map(c=>`${c.kind}[${c.cpus.join(',')}]`).join(' ');
   },err=>{mapping.textContent=err.message;mode.disabled=true;topology=null});
   read=()=>mode.value==='split'?{mode:'split',p:p.valueAsNumber,e:e.valueAsNumber}:
    mode.value==='total'?{mode:'total',total:total.valueAsNumber}:{mode:'auto'};
  }else if(bline){
   const tokens=(name,label,sizes,value)=>select(name,label,{0:'默认',...Object.fromEntries(sizes.map(k=>[k*1024,k+'k']))},value);
   const context=tokens('context','上下文上限',[8,32,64,128,256,512,1024],initial.max_context);
   const pool=tokens('pool','缓存总量',[32,64,128,256,512,1024,2048],initial.kv_pool_tokens);
   const cap=number('cap','显存预算 GiB',initial.vram_cap_gib,0,32,.5);
   const reserve=number('reserve','预留显存 GiB',initial.reserve_gib,.25,28,.25);
   const notes=create('ul');
   for(const [name,what] of [
    ['上下文上限（XEN_CONTEXT）','单个请求的提示加回答最多多少 token。默认 1024k。相当于 vLLM 的 max_model_len。'],
    ['缓存总量（XEN_KV_POOL_TOKENS）','所有请求共用的 KV 缓存，占显存的主要可调部分。默认自动：单卡把放完权重后剩下的显存都用上。不能小于上下文上限。'],
    ['显存预算（XEN_VRAM_CAP_GIB）','每张卡最多按这么多显存做规划，0 为不限。只是预算，不是硬上限。最接近 vLLM 的 gpu_memory_utilization；压得太低时部分专家层放不进显存，会变慢。'],
    ['预留显存（XEN_RESERVE）','加载后每张卡至少空出这么多，给其他模型用。默认 0.25 GiB；调大同样可能挤出专家层而变慢。']]){
    const item=create('li');item.append(create('b',name),' '+what);notes.append(item);
   }
   root.append(notes);
   read=()=>({vram_cap_gib:cap.valueAsNumber,reserve_gib:reserve.valueAsNumber,
    kv_pool_tokens:+pool.value,max_context:+context.value});
  }else{
   const memory=number('memory','显存比例',initial.gpu_memory_utilization,.5,.90,.01);
   // The usual sizes in k (1k = 1,024 tokens), or one typed in.
   const sizes=[1,2,4,5,6,8,10,16,32,64,100,128,256],given=initial.max_model_len/1024;
   const length=select('length','上下文上限',{...Object.fromEntries(sizes.map(k=>[k*1024,k+'k'])),custom:'自定义…'},
    sizes.includes(given)?initial.max_model_len:'custom');
   // an object lists its number keys in rising order already, with 自定义 last
   const own=Object.assign(create('input'),{type:'text',size:6,placeholder:'如 24k',value:sizes.includes(given)?'':given+'k'});
   own.setAttribute('aria-label','自定义上下文上限');length.parentElement.append(' ',own);
   const showOwn=()=>{own.hidden=length.value!=='custom'};
   length.onchange=showOwn;showOwn();
   const tokens=()=>{
    if(length.value!=='custom')return +length.value;
    const m=/^\s*(\d+)\s*k\s*$/i.exec(own.value);
    if(!m||+m[1]<1||+m[1]>256)throw Error('上下文上限请写成 1k–256k，如 24k / Use 1k–256k');
    return +m[1]*1024;
   };
   const seqs=number('sequences','并行序列',initial.max_num_seqs,1,4);
   // Only a machine with several cards of its own can split or replicate the large model.
   const cards=(detected.gpus||[]).filter(g=>!g.integrated).reduce((n,g)=>n+g.count,0);
   const tp=select('tp','TP 张量并行',Object.fromEntries([1,2,4].filter(n=>n===1||n<=cards).map(n=>[n,n])),initial.tensor_parallel_size??1);
   const dp=select('dp','DP 数据并行',Object.fromEntries([1,2,3,4].filter(n=>n===1||n<=cards).map(n=>[n,n])),initial.data_parallel_size??1);
   const need=create('small');
   const count=()=>{need.textContent=`占用 ${tp.value*dp.value} / ${cards} 张卡`+(tp.value*dp.value>cards?' · 超过卡数':'')};
   tp.onchange=dp.onchange=count;count();
   if(cards>1)fields.append(need);else tp.parentElement.hidden=dp.parentElement.hidden=true;
   select('mtp','MTP',{off:'不启用'},'off').disabled=true;
   number('tokens','推测 token',0,0,0).disabled=true;
   root.append(create('small',s.mtp_reason));
   read=()=>({gpu_memory_utilization:memory.valueAsNumber,max_model_len:tokens(),
    max_num_seqs:seqs.valueAsNumber,mtp:false,num_speculative_tokens:0,
    tensor_parallel_size:+tp.value,data_parallel_size:+dp.value});
  }
  const hint=create('small');
  root.append(preview,apply,hint,message);
  async function submit(change){
   let settings;
   message.classList.remove('bad');
   try{settings=read()}catch(err){message.textContent=err.message;message.classList.add('bad');return}
   if(change&&!confirm(`确认应用到 ${s.model} · ${deviceName(s.device)}？会重启该服务，所有正在使用它的人都会受影响。`))return;
   busy(true);document.querySelector('#stop').disabled=true;
   message.textContent=change?'正在应用 / Applying…':'正在校验 / Checking…';
   try{
    if(change){
     const reply=await post('service',{id:s.id,action:'apply',settings,confirm:true});
     message.textContent=reply.message;
     for(const side of Object.keys(steps)){
      const step=steps[side];
      if(step.preview?.services?.some(v=>v.id===s.id)){
       step.prepared=null;
       document.querySelector('#'+side+'Prep').textContent='配置已变更，请重新预热 / Warm again';
      }
     }
    }else{
     const data=await post('deployment',{id:s.id,settings});
     const link=create('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
     link.download='campus-deployment.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000);
     message.textContent='仅配置草稿，未应用 / Not applied'+(data.cpus?.length?' · CPU '+data.cpus.join(','):'');
    }
   }catch(err){message.textContent=err.message;message.classList.add('bad')}
   finally{if(change)await refreshServices();busy(false)}
  }
  preview.onclick=()=>submit(false);
  apply.onclick=()=>submit(true);
  return {root,update(service,locked){
   let detail='当前未核实 / Unverified';
   if(service.verified&&service.settings){
    const active=service.settings;
    const k=v=>v?v/1024+'k':'默认';
    detail=bline?`生效 · 上下文 ${k(active.max_context)} · 缓存 ${k(active.kv_pool_tokens)} · 显存预算 ${active.vram_cap_gib||'不限'} · 预留 ${active.reserve_gib} GiB`:
     cpu?`生效 · ${active.mode} · 逻辑 CPU ${service.cpus.join(', ')}`:
     `生效 · 显存 ${active.gpu_memory_utilization} · 上下文 ${active.max_model_len%1024?active.max_model_len.toLocaleString('en-US'):active.max_model_len/1024+'k'} · 并行序列 ${active.max_num_seqs} · TP ${active.tensor_parallel_size??1} · DP ${active.data_parallel_size??1} · MTP ${active.mtp?'On':'Off'}`;
   }else if(service.state==='stopped')detail='未启动 · 下列配置尚未生效';
   effective.textContent=detail;
   apply.disabled=locked||!service.managed;
   preview.disabled=locked;
   hint.textContent=locked?'请等待当前操作结束 / Busy':!service.managed?
    service.reason:'应用将启动或重启此服务 · 需重新预热';
   apply.title=hint.textContent;
  }};
 }
 window.renderDeployment=(s,locked)=>{
  const host=document.querySelector('#deployment');
  if(!host)return;
  host.hidden=!s.defaults;
  if(host.hidden)return;
  if(!drafts.has(s.id))drafts.set(s.id,profile(s));
  const form=drafts.get(s.id);
  if(host.firstChild!==form.root)host.replaceChildren(form.root);
  form.update(s,locked);
 };
})();
