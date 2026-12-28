"""The hub's model table page: which platform gets which model, editable in the browser."""

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>模型配置 / Models</title>
<style>body{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#162f45}
h1{margin:0 0 4px}p{color:#5b7083;margin:4px 0 12px}
.bar{display:flex;gap:10px;align-items:center;margin:0 0 10px;flex-wrap:wrap}button{font:inherit;padding:5px 12px}
.wrap{overflow:auto;max-height:calc(100vh - 190px);border:1px solid #dde7ee}
table{border-collapse:separate;border-spacing:0}td,th{padding:6px 10px;border-bottom:1px solid #dde7ee;background:#fff;white-space:nowrap}
thead th{position:sticky;top:0;background:#f1f6fa;z-index:2;vertical-align:bottom;text-align:center}
.name{position:sticky;left:0;z-index:1;text-align:left;white-space:normal;min-width:220px;max-width:300px;border-right:1px solid #dde7ee}
thead .name{z-index:3}tr.group td{background:#e7f0f7;font-weight:600;position:static}
td.pick{text-align:center}td.pick small{display:block;color:#8296a8}small.have{color:#18794e!important}small.todo{color:#b25e09!important}
th small{display:block;font-weight:400;color:#5b7083}th button{margin-top:4px;padding:2px 8px;font-size:13px}
#msg{color:#b25e09}</style>
<h1>模型配置 / Models</h1>
<p><a href="/">← 平台</a> · 勾选即表示该平台应部署这个模型。新平台部署按这张表执行；已有平台点“按配置更新”补齐缺少的模型。取消勾选不会删除已装的模型。</p>
<div class="bar"><button id="save">保存 / Save</button><button id="probe">检查已安装状态</button><span id="msg" role="status"></span></div>
<div class="wrap"><table id="table"></table></div>
<script>
const $=s=>document.querySelector(s);let data=null,dirty=false;
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e};
const headers={'Content-Type':'application/json','X-Campus-UI':'1'};
const kindName={b70:'B70 平台',igpu:'无 B70 平台'};
function columns(){
 return [...['b70','igpu'].map(k=>({section:'defaults',key:k,kind:k,title:'新平台默认',sub:kindName[k]})),
  ...data.platforms.map(p=>({section:'platforms',key:p.name,kind:p.kind,title:p.name,sub:p.source?'模型来源':p.kind?kindName[p.kind]:'未检查',platform:p}))];
}
function chosen(c){
 const own=data.config[c.section][c.key];
 if(own)return own;
 const base=c.section==='platforms'?data.config.defaults[c.kind]:null;
 return base||data.items.filter(i=>i.kinds.includes(c.kind)).map(i=>i.id);
}
function toggle(c,id,on){
 const set=new Set(chosen(c));on?set.add(id):set.delete(id);
 data.config[c.section][c.key]=data.items.map(i=>i.id).filter(i=>set.has(i));dirty=true;$('#msg').textContent='有未保存的修改';
}
function render(){
 const cols=columns(),head=el('thead'),top=el('tr');top.append(el('th','模型 / 框架 / 精度 / 设备','name'));
 for(const c of cols){
  const th=el('th',c.title);th.append(el('small',c.sub));
  if(c.platform&&!c.platform.source){const b=el('button','按配置更新');b.disabled=!!c.platform.job;b.onclick=()=>apply(c.key);th.append(b);
   if(c.platform.job)th.append(el('small',c.platform.job))}
  top.append(th);
 }
 head.append(top);const body=el('tbody');let group='';
 for(const i of data.items){
  if(i.group!==group){group=i.group;const tr=el('tr',null,'group'),td=el('td',group);td.colSpan=cols.length+1;tr.append(td);body.append(tr)}
  const tr=el('tr'),name=el('td',null,'name');name.append(el('b',i.title),el('br'),el('small',`${i.engine} · ${i.precision} · ${i.devices} · 约 ${i.size} GB${i.note?' · '+i.note:''}${i.memory?` · 内存需 ${i.memory} GB 以上`:''}`));
  tr.append(name);
  for(const c of cols){
   const td=el('td',null,'pick');
   if(c.platform?.source){td.append(el('small',c.platform.ids.includes(i.id)?'已装':'—',c.platform.ids.includes(i.id)?'have':''))}
   else if(c.kind&&!i.kinds.includes(c.kind))td.textContent='—';
   else if(!c.kind)td.append(el('small','请先检查'));
   else{
    const box=el('input');box.type='checkbox';box.checked=i.required||chosen(c).includes(i.id);box.disabled=i.required;
    box.setAttribute('aria-label',`${c.title} ${i.title} ${i.precision}`);box.onchange=()=>toggle(c,i.id,box.checked);td.append(box);
    if(c.platform?.ids){const has=c.platform.ids.includes(i.id);td.append(el('small',has?'已装':box.checked?'未装':'',has?'have':'todo'))}
   }
   tr.append(td);
  }
  body.append(tr);
 }
 $('#table').replaceChildren(head,body);
}
async function load(keep){
 const fresh=await (await fetch('/models',{cache:'no-store'})).json();
 if(keep&&dirty)fresh.config=data.config;
 data=fresh;$('#probe').disabled=data.probing;$('#probe').textContent=data.probing?'检查中…':'检查已安装状态';render();
}
async function save(){
 const r=await fetch('/models',{method:'POST',headers,body:JSON.stringify(data.config)});
 if(!r.ok){$('#msg').textContent=(await r.json()).error;return false}
 dirty=false;$('#msg').textContent='已保存';await load();return true;
}
async function apply(name){
 if(!confirm(`按配置更新 ${name}？会先保存当前配置，复制缺少的模型，并重启该平台的页面服务。`))return;
 if(!await save())return;
 const r=await fetch('/update',{method:'POST',headers,body:JSON.stringify({names:[name],models:true})});
 $('#msg').textContent=r.ok?`已开始更新 ${name}，进度在平台页点“日志”看`:(await r.json()).error;load();
}
$('#save').onclick=save;
$('#probe').onclick=async()=>{await fetch('/probe',{method:'POST',headers,body:'{}'});load(true)};
load();setInterval(()=>load(true),5000);
</script></html>"""
