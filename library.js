'use strict';
// Dataset libraries: pick folders on the test machine, build, search words or a picture.
// Uses the helpers and the draft route of workbench.js, which loads first.
(()=>{
const imageRoles=['siglip','siglip_int8'],buildRoles=['det','rec','doc'];
const types={text:'文本',pdf:'PDF',image:'图片',other:'不支持'};
let data=null,job={status:'idle'},picked=new Set(JSON.parse(localStorage.libraryFolders||'[]')),models='';
const fail=e=>{const node=$('#libError');node.textContent=e?e.message:'';if(e)node.scrollIntoView({block:'nearest'})};
async function get(path){
 const r=await fetch(path);
 if(!r.ok)throw Error(`请求失败 / HTTP ${r.status}`);
 return r.json();
}
const imageServices=()=>services.filter(s=>s.roles.some(r=>imageRoles.includes(r)));
function modelView(){
 const list=imageServices(),select=$('#libImage'),signature=JSON.stringify(list.map(s=>[s.id,s.state]));
 if(signature!==models){
  models=signature;
  const chosen=select.value||localStorage.libraryImage;
  select.replaceChildren(...list.map(s=>new Option(`${s.model} · ${s.precision} · ${s.device}${s.state==='online'?'':'（未启动）'}`,s.id)));
  select.value=list.some(s=>s.id===chosen)?chosen:(list.find(s=>s.state==='online')||list[0])?.id||'';
 }
 if(!info)return;
 const used=buildRoles.map(k=>[labels[k].replace('↳ ',''),endpointFor(k,draftRoute[k])]);
 used.push(['图像向量',list.find(s=>s.id===select.value)]);
 $('#libModels').replaceChildren(...used.map(([name,s])=>
  el('span',`${name}：${s?`${s.model} · ${s.precision} · ${s.device}`:'无'}${s?.state==='online'?'':'（未启动）'}`,
     s?.state==='online'?'lib-on':'lib-off')));
 gates(used.every(([,s])=>s?.state==='online'));
}
function gates(online){
 const running=job.status==='running';
 gate('libBuild',running?'正在建库 / Building':!picked.size?'请勾选目录 / Pick a folder':!online?'请先在模型服务中启动未启动的模型 / Start the models first':'');
 $('#libCancel').hidden=!running;
 const none=!$('#libSelect').value;
 for(const id of ['libSearch','libPictureButton'])gate(id,none?'请先建库 / Build a library first':'');
 gate('libDelete',none?'没有资料库':running?'正在建库':'');
}
function folderView(){
 $('#libRoot').textContent=data.datasets+'/';
 const present=new Set(data.folders.map(f=>f.id));
 picked=new Set([...picked].filter(id=>present.has(id)));
 $('#libFolders').replaceChildren(...data.folders.map(f=>{
  const label=el('label','','lib-folder'),box=el('input','');
  box.type='checkbox';box.value=f.id;box.checked=picked.has(f.id);
  box.onchange=()=>{box.checked?picked.add(f.id):picked.delete(f.id);localStorage.libraryFolders=JSON.stringify([...picked]);modelView()};
  const counts=Object.entries(types).filter(([k])=>f[k]).map(([k,name])=>`${name} ${count(f[k])}`).join(' · ');
  label.append(box,el('b',f.id==='sample'?'示例数据 / sample':f.id),el('small',counts||'空目录'));
  return label;
 }));
}
function libraryList(){
 const select=$('#libSelect'),chosen=job.status==='done'?job.name:select.value;
 select.replaceChildren(...data.libraries.map(l=>new Option(l.name,l.name)));
 if(data.libraries.some(l=>l.name===chosen))select.value=chosen;
 libraryInfo();
}
function libraryInfo(){
 const found=data.libraries.find(l=>l.name===$('#libSelect').value);
 $('#libInfo').textContent=found?`${count(found.files)} / ${count(found.total)} 个文件 · 文本 ${count(found.chunks)} 块 · 图片 ${count(found.images)} 张`
  +`${found.complete?'':' · 未建完'} · ${new Date(found.updated).toLocaleString()} · ${found.dirs.join('、')}`:'';
}
function jobView(){
 const running=job.status==='running',bar=$('#libProgress');
 bar.hidden=!running;
 if(job.total){bar.max=job.total;bar.value=job.done}else bar.removeAttribute('value');
 const states={running:'建库中 / Building',done:'建库完成 / Built',stopped:'已取消，已处理的文件保留 / Cancelled',failed:'建库失败 / Failed'};
 $('#libState').textContent=states[job.status]?`${job.name} · ${states[job.status]}`:'';
 $('#libSummary').textContent=job.status==='idle'?'':
  `文件 ${count(job.done)} / ${count(job.total)}（沿用缓存 ${count(job.reused||0)}）· 文本 ${count(job.chunks||0)} 块 · 图片 ${count(job.images||0)} 张`
  +(job.elapsed_s!=null?` · ${num(job.elapsed_s)} s`:'')+(running&&job.current?` · ${job.current}`:'')+(job.message?` · ${job.message}`:'');
 const rows=[...(job.failed||[]).map(r=>['失败',r]),...(job.warnings||[]).map(r=>['提示',r]),...(job.skipped||[]).map(r=>['跳过',r])];
 const box=$('#libProblems');box.hidden=!rows.length;
 box.querySelector('summary').textContent=`失败 ${count(job.failed?.length||0)} · 跳过 ${count(job.skipped_count||0)} · 提示 ${count(job.warnings?.length||0)}`;
 box.querySelector('ul').replaceChildren(...rows.map(([kind,r])=>el('li',`${kind}：${r.file} — ${r.reason}`)));
}
async function reload(){
 data=await get('/library');job=data.job;
 folderView();libraryList();jobView();modelView();
}
async function poll(){
 try{
  const before=job.status;
  job=(await get('/library/job')).job;
  jobView();
  if(before==='running'&&job.status!=='running')await reload();else modelView();
 }catch{}
 setTimeout(poll,job.status==='running'?1000:5000);
}
function results(found){
 $('#libNote').textContent=[...found.notes,
  ...Object.entries(found.ms).map(([k,v])=>`${k==='text'?'文本':'图像'}检索 ${num(v)} ms`)].join(' · ');
 const name=encodeURIComponent($('#libSelect').value);
 $('#libImages').replaceChildren(...found.images.map(r=>{
  const card=el('figure',''),image=el('img','');
  image.src=`/library/thumb/${name}/${r.thumb}`;image.alt=r.file;image.loading='lazy';
  const origin={file:'',scan:' · 扫描页',figure:' · 插图'}[r.origin];
  card.append(image,el('figcaption',`${r.file}${r.origin==='file'?'':` · 第 ${r.page} 页`}${origin} · ${num(r.score)}`));
  return card;
 }));
 $('#libTexts').replaceChildren(...found.text.map(r=>{
  const item=el('li','');
  item.append(el('small',`${r.file} · 第 ${r.page} 页 · ${num(r.score)}`),el('div',r.text));
  return item;
 }));
}
async function search(extra){
 fail();$('#libNote').textContent='检索中 / Searching';
 try{
  results(await post('library',{action:'search',name:$('#libSelect').value,route:route(),image:$('#libImage').value,...extra}));
 }catch(e){$('#libNote').textContent='';fail(e)}
}
$('#libReload').onclick=()=>reload().catch(fail);
$('#libImage').onchange=()=>{localStorage.libraryImage=$('#libImage').value;modelView()};
$('#libSelect').onchange=()=>{libraryInfo();results({notes:[],ms:{},images:[],text:[]});modelView()};
$('#libBuild').onclick=async()=>{
 fail();gate('libBuild','启动中');
 try{
  job=(await post('library',{action:'build',name:$('#libName').value.trim(),dirs:[...picked],route:route(),image:$('#libImage').value})).job;
  jobView();
 }catch(e){fail(e)}
 modelView();
};
$('#libCancel').onclick=()=>post('library',{action:'cancel'}).catch(fail);
$('#libDelete').onclick=async()=>{
 const name=$('#libSelect').value;
 if(!confirm(`删除资料库 ${name}？原始文件不受影响。`))return;
 fail();
 try{await post('library',{action:'delete',name});results({notes:[],ms:{},images:[],text:[]});await reload()}catch(e){fail(e)}
};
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
reload().catch(fail);
setTimeout(poll,1000);setInterval(modelView,2000);
})();
