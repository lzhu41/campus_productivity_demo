// The drawing of the two pipeline diagrams of 02, on React Flow. workbench.js makes the cards and
// keeps updating them in place; here they are only laid out, placed in nodes and joined by lines.
// Build: cd ui && npm install && npm run build  (writes ../chart.js and ../chart.css)
import {useLayoutEffect,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {ReactFlow,Handle,Position,applyNodeChanges} from '@xyflow/react';
import '@xyflow/react/dist/base.css';

function Card({data}){
  const box=useRef(null);
  useLayoutEffect(()=>{if(box.current.firstChild!==data.card)box.current.replaceChildren(data.card)},[data.card]);
  // lines are routed below, React Flow only needs each end of an edge to have a handle
  return <>
    <Handle type="target" position={Position.Left} isConnectable={false}/>
    <div ref={box}/>
    <Handle type="source" position={Position.Right} isConnectable={false}/>
  </>;
}
function Line({data}){
  return <>
    <path className={data.kind} d={data.d} transform={data.transform}/>
    {data.head&&<path className="head" d={data.head}/>}
  </>;
}
const nodeTypes={card:Card},edgeTypes={line:Line};
const still={nodesDraggable:false,nodesConnectable:false,nodesFocusable:false,edgesFocusable:false,
  elementsSelectable:false,panOnDrag:false,panOnScroll:false,zoomOnScroll:false,zoomOnPinch:false,
  zoomOnDoubleClick:false,preventScrolling:false,autoPanOnNodeFocus:false,disableKeyboardA11y:true,
  deleteKeyCode:null,selectionKeyCode:null,multiSelectionKeyCode:null,panActivationKeyCode:null,
  zoomActivationKeyCode:null,minZoom:1,maxZoom:1};

const charts=new Map();

function render(chart){
  const {items,size}=chart;
  // a grid is as wide as it has to be, centred; its host scrolls when that is too wide
  Object.assign(chart.mount.style,{width:size.width?`${size.width}px`:'',margin:'0 auto'});
  chart.root.render(<div style={{width:'100%',height:size.height}}>
    <ReactFlow {...still} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
      nodes={chart.nodes} edges={chart.edges}
      onNodesChange={changes=>{
        chart.nodes=applyNodeChanges(changes,chart.nodes);
        queueMicrotask(()=>items===chart.items&&render(chart));
      }}/>
  </div>);
}

// The grid of a build: tracks as wide and high as their largest card, everything centred in its
// place. An item may span several rows from the first.
function grid(items){
  const gapX=22,gapY=10,widths=[],heights=[];
  for(const i of items){
    i.ml=parseFloat(getComputedStyle(i.card).marginLeft)||0;
    i.w=i.card.offsetWidth;i.h=i.card.offsetHeight;
    widths[i.col]=Math.max(widths[i.col]||0,i.w+i.ml);
    if(i.rows===1)heights[i.row]=Math.max(heights[i.row]||0,i.h);
  }
  for(const i of items)if(i.rows>1){
    let sum=gapY*(i.rows-1);
    for(let r=i.row;r<i.row+i.rows;r++)sum+=heights[r]||0;
    if(i.h>sum)for(let r=i.row;r<i.row+i.rows;r++)heights[r]=(heights[r]||0)+(i.h-sum)/i.rows;
  }
  const starts=(sizes,gap)=>{
    const at=[];let end=0;
    for(let k=1;k<sizes.length;k++){at[k]=end;end+=(sizes[k]||0)+gap}
    return [at,end-gap];
  };
  const [xs,width]=starts(widths,gapX),[ys,height]=starts(heights,gapY);
  for(const i of items){
    const last=i.row+i.rows-1,span=ys[last]+heights[last]-ys[i.row];
    i.x=Math.round(xs[i.col]+(widths[i.col]-i.w-i.ml)/2);
    i.y=Math.round(ys[i.row]+(span-i.h)/2);
  }
  return {width:Math.ceil(width),height:Math.ceil(height)};
}

// A chain runs in rows that turn back, so that each arrow points at the next card.
function chain(items,weights,width){
  const phone=matchMedia('(max-width:600px)').matches,wide=matchMedia('(min-width:1201px)').matches;
  const share=phone?[1]:wide?weights.wide:weights.narrow,columns=share.length,gap=phone?16:18;
  const unit=(width-gap*(columns-1))/share.reduce((a,b)=>a+b,0);
  const left=[];share.reduce((at,w,k)=>{left[k]=at;return at+w*unit+gap},0);
  items.forEach((i,n)=>{
    const row=Math.floor(n/columns),across=n%columns;
    i.row=row;i.col=row%2?columns-1-across:across;
    i.ml=0;i.w=share[i.col]*unit;
    i.card.style.width=`${i.w}px`;i.card.style.height='';
  });
  const heights=[];
  for(const i of items)heights[i.row]=Math.max(heights[i.row]||0,i.card.offsetHeight);
  let end=0;
  const top=heights.map(h=>{const at=end;end+=h+gap;return at});
  for(const i of items){
    i.h=heights[i.row];i.card.style.height=`${i.h}px`;
    i.x=left[i.col];i.y=top[i.row];
  }
  return {height:end-gap};
}

const arrow='M0 6H18 M12 1L18 6L12 11';
function chainLines(items){
  const phone=matchMedia('(max-width:600px)').matches;
  return items.slice(1).map((to,n)=>{
    const from=items[n],cx=from.x+from.w/2,cy=from.y+from.h/2;
    const [x,y,turn]=from.row!==to.row?[cx,from.y+from.h+(phone?9:10),90]
      :to.col>from.col?[from.x+from.w+10,cy,0]:[from.x-10,cy,180];
    return {from,to,data:{kind:'arrow',d:arrow,transform:`translate(${x} ${y}) rotate(${turn}) translate(-10 -6)`}};
  });
}

// Each line leaves a node to the right, turns in the gap after it and enters the next from the left;
// one that goes under a node turns up below its middle and enters from there. A line with its own
// rail turns further right and enters lower, so that it does not run along another into the same node.
function wires(edges){
  const middle=i=>i.y+Math.round(i.h/2),left=i=>i.x+i.ml,right=i=>left(i)+i.w;
  const lines=edges.map(({from,to,after,under,own,empty})=>{
    const x=right(from),turn=under?left(to)+Math.round(to.w/2):right(after||from)+(own?25:11),end=left(to);
    const start=middle(from),stop=under?to.y+to.h:middle(to)+(own?24:0);
    // a pixel of rounding is no step
    return {from,to,x,turn,end,start,under,stop:Math.abs(stop-start)<3?start:stop,kind:empty?'wire empty':'wire'};
  });
  const upright=lines.filter(l=>l.start!==l.stop);
  const across=(from,to,y)=>`${upright.filter(l=>l.turn>from&&l.turn<to&&y>Math.min(l.start,l.stop)&&y<Math.max(l.start,l.stop))
    .map(l=>l.turn).filter((v,i,a)=>a.indexOf(v)===i).sort((a,b)=>a-b).map(v=>`H${v-6}a6 6 0 0 1 12 0`).join('')}H${to}`;
  return lines.map(({from,to,x,turn,end,start,under,stop,kind})=>({from,to,data:under
    ?{kind,d:`M${x} ${start}${across(x,turn,start)}V${stop}`,head:`M${turn-4} ${stop+6}L${turn} ${stop}L${turn+4} ${stop+6}Z`}
    :{kind,d:start===stop?`M${x} ${start}${across(x,end,start)}`:`M${x} ${start}${across(x,turn,start)}V${stop}${across(turn,end,stop)}`,
      head:`M${end-6} ${stop-4}L${end} ${stop}L${end-6} ${stop+4}Z`}}));
}

function layout(chart){
  const {items,spec,host}=chart;
  if(!host.clientWidth||!items.every(i=>i.card.offsetWidth))return;  // folded away
  const size=spec.weights?chain(items,spec.weights,host.clientWidth):grid(items);
  const lines=spec.weights?chainLines(items):wires(spec.edges);
  chart.size={width:size.width,height:size.height+18};  // room for the attribution
  chart.nodes=chart.nodes.map((node,n)=>({...node,position:{x:items[n].x,y:items[n].y}}));
  chart.edges=lines.map(({from,to,data})=>({id:`${from.id}>${to.id}`,source:from.id,target:to.id,type:'line',data}));
  flushSync(()=>render(chart));
}

// items: [{id,card,col,row,rows}] in order; edges of a grid join items. A chain gives the relative
// widths of its columns as weights instead.
window.pipelineChart=(host,spec)=>{
  let chart=charts.get(host);
  if(!chart){
    const mount=document.createElement('div');
    chart={host,mount,root:createRoot(mount),nodes:[],edges:[],size:{height:0},cards:[]};
    chart.watch=new ResizeObserver(()=>requestAnimationFrame(()=>layout(chart)));
    chart.watch.observe(host);
    charts.set(host,chart);
  }
  chart.mount.className=spec.weights?'chart':'chart wired';
  if(spec.forked)chart.mount.classList.add('forked');
  if(host.firstChild!==chart.mount)host.replaceChildren(chart.mount);
  for(const card of chart.cards)chart.watch.unobserve(card);
  chart.spec=spec;chart.items=spec.items;chart.cards=spec.items.map(i=>i.card);
  const before=new Map(chart.nodes.map(n=>[n.id,n]));
  chart.nodes=spec.items.map(i=>{
    const old=before.get(i.id);
    // taken as measured until React Flow has done so: a hidden node cannot have the focus back
    return {measured:{width:1,height:1},...old,id:i.id,type:'card',data:{card:i.card},position:old?.position||{x:0,y:0},style:{pointerEvents:'all'}};
  });
  chart.edges=chart.edges.filter(e=>spec.items.some(i=>i.id===e.source)&&spec.items.some(i=>i.id===e.target));
  flushSync(()=>render(chart));
  layout(chart);
  for(const card of chart.cards)chart.watch.observe(card);
};
