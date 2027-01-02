// The drawing of the two pipeline diagrams of 02, on React Flow. workbench.js makes the cards and
// keeps updating them in place; here they are sized, placed in nodes and joined by lines.
// Build: cd ui && npm install && npm run build  (writes ../chart.js and ../chart.css)
import {useEffect,useLayoutEffect,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {ReactFlow,Handle,Position,MarkerType,BaseEdge,getSmoothStepPath,useUpdateNodeInternals,applyNodeChanges} from '@xyflow/react';
import '@xyflow/react/dist/base.css';

// Handles are put where the layout wants a line to leave or enter.
function Ports({id,ports}){
  const update=useUpdateNodeInternals();
  const key=ports.map(p=>`${p.id}:${p.at}`).join();
  useEffect(()=>{update(id)},[id,key,update]);
  return ports.map(p=><Handle key={p.id} id={p.id} type={p.type} position={p.side} isConnectable={false}
    style={p.side===Position.Left||p.side===Position.Right?{top:p.at,left:p.x}:{left:p.at}}/>);
}
function Card({id,data}){
  const box=useRef(null);
  useLayoutEffect(()=>{if(box.current.firstChild!==data.card)box.current.replaceChildren(data.card)},[data.card]);
  return <><div ref={box}/><Ports id={id} ports={data.ports}/></>;
}
// a point where a line of two bends is continued
function Way({id,data}){
  // both lines meet at the very same point
  return <div style={{width:1,height:1}}><Ports id={id} ports={data.ports.map(p=>({...p,x:0,at:0}))}/></div>;
}
// React Flow's own right-angled line with rounded corners; the layout says where it turns.
function Step({data,sourceX,sourceY,sourcePosition,targetX,targetY,targetPosition,markerEnd,style}){
  const [path]=getSmoothStepPath({sourceX,sourceY,sourcePosition,targetX,targetY,targetPosition,
    centerX:data.centerX,borderRadius:5,offset:6});
  return <BaseEdge path={path} markerEnd={markerEnd} style={style} interactionWidth={0}/>;
}
const nodeTypes={card:Card,way:Way},edgeTypes={step:Step};
const still={nodesDraggable:false,nodesConnectable:false,nodesFocusable:false,edgesFocusable:false,
  elementsSelectable:false,panOnDrag:false,panOnScroll:false,zoomOnScroll:false,zoomOnPinch:false,
  zoomOnDoubleClick:false,preventScrolling:false,autoPanOnNodeFocus:false,disableKeyboardA11y:true,
  deleteKeyCode:null,selectionKeyCode:null,multiSelectionKeyCode:null,panActivationKeyCode:null,
  zoomActivationKeyCode:null,minZoom:1,maxZoom:1};

const charts=new Map();

function render(chart){
  const {items,size}=chart;
  // as wide as it has to be, centred; its host scrolls when that is too wide
  Object.assign(chart.mount.style,{width:size.width?`${size.width}px`:'',margin:'0 auto'});
  chart.root.render(<div style={{width:'100%',height:size.height}}>
    <ReactFlow id={chart.host.id} {...still} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
      nodes={chart.nodes} edges={chart.edges}
      onNodesChange={changes=>{
        chart.nodes=applyNodeChanges(changes,chart.nodes);
        queueMicrotask(()=>items===chart.items&&render(chart));
      }}/>
  </div>);
}

// One size for every card and one for every tag; columns and rows are evenly spaced.
const CARD={min:94,wide:128,max:156,height:84},TAG={width:72,height:32},GAP={x:30,y:16},PAIR=6,COLORS={text:'#2f6fed',image:'#0f8f83',pdf:'#c2560c'};
const isTag=i=>i.card.tagName!=='ARTICLE';
const even=v=>2*Math.ceil(v/2);  // whole pixels at the middles, or a straight line gets a step
const size=(i,w,h)=>{i.w=w;i.h=h;i.card.style.width=`${w}px`;i.card.style.height=h?`${h}px`:''};
// every card as high as the one with the most to say
function same(cards,width){
  for(const i of cards)size(i,width,0);
  // two done side by side take the place of one, which is high enough for both
  const height=even(Math.max(CARD.height,...cards.map(i=>i.half===undefined?i.card.offsetHeight:2*i.card.offsetHeight+PAIR)));
  for(const i of cards)size(i,width,i.half===undefined?height:(height-PAIR)/2);
  return height;
}

// A build: kinds of file and steps in columns, one row per kind of file.
function grid(items,avail,tight){
  const cards=items.filter(i=>!isTag(i)),columns=Math.max(...items.map(i=>i.col)),tags=new Set(items.filter(isTag).map(i=>i.col));
  const room=gap=>even(Math.floor((avail-tags.size*TAG.width-(columns-1)*gap)/(columns-tags.size))-1);
  // the gaps close a little before the diagram has to scroll
  const gap=tight||room(GAP.x)<104?18:GAP.x,fit=room(gap);
  const width=Math.min(CARD.max,fit<CARD.min?CARD.wide:fit),height=same(cards,width);
  const xs=[];let end=0;
  for(let c=1;c<=columns;c++){xs[c]=end;end+=(tags.has(c)?TAG.width:width)+gap}
  for(const i of items){
    if(isTag(i))size(i,TAG.width,TAG.height);
    i.x=xs[i.col];i.y=(i.row-1)*(height+GAP.y)+(i.half===undefined?(height-i.h)/2:i.half*(i.h+PAIR));
  }
  const rows=Math.max(...items.map(i=>i.row));
  return {width:end-gap,height:rows*(height+GAP.y)-GAP.y,row:height,gap};
}

// A chain runs in one row where it fits, else in rows that turn back.
function chain(items,avail,per){
  const n=items.length,phone=matchMedia('(max-width:600px)').matches;
  const columns=phone?1:Math.min(n,matchMedia('(min-width:1201px)').matches?per.wide:per.narrow),gap=phone?16:18;
  const width=even(Math.floor((Math.min(phone?280:avail,avail)-(columns-1)*gap)/columns))-2;
  items.forEach((i,k)=>{i.row=Math.floor(k/columns);const across=k%columns;i.col=i.row%2?columns-1-across:across});
  const height=same(items,width);
  for(const i of items){i.x=i.col*(width+gap);i.y=i.row*(height+gap)}
  return {width:columns*(width+gap)-gap,height:(items[n-1].row+1)*(height+gap)-gap};
}

const {Left,Right,Top,Bottom}=Position;
// The lines of a build. Every line has a place of its own to leave and to enter, so that no two
// run along each other, and `turn` is the x at which it bends.
function route(items,edges,rowHeight,gap){
  const stage=i=>i.card.dataset.stage,mid=i=>i.h/2,lines=[],ways=[];
  const into=edges.filter(e=>stage(e.to)==='doc').sort((a,b)=>a.from.row-b.from.row);
  const upward=into.filter(e=>e.from.row>e.to.row);
  for(const edge of edges){
    const {from,to}=edge,line={...edge,out:[Right,mid(from)],in:[Left,mid(to)]};
    if(stage(to)==='figures')line.out=[Bottom,from.w/2];
    else if(stage(from)==='figures'&&stage(to)==='image'){line.out=[Right,mid(from)+22];line.in=[Bottom,to.w/2]}
    else if(stage(from)==='parse'){
      line.out=[Right,mid(from)+Math.sign(to.row-from.row)*16];line.turn=from.x+from.w+gap/2;
    }else if(stage(to)==='doc'){
      const offset=(into.indexOf(edge)-(into.length-1)/2)*24,rank=upward.indexOf(edge);
      line.in=[Left,mid(to)+offset];
      if(rank<0)line.out=[Right,mid(from)+offset];
      else{
        line.turn=to.x-gap+gap*(rank+1)/(upward.length+1);
        if(stage(from)==='figures')line.out=[Right,mid(from)-22];
        // pictures go over the row of their own vectors: up between the rows first
        if(isTag(from)){
          const way={id:`way:${from.id}`,x:from.x+from.w+4,y:(from.row-1)*(rowHeight+GAP.y)-GAP.y/2,w:0,h:0};
          ways.push(way);
          lines.push({...edge,to:way,out:[Top,from.w/2],in:[Left,0],head:false});
          Object.assign(line,{from:way,out:[Right,0],id:`${way.id}>${to.id}`});
        }
      }
    }else if(stage(from)==='doc'&&from.row<to.row)line.in=[Top,to.w/2];
    lines.push(line);
  }
  return {lines,ways};
}
// One pipeline to a row: lines fork and join in the gap before the card they enter.
function splitRoute(edges,gap){
  return {ways:[],lines:edges.map(edge=>({...edge,out:[Right,edge.from.h/2],in:[Left,edge.to.h/2],turn:edge.to.x-gap/2}))};
}
function chainRoute(items){
  return {ways:[],lines:items.slice(1).map((to,n)=>{
    const from=items[n],down=from.row!==to.row,back=to.col<from.col;
    return {from,to,out:down?[Bottom,from.w/2]:[back?Left:Right,from.h/2],in:down?[Top,to.w/2]:[back?Right:Left,to.h/2]};
  })};
}

function layout(chart){
  const {items,spec,host}=chart;
  if(!host.clientWidth||!items.every(i=>i.card.offsetWidth))return;  // folded away
  const style=getComputedStyle(host),avail=host.clientWidth-parseFloat(style.paddingLeft)-parseFloat(style.paddingRight);
  const done=spec.chain?chain(items,avail,spec.columns):grid(items,avail,spec.split);
  const {lines,ways}=spec.chain?chainRoute(items):spec.split?splitRoute(spec.edges,done.gap):route(items,spec.edges,done.row,done.gap);
  chart.size={width:done.width,height:done.height+22};  // the attribution goes below the outline of the last card
  const ports=new Map([...items,...ways].map(i=>[i.id,[]]));
  const port=(node,type,[side,at])=>{
    const id=`${type}-${side}-${Math.round(at)}`,list=ports.get(node.id);
    if(!list.some(p=>p.id===id))list.push({id,type,side,at:Math.round(at)});
    return id;
  };
  chart.edges=lines.map(line=>{
    const {from,to,branch,empty,turn,head}=line,color=COLORS[branch]||'var(--wire)';
    return {id:line.id||`${from.id}>${to.id}`,source:from.id,target:to.id,type:'step',
      sourceHandle:port(from,'source',line.out),targetHandle:port(to,'target',line.in),
      markerEnd:head===false?undefined:{type:MarkerType.ArrowClosed,width:12,height:12,color},
      style:{stroke:color,strokeWidth:1.5,strokeDasharray:empty?'4 4':undefined,opacity:empty?.55:1},
      data:{centerX:turn}};
  });
  chart.nodes=[...chart.nodes.filter(n=>n.type==='card').map((node,n)=>(
      {...node,position:{x:items[n].x,y:items[n].y},data:{card:items[n].card,ports:ports.get(node.id)}})),
    ...ways.map(w=>({id:w.id,type:'way',position:{x:w.x,y:w.y},measured:{width:1,height:1},data:{ports:ports.get(w.id)}}))];
  flushSync(()=>render(chart));
}

// items: [{id,card,col,row}] in order and edges [{from,to,branch,empty}] between them; or `chain`,
// with the `columns` a row of it may hold on a wide and a narrow screen,
// items that follow one another.
window.pipelineChart=(host,spec)=>{
  let chart=charts.get(host);
  if(!chart){
    const mount=document.createElement('div');
    chart={host,mount,root:createRoot(mount),nodes:[],edges:[],size:{height:0},cards:[]};
    chart.watch=new ResizeObserver(()=>requestAnimationFrame(()=>layout(chart)));
    chart.watch.observe(host);
    charts.set(host,chart);
  }
  chart.mount.className=spec.chain?'chart':'chart wired';
  if(host.firstChild!==chart.mount)host.replaceChildren(chart.mount);
  for(const card of chart.cards)chart.watch.unobserve(card);
  chart.spec=spec;chart.items=spec.items;chart.cards=spec.items.map(i=>i.card);
  const before=new Map(chart.nodes.map(n=>[n.id,n]));
  chart.nodes=spec.items.map(i=>{
    const old=before.get(i.id);
    // taken as measured until React Flow has done so: a hidden node cannot have the focus back
    return {measured:{width:1,height:1},...old,id:i.id,type:'card',data:{card:i.card,ports:old?.data.ports||[]},
      position:old?.position||{x:0,y:0},style:{pointerEvents:'all'}};
  });
  chart.edges=[];
  flushSync(()=>render(chart));
  layout(chart);
  for(const card of chart.cards)chart.watch.observe(card);
};
