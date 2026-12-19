import * as T from "three";
import {GLTFLoader} from "three/examples/jsm/loaders/GLTFLoader.js";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
const get=id=>document.getElementById(id), data=JSON.parse(get('data').textContent);
const {actors,rate,n}=data, duration=n/rate, still=location.hash==='#capture';
const bytes=s=>Uint8Array.from(atob(s),ch=>ch.charCodeAt(0));
const paths=[], actors3=[], controls=get('position'), button=get('play'), status=get('notice');
const err=e=>{window.m2rError=String(e.message||e);status.className='error';status.textContent=window.m2rError};
async function main(){
 const space=new T.Scene(), cam=new T.OrthographicCamera(-1,1,1,-1,.01,150);
 const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:still});
 space.background=new T.Color(0xe8eef2);
 renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
 const screen=renderer.domElement;
 get('stage').appendChild(screen);
 const orbit=new OrbitControls(cam,screen);
 const light=new T.DirectionalLight(0xfff5eb,2.25);
 light.position.set(-3.8,7.2,4.7);light.castShadow=true;
 let radius=Math.max(3,actors.length*1.12);
 Object.assign(light.shadow.camera,{left:-radius,right:radius,top:radius,bottom:-radius,near:.1,far:30});
 light.shadow.mapSize.set(1536,1536);light.shadow.normalBias=.008;light.shadow.bias=-.00019;
 const rim=new T.DirectionalLight(0xc7eeff,1.8);rim.position.set(3,4,-5);
 space.add(new T.HemisphereLight(0xfffcfc,0xd7e2f0,1.79),light,rim);
 const floor=new T.Mesh(new T.PlaneGeometry(120,120),new T.ShadowMaterial({opacity:.18,color:0x1b3549}));
 floor.rotation.x=-Math.PI/2;floor.receiveShadow=true;floor.position.y=-.012;space.add(floor);
 const manager=new T.LoadingManager();
 manager.setURLModifier(u=>{if(/^(data|blob):/.test(u))return u;throw new Error('Only embedded resources are supported')});
 const loader=new GLTFLoader(manager);
 const bounds=new T.Box3();
 for(const [a,asset] of actors.entries()){
  const gltf=await loader.parseAsync(bytes(asset.b64).buffer,'');
  const root=gltf.scene, clip=gltf.animations[0];
  if(!clip||Math.abs(clip.duration-(n-1)/rate)>1.6/rate)throw new Error('Check the baked timeline for '+asset.name);
  root.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=true;o.frustumCulled=false}});
  const mix=new T.AnimationMixer(root);
  const action=mix.clipAction(clip);action.clampWhenFinished=true;action.setLoop(T.LoopOnce,1).play();
  function evaluate(t){action.paused=false;action.enabled=true;mix.setTime(Math.min(t,clip.duration));root.updateMatrixWorld(true)}
  let bb=new T.Box3();
  for(let f=0;f<n;f+=Math.max(1,Math.floor(n/16))){evaluate(f/rate);bb.expandByObject(root,true)}
  evaluate((n-1)/rate);bb.expandByObject(root,true);evaluate(0);
  const size=bb.getSize(new T.Vector3()),c=bb.getCenter(new T.Vector3());
  let unit=asset.robot?1:(asset.meters??(1.73/size.y));
  if(!isFinite(unit)||unit<=0)throw new Error('Empty character mesh');
  paths.push({root,evaluate,bb,unit,c,size});
 }
 const step=Math.max(1.68,...paths.map(p=>p.size.x*p.unit+.16));
 for (const [i,p] of paths.entries()){
  const g=new T.Group(),x=(i-(paths.length-1)/2)*step;
  g.scale.setScalar(p.unit);
  if(data.formation)g.position.set(0,actors[i].robot?0:-p.bb.min.y*p.unit,0);
  else g.position.set(x-p.c.x*p.unit,-p.bb.min.y*p.unit,-p.c.z*p.unit);
  g.add(p.root);space.add(g);actors3.push(g);
  bounds.union(p.bb.clone().applyMatrix4(new T.Matrix4().makeScale(p.unit,p.unit,p.unit)).translate(g.position));
  const ring=new T.Mesh(new T.RingGeometry(.675,.686,80),new T.MeshBasicMaterial({color:[0x26babb,0xffad13,0xef5697,0x8b73f3,0x578cf2,0x94cc4c][actors[i].index%6],side:T.DoubleSide,transparent:true,opacity:.53}));
  ring.rotation.x=-Math.PI/2;ring.position.set(x,-.006,0);if(!data.formation)space.add(ring);
 }
 let media;
 if(data.media&&!still){
  const compare=data.mime==='video/mp4';
  media=document.createElement(compare?'video':'audio');media.preload='auto';media.playsInline=true;
  media.onerror=()=>err('Cannot decode embedded media. Use an H.264 / MP3 capable browser.');
  media.src=URL.createObjectURL(new Blob([bytes(data.media)],{type:data.mime}));
  get('media').appendChild(media);get('media').hidden=!compare;
 }
 const ext=bounds.getSize(new T.Vector3());
 const focus=bounds.getCenter(new T.Vector3());
 const span=Math.max(ext.y*1.12+(data.formation?.12*ext.z:0),1.99);
 const wide=data.formation?ext.x+.48:Math.max(ext.x+.25,step*paths.length);
 function draw(){renderer.render(space,cam)}
 function fit(w,h){
  let sy=Math.max(span,wide*h/w);
  cam.left=-sy*w/h/2;cam.right=-cam.left;cam.top=sy/2;cam.bottom=-cam.top;
  cam.updateProjectionMatrix();renderer.setSize(w,h,false);draw();
 }
 function home(){
  const center=data.formation?focus:new T.Vector3(0,ext.y*.49,0);
  cam.position.copy(center).add(new T.Vector3(0,1.12,13));cam.zoom=1;cam.updateProjectionMatrix();orbit.target.copy(center);orbit.update();draw()
 }
 home();
 orbit.maxPolarAngle=Math.PI*.496;orbit.minZoom=.28;orbit.maxZoom=5;orbit.addEventListener('change',draw);
 function resize(){
  if(still)return;
  const w=get('stage').clientWidth;
  const vh=innerHeight*(data.mime==='video/mp4'?.405:.73);
  const h=Math.max(140,Math.min(vh,w*Math.min(1.12,span/wide)));
  screen.style.height=h+'px';const scale=Math.min(2,devicePixelRatio);
  fit(Math.round(w*scale),Math.round(h*scale))
 }
 addEventListener('resize',resize);resize();
 let t=0,run=false,prev=0,speed=1;
 controls.max=n-1;
 const track=get('track'), frame=get('frame'), rail=get('rail'), marker=document.createElement('i');
 const joints=['nose','left eye inner','left eye','left eye outer','right eye inner','right eye','right eye outer','left ear','right ear','mouth left','mouth right'];
 for(const part of ['shoulder','elbow','wrist','little finger','index','thumb','hip','knee','ankle','heel','toe'])joints.push('left '+part,'right '+part);
 const color={'edit conflict':'#ff4242','rig accept':'#5de7ad','pose accept':'#5de7ad','pose protect':'#68bcff','rig protect':'#68bcff',edited:'#68bcff',interpolated:'#ffbd61',fallback:'#b697ff'};
 let review, issues=[];
 function readFrame(f){
  if(!review)return;
  frame.value=f;marker.style.left=(100*f/Math.max(1,n-1))+'%';
  const notes=new Map();
  for(const [a,b,state,k] of review.events){
   if(a>f||f>b)continue;
   if(!notes.has(state))notes.set(state,new Set());
   if(k>=0)notes.get(state).add(joints[k]);
  }
  const words=[...notes].map(([state,labels])=>state+' '+[...labels].join(', '));
  const sourceLabel=value=>value==='approved'?'reference':value;
  get('decision').textContent='Pose '+sourceLabel(review.pose)+' · Rig '+sourceLabel(review.rig)+' · '+(words.join(' / ')||'Observed');
 }
 function selectTrack(){
  review=data.timeline[track.value];
  rail.replaceChildren();
  const starts=new Set();
  for(const [a,b,state] of review.events){
   if(state!=='edited'&&state!=='observed')starts.add(a);
   const bar=document.createElement('span');
   Object.assign(bar.style,{left:(100*a/n)+'%',width:(100*(b-a+1)/n)+'%',background:color[state]||'#fa776f'});
   bar.title=state+' · '+a+'–'+b;
   bar.onclick=e=>{e.stopPropagation();jump(a)};
   rail.append(bar);
  }
  issues=Array.from(starts).sort((a,b)=>a-b);
  get('previous').disabled=get('next').disabled=!issues.length;
  rail.append(marker);readFrame(+controls.value);
 }
 function jump(f){stop();seek(Math.max(0,Math.min(n-1,Math.round(f))))}
 if(!still&&Object.keys(data.timeline||{}).length){
  for(const name of Object.keys(data.timeline))track.add(new Option(name,name));
  frame.max=n-1;frame.onchange=()=>jump(+frame.value);
  get('qa').hidden=false;track.onchange=selectTrack;
  rail.onclick=e=>jump((e.clientX-rail.getBoundingClientRect().left)*n/rail.clientWidth);
  get('next').onclick=()=>jump(issues.find(f=>f>+controls.value)??issues[0]);
  get('previous').onclick=()=>jump(issues.slice().reverse().find(f=>f<+controls.value)??issues.at(-1));
  selectTrack();
 }
 function show(f){
  f=Math.min(n-1,Math.max(0,f));
  for(const p of paths)p.evaluate(f/rate);
  readFrame(Math.round(f));draw();controls.value=Math.round(f);get('time').textContent=(f/rate).toFixed(2)+' / '+duration.toFixed(2)+'s';
 }
 function seek(f){t=f/rate;if(media)media.currentTime=t;show(f)}
 function stop(){run=false;button.textContent='Play';if(media)media.pause()}
 function animate(ms){
  if(!run)return;
  t=media?media.currentTime:t+Math.max(0,ms-prev)*speed/1000;prev=ms;
  if(t>=duration||(media&&media.ended)){stop();seek(n-1);return}
  const next=Math.min(n-1,Math.floor(t*rate+1e-5));
  if(+controls.value!==next)show(next);requestAnimationFrame(animate)
 }
 button.onclick=async()=>{
  if(run){stop();return}
  if(t>=(n-1)/rate)seek(0);
  try{if(media)await media.play();run=true;button.textContent='Pause';prev=performance.now();requestAnimationFrame(animate)}catch(e){err(e)}
 };
 get('home').onclick=home;
 controls.oninput=()=>{stop();seek(+controls.value)};
 get('speed').onchange=e=>{speed=+e.target.value;if(media)media.playbackRate=speed};
 get('labels').textContent=actors.map(a=>a.name).join('  ·  ')+'     /     '+(Math.round(rate*100)/100)+' FPS';
 status.textContent='Drag to orbit  ·  Scroll to zoom  ·  Seek by frame';
 if(still)fit(640,480);
 show(0);
 window.mov2rig={fit,show,n,rate,formation:data.formation,hash:data.hash,labels:actors.map(a=>a.name),jpeg:f=>{show(f);return screen.toDataURL('image/jpeg',.97).split(',')[1]}};
}
main().catch(err);
