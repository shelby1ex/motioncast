#version 330
in vec3 vP;
in vec3 N;
in vec3 pos;
in vec3 base;
in vec3 mat;
uniform vec3 cam;
uniform vec4 face;
uniform vec3 tint;
uniform mat4 lightspace;
uniform mat4 view;
uniform sampler2DShadow shade;
layout(location=0) out vec4 hdr;
layout(location=1) out vec4 nrm;
const vec3 key=vec3(-.545,.720,.430);
const vec3 behind=vec3(.666,.464,-.587);
float sat(float x){return clamp(x,0.,1.);}
float shadow(vec3 p,float nl){
 vec4 proj=lightspace*vec4(p,1.);
 vec3 f=proj.xyz*.5+.5;
 f.z-=.0011+.0007*(1.-nl);
 float s=0.;
 for(int j=0;j<12;j++){
  float r=.0014+.0057*sqrt(float(j)/12.);
  float a=float(j)*2.39996;
  s+=texture(shade,vec3(f.xy+r*vec2(cos(a),sin(a)),f.z));
 }
 return s/12.;
}
vec3 softbox(vec3 w,float rough){
 float f=rough*rough;
 vec3 c=vec3(.12,.16,.21)+vec3(.39,.47,.54)*smoothstep(-.12,.55,w.y);
 vec3 a=normalize(vec3(-.51,.7,.49));
 float spec=dot(w,a);
 c+=vec3(.98,.99,1.)*(.56*pow(max(0.,spec),9.)+3.*pow(max(0.,spec),48./(1.+f*15.)));
 float r=dot(w,normalize(vec3(.57,.43,-.68)));
 c+=vec3(.72,.92,1.)*(3.6*pow(max(0.,r),12.)+6.*pow(max(0.,r),68.));
 float panel=smoothstep(.74-f,.84+f,-w.x)*smoothstep(-.20-f,.02+f,w.y)*smoothstep(-.5-f,.05+f,w.z);
 c+=vec3(.95,1.,1.)*panel*2.;
 float stripe=(1.-smoothstep(.025,.073+.4*f,abs(w.y-.59+.18*w.x)))*smoothstep(.01,.22,w.z);
 c+=stripe*vec3(.8,.91,1.)*1.7;
 c+=vec3(.51,.9,.95)*smoothstep(.93-f,1.,w.x)*1.4;
 return c;
}
float sdSeg(vec2 p,vec2 a,vec2 b){
 vec2 d=b-a;return length(p-a-d*clamp(dot(p-a,d)/dot(d,d),0.,1.));
}
vec3 visor(vec3 rd,vec3 n,vec3 p,vec3 reflected,float nv){
 vec2 xy=p.xy;
 float side=sign(xy.x);
 xy.x=abs(xy.x);
 vec2 e=xy-vec2(.082,.006);
 float blink=1.-face.x;
 float joy=face.y;
 float y=abs(e.y+.002);
 float d1=length(vec2(e.x,max(y-.022*blink,0.)))-.0145;
 float d2=abs(length(vec2(e.x,e.y+.013))-.027)-.006;
 d2=max(d2,-e.y-.005);
 float d3=sdSeg(e,vec2(-.02,-.008),vec2(.02,-.007))-.0045;
 float ed=mix(d3,mix(d1,d2,joy),blink);
 vec3 c=vec3(.004,.012,.022)+.009*(n.y+1.)+vec3(0.,.008,.012);
 float glow=exp(-max(ed,0.)*96.);
 c+=tint*.165*glow;
 c+=(vec3(.051)+tint*1.63)*(1.-smoothstep(-.001,.0017,ed));
 c+=(tint*.52+vec3(.065))*smoothstep(.012,.037,e.y)*glow;
 vec2 mou=vec2(xy.x,xy.y+.039+.006*face.z);
 float md=sdSeg(mou,vec2(0.,-.008-joy*.004),vec2(.012,-.006-joy*.004));
 md=min(md,sdSeg(mou,vec2(.012,-.006-joy*.004),vec2(.024,.002)))-.0032;
 c+=(tint*1.3+vec3(.061))*(1.-smoothstep(-.0012,.0014,md));
 vec2 blush=xy-vec2(.128,-.039);
 for(int i=0;i<3;i++){
  float j=float(i)*.010;
  float k=sdSeg(blush,vec2(j,0.),vec2(j+.005,.012))-.0021;
  c+=vec3(1.22,.26,.095)*(1.-smoothstep(-.0009,.0013,k));
 }
 float fres=.022+.39*pow(1.-nv,3.);
 c+=reflected*fres*vec3(.76,.85,1.);
 c+=.027*smoothstep(.035,.095,p.y)*vec3(.64,.82,1.);
 return c;
}
void main(){
 vec3 n=normalize(N);
 vec3 v=normalize(cam-vP);
 float nv=sat(dot(n,v));
 vec3 r=reflect(-v,n);
 float rough=mat.x;
 float metal=mat.y;
 float nl=dot(n,key);
 float vis=shadow(vP,sat(nl));
 float light=sat((nl+.24)/1.24)*mix(.12,1.,vis);
 float rim=sat(dot(n,behind)+.04);
 vec3 env=softbox(r,rough);
 vec3 dif=base*(1.-metal*.85);
 vec3 ambient=mix(vec3(.285,.324,.382),vec3(.705,.833,.929),n.y*.5+.5);
 ambient+=vec3(.04,.09,.1)*sat(-n.y*1.32-.33);
 vec3 col=dif*(ambient+vec3(1.,.928,.85)*light*.971+vec3(.58,.79,.9)*rim*.83);
 col+=dif*.13*max(0.,n.x);
 vec3 f0=mix(vec3(.041),base,metal);
 vec3 f=f0+(1.-f0)*pow(1.-nv,4.)*(.85-rough);
 col+=f*env*(1.15-rough)*(.7+.3*vis);
 col+=vec3(1.,.96,.92)*pow(max(dot(r,key),0.),280.*(1.-rough))*vis*f*1.48;
 col+=vec3(.33,.87,1.)*pow(1.-nv,3.)*rim*.6;
 float em=0.;
 if(mat.z>.5){
  if(mat.z<1.5){ col+=base*1.75;em=1.;}
  else{col=visor(v,n,pos,env,nv);em=1.;}
 }
 float feetAO=smoothstep(.005,.11,vP.y);
 col*=mix(.77,1.,feetAO);
 hdr=vec4(col,em);
 nrm=vec4(normalize(mat3(view)*n)*.5+.5,1.);
}
