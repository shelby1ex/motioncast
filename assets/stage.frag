#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D scene,depthbuf,normals;
uniform vec3 cam;
uniform vec3 anchor[4];
uniform float pitch;
uniform int count,swatches[4];
uniform vec3 soles[8],forwards[8];
uniform vec3 spheres[56];
uniform mat4 view;
uniform mat4 proj;
uniform vec2 resolution;
float sat(float x){return clamp(x,0.,1.);}
float linearize(float z){return proj[3][2]/(z*2.-1.+proj[2][2]);}
float occlusion(float dep,vec3 n,vec3 ray){
 float sum=0.;
 float scale=.5*proj[1][1]/dep;
 vec2 seed=gl_FragCoord.xy;
 float phi=fract(52.982*fract(.06711056*seed.x+.00583715*seed.y))*6.28318;
 vec2 v=vec2(cos(phi),sin(phi));
 mat2 rot=mat2(-.73737,.67549,-.67549,-.73737);
 for(int i=0;i<20;i++){
  float x=(float(i)+.5)/20.;
  float radius=.004+.135*x*x;
  vec2 delta=v*radius;
  vec2 t=uv+delta*scale*vec2(resolution.y/resolution.x,1.);
  float zd=linearize(texture(depthbuf,t).r);
  vec3 dir=ray*(zd-dep)+vec3(delta,0.)*(zd/dep);
  float d=length(dir);
  float vis=max(0.,dot(n,dir)/max(d,.0001)-.095);
  sum+=vis*(1.-smoothstep(.015,.16,d));
  v=rot*v;
 }
 return max(.33,1.-sum*.091);
}
float ring(float r,float k,float w,float aa){
 return 1.-smoothstep(w-aa,w+aa,abs(r-k));
}
vec3 studio(vec3 dir){
 vec3 bg=mix(vec3(.515,.645,.757),vec3(1.19,1.42,1.53),smoothstep(.12,.85,1.-uv.y));
 float hot=exp(-4.*(uv.x-.44)*(uv.x-.44)-1.46*(uv.y-.62)*(uv.y-.62));
 bg+=vec3(.32,.26,.18)*hot;
 if(dir.y>-.0001)return bg;
 vec2 p=cam.xz-dir.xz*(cam.y/dir.y);
 int slot=int(clamp(floor(p.x/pitch+float(count)*.5),0.,float(count-1)));
 vec2 center=vec2(pitch*(float(slot)-float(count-1)*.5),0.);
 if(pitch<0.){
  slot=0;
  for(int i=1;i<count;i++)if(distance(p,anchor[i].xz)<distance(p,anchor[slot].xz))slot=i;
  center=anchor[slot].xz;
 }

 float floorLight=exp(-.42*p.y*p.y-.032*p.x*p.x);
 vec3 ground=mix(vec3(.83,.969,1.07),vec3(1.19,1.28,1.33),floorLight);
 float d=length(p-center);
 float soften=1.-smoothstep(.42,.803,abs(p.x-center.x));
 float aa=min(.055,max(.003,fwidth(d)*.59));
 float a=atan((p-center).y,(p-center).x);
 vec3 pigment[6]=vec3[6](vec3(.008,.575,.53),vec3(.97,.508,.009),vec3(.91,.062,.271),vec3(.293,.148,.953),vec3(.12,.32,.95),vec3(.3,.65,.09));
 vec3 ink=pigment[swatches[slot]];
 float marks=ring(d,.675,.0145,aa)*.78+ring(d,.723,.0038,aa)*.41;
 marks+=ring(d,.634,.013,aa)*smoothstep(.22,.4,cos(a*4.-.27))*.33;
 marks+=ring(d,.698,.018,aa)*smoothstep(.87,.97,cos(a*36.))*.18;
 if(pitch<0.){
  marks=0.;
  soften=1.-smoothstep(.55,1.45,d);
 }
 ground=mix(ground,ink,min(marks,.9));
 ground=mix(ground,ink,(pitch<0.?0.:.066)*soften*exp(-d*d/.37));
 float total=0.;
 for(int actor=0; actor<count; actor++){
  if(pitch>0. && actor!=slot)continue;
  float radius=distance(p,anchor[actor].xz);
  float ao=0.,shade=0.;
  if(radius>=2.5)continue;
  for(int q=0;q<2;q++){
   int j=q+2*actor;
   vec2 dir=normalize(forwards[j].xz);
   vec2 off=p-soles[j].xz;
   float along=dot(off,dir);
   float z=clamp(along/max(.1,length(forwards[j].xz)),-.139,.139);
   float height=max(.0,soles[j].y+z*forwards[j].y);
   vec2 d=abs(vec2(dot(vec2(dir.y,-dir.x),off),along))-vec2(.029,.090*length(forwards[j].xz));
   float edge=max(.0,length(max(d,vec2(0.)))+.9*min(max(d.x,d.y),0.)-.044);
   float rad=.025+height*.56;
   ao+=1.11*exp(-edge*edge/(rad*rad)-height*19.);
  }
  for(int i=0;i<14;i++){
   vec3 s=spheres[i+14*actor];
   vec2 v=p-s.xz;
   float w=(i<4?.080:i<8?.075:i<12?.131:.185);
   float attn=w/(w+s.y);
   float rad=(w+.36*s.y);
   ao+=1.56*attn*attn*exp(-dot(v,v)/(rad*rad));
   vec2 off=v-s.y*vec2(.68,-.53);
   float r=w+s.y*.39;
   shade+=.68*exp(-dot(off,off)/(r*r))*attn;
  }
  float ao2=exp(-radius*radius/.32)*.135;
  total+=(ao*1.24+shade+ao2)*(pitch<0.?1.-smoothstep(.8,2.45,radius):soften);
 }
 ground*=exp(-vec3(1.22,1.08,.99)*total);
 return mix(ground,bg,smoothstep(1.1,7.0,-p.y));
}
vec3 tonemap(vec3 x){
 // Neutral toe on graphite surfaces, roll-off on the pearl shell.
 return pow(clamp((x*(1.86*x+.13))/(x*(1.77*x+.69)+.095),0.,1.),vec3(1./2.2));
}
void main(){
 vec3 ray=vec3((2.*uv-1.)/vec2(proj[0][0],proj[1][1]),-1.);
 float z=texture(depthbuf,uv).r;
 vec3 col;
 if(z<.9999){
  vec4 src=texture(scene,uv);
  vec3 N=texture(normals,uv).xyz*2.-1.;
  float occ=occlusion(linearize(z),N,ray);
  col=src.rgb*mix(vec3(pow(occ,1.6),pow(occ,1.48),pow(occ,1.3)),vec3(1.),src.a*.97);
 }else col=studio(transpose(mat3(view))*ray);
 vec3 outcol=tonemap(col);
 float vignette=dot((uv-.5)*vec2(1.,.92),(uv-.5)*vec2(1.,.92));
 outcol*=1.-vignette*.07;
 float grain=fract(52.982*fract(.06711*gl_FragCoord.x+.005837*gl_FragCoord.y))-.5;
 color=vec4(outcol+grain*.0038,1.);
}
