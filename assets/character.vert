#version 330
in vec3 localPos;
in vec3 localNormal;
in vec3 albedo;
in vec3 material;
in float joint;
uniform mat4 vp;
uniform mat4 bones[32];
out vec3 vP;
out vec3 N;
out vec3 pos;
out vec3 base;
out vec3 mat;
void main(){
 mat4 T=bones[int(joint)];
 vec4 p=T*vec4(localPos,1.);
 vP=p.xyz;
 N=mat3(T)*localNormal;
 pos=localPos;
 base=albedo;
 mat=material;
 gl_Position=vp*p;
}
