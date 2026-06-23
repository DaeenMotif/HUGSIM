#!/usr/bin/env python3
"""Turn a semantic point-cloud PLY into a self-contained interactive WebGL 3D viewer (single .html,
no external deps): orbit/zoom/pan the points colored by semantic class, with a class legend."""
import sys, os
sys.path.append(os.getcwd())
import argparse, base64, numpy as np, open3d as o3d
from utils.semantic_utils import trainId2color, trainId2name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-pts', type=int, default=130000)
    ap.add_argument('--title', default='HUGSIM v2 — 3D semantic reconstruction')
    args = ap.parse_args()

    pc = o3d.io.read_point_cloud(args.ply)
    xyz = np.asarray(pc.points, np.float32)
    rgb = (np.asarray(pc.colors) * 255).round().astype(np.uint8)
    if len(xyz) > args.max_pts:
        idx = np.random.choice(len(xyz), args.max_pts, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    # viewer coords: world is x=right, y=down, z=forward -> flip y so up is +y
    xyz = xyz.copy(); xyz[:, 1] *= -1.0
    center = xyz.mean(0); radius = float(np.linalg.norm(xyz - center, axis=1).max())

    # legend: map present colors back to class names + share
    palette2id = {tuple(c): t for t, c in trainId2color.items()}
    cols, counts = np.unique(rgb, axis=0, return_counts=True)
    order = np.argsort(-counts)
    legend = []
    for i in order:
        c = tuple(int(v) for v in cols[i]); tid = palette2id.get(c)
        if tid is None: continue
        legend.append((trainId2name.get(tid, str(tid)), c, counts[i] / len(rgb)))
    legend_html = "".join(
        f'<div class=row><span class=sw style="background:rgb({c[0]},{c[1]},{c[2]})"></span>{n} <i>{p*100:.0f}%</i></div>'
        for n, c, p in legend[:14])

    pos_b64 = base64.b64encode(xyz.tobytes()).decode()
    col_b64 = base64.b64encode(rgb.tobytes()).decode()

    html = f"""<div id=wrap>
<canvas id=c></canvas>
<div id=hud><b>{args.title}</b><br><span id=npts>{len(xyz):,} points</span>
<div id=hint>drag = orbit · scroll = zoom · right-drag = pan · R = reset</div>
<label>point size <input id=ps type=range min=1 max=8 value=2.5 step=0.5></label></div>
<div id=legend><div class=ltitle>semantic class</div>{legend_html}</div>
</div>
<style>
#wrap{{position:fixed;inset:0;background:#0c0d12;overflow:hidden;font:13px/1.5 ui-monospace,Menlo,monospace;color:#cfd3dc}}
#c{{width:100%;height:100%;display:block;cursor:grab}} #c:active{{cursor:grabbing}}
#hud{{position:absolute;top:14px;left:16px;background:rgba(14,16,22,.7);padding:10px 13px;border-radius:9px;border:1px solid #232735;max-width:330px}}
#hud b{{color:#fff;font-size:14px}} #hint{{color:#7f879a;margin:6px 0}} #hud label{{display:flex;gap:8px;align-items:center;color:#9aa1b2}}
#legend{{position:absolute;top:14px;right:16px;background:rgba(14,16,22,.7);padding:10px 13px;border-radius:9px;border:1px solid #232735}}
.ltitle{{color:#7f879a;margin-bottom:6px;text-transform:uppercase;letter-spacing:.06em;font-size:11px}}
.row{{display:flex;align-items:center;gap:8px;padding:1px 0}} .row i{{color:#6b7280;font-style:normal;margin-left:auto}}
.sw{{width:13px;height:13px;border-radius:3px;border:1px solid #00000055;flex:none}}
</style>
<script>
const POS_B64="{pos_b64}",COL_B64="{col_b64}",CENTER=[{center[0]},{center[1]},{center[2]}],RADIUS={radius};
function b64(s){{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u;}}
const POS=new Float32Array(b64(POS_B64).buffer), COL=b64(COL_B64), N=POS.length/3;
const cv=document.getElementById('c'),gl=cv.getContext('webgl',{{antialias:true}});
function rs(){{cv.width=innerWidth*devicePixelRatio;cv.height=innerHeight*devicePixelRatio;gl.viewport(0,0,cv.width,cv.height);}}
addEventListener('resize',rs);rs();
function sh(t,s){{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o;}}
const prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,`attribute vec3 p;attribute vec3 col;uniform mat4 mvp;uniform float ps;varying vec3 vc;void main(){{gl_Position=mvp*vec4(p,1.);gl_PointSize=ps;vc=col;}}`));
gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,`precision mediump float;varying vec3 vc;void main(){{vec2 d=gl_PointCoord-.5;if(dot(d,d)>.25)discard;gl_FragColor=vec4(vc,1.);}}`));
gl.linkProgram(prog);gl.useProgram(prog);
const pb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferData(gl.ARRAY_BUFFER,POS,gl.STATIC_DRAW);
const ap=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(ap);gl.vertexAttribPointer(ap,3,gl.FLOAT,false,0,0);
const cb=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,cb);gl.bufferData(gl.ARRAY_BUFFER,COL,gl.STATIC_DRAW);
const ac=gl.getAttribLocation(prog,'col');gl.enableVertexAttribArray(ac);gl.vertexAttribPointer(ac,3,gl.UNSIGNED_BYTE,true,0,0);
const uMVP=gl.getUniformLocation(prog,'mvp'),uPS=gl.getUniformLocation(prog,'ps');
gl.enable(gl.DEPTH_TEST);gl.clearColor(.047,.051,.071,1);
// math
function persp(f,a,n,fa){{const t=1/Math.tan(f/2);return[t/a,0,0,0, 0,t,0,0, 0,0,(fa+n)/(n-fa),-1, 0,0,2*fa*n/(n-fa),0];}}
function look(e,c,u){{let z=[e[0]-c[0],e[1]-c[1],e[2]-c[2]];let zl=Math.hypot(...z);z=z.map(v=>v/zl);
 let x=[u[1]*z[2]-u[2]*z[1],u[2]*z[0]-u[0]*z[2],u[0]*z[1]-u[1]*z[0]];let xl=Math.hypot(...x)||1;x=x.map(v=>v/xl);
 let y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
 return[x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -(x[0]*e[0]+x[1]*e[1]+x[2]*e[2]),-(y[0]*e[0]+y[1]*e[1]+y[2]*e[2]),-(z[0]*e[0]+z[1]*e[1]+z[2]*e[2]),1];}}
function mul(a,b){{const o=new Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){{let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s;}}return o;}}
// orbit state
let az=-2.3,el=.32,dist=RADIUS*1.6,tgt=[...CENTER],ps=2.5;
function draw(){{const a=cv.width/cv.height;
 const eye=[tgt[0]+dist*Math.cos(el)*Math.sin(az),tgt[1]+dist*Math.sin(el),tgt[2]+dist*Math.cos(el)*Math.cos(az)];
 const mvp=mul(persp(1.05,a,RADIUS*.01,RADIUS*6),look(eye,tgt,[0,1,0]));
 gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.uniformMatrix4fv(uMVP,false,mvp);gl.uniform1f(uPS,ps*devicePixelRatio);gl.drawArrays(gl.POINTS,0,N);}}
let drag=null;
cv.addEventListener('mousedown',e=>drag={{x:e.clientX,y:e.clientY,b:e.button}});
addEventListener('mouseup',()=>drag=null);
addEventListener('mousemove',e=>{{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
 if(drag.b===2){{const s=dist*.0015;tgt[0]-=dx*s;tgt[1]+=dy*s;}}else{{az-=dx*.006;el=Math.max(-1.5,Math.min(1.5,el-dy*.006));}}draw();}});
cv.addEventListener('wheel',e=>{{e.preventDefault();dist*=Math.exp(e.deltaY*.001);draw();}},{{passive:false}});
cv.addEventListener('contextmenu',e=>e.preventDefault());
addEventListener('keydown',e=>{{if(e.key==='r'||e.key==='R'){{az=-2.3;el=.32;dist=RADIUS*1.6;tgt=[...CENTER];draw();}}}});
document.getElementById('ps').addEventListener('input',e=>{{ps=+e.target.value;draw();}});
draw();
</script>"""
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, 'w').write(html)
    print("wrote", args.out, f"({len(html)/1e6:.1f} MB, {len(xyz)} pts)")

if __name__ == '__main__':
    main()
