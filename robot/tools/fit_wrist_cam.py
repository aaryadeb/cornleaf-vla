"""Fit the real wrist camera pose in the sim EE frame from an open + a closed gripper frame (same arm pose) and Kinova's meshes."""
import cv2, numpy as np, math, struct, sys
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
M="/home/administrator/catkin_ws/src/ros_kortex/kortex_description/grippers/gen3_lite_2f/meshes/"
REF="/home/administrator/cornleaf-vla/robot/reference_frames/real_wrist_start39_2026-12-21_wedge12"   # frames turned 180 deg
FX,FY,CX,CY=603.5,603.05,639-309.94,479-249.02
def stl(f):
    b=open(M+f,"rb").read(); n=struct.unpack("<I",b[80:84])[0]
    return np.frombuffer(b,np.dtype([("n","<f4",3),("v","<f4",(3,3)),("a","<u2")]),n,84)["v"].astype(float)
def T(xyz,ry=0,rz=0):
    c,s=math.cos(ry),math.sin(ry); A=np.array([[c,0,s],[0,1,0],[-s,0,c]]); c,s=math.cos(rz),math.sin(rz)
    R=np.eye(4); R[:3,:3]=A@np.array([[c,-s,0],[s,c,0],[0,0,1]]); R[:3,3]=xyz; return R
mesh={k:stl(k+"_link.STL") for k in ("gripper_base","right_finger_prox","right_finger_dist","left_finger_prox","left_finger_dist")}
def gripper(q,tip):
    r=T((0,-.030501,.070003),math.pi/2,q); l=T((0,.0305,.070003),math.pi/2,-q)
    P={"gripper_base":np.eye(4),"right_finger_prox":r,"left_finger_prox":l,"right_finger_dist":r@T((-.045636,.020423,0),0,tip),"left_finger_dist":l@T((-.045636,-.020423,.0000699),0,-tip)}
    return {k:mesh[k]@P[k][:3,:3].T+P[k][:3,3] for k in mesh}
closed=gripper(-.08997,.20982); opened=gripper(.69097,-.31810)
R0=np.array([[0,-1,0],[-1,0,0],[0,0,-1.]]).T   # columns right, up, back at tilt 0 = sim quat (0,.7071,-.7071,0)
def camR(tilt,pan,roll):
    t,p,r=np.radians((tilt,pan,roll)); X=np.array([[1,0,0],[0,math.cos(t),-math.sin(t)],[0,math.sin(t),math.cos(t)]])
    Y=np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]]); Z=np.array([[math.cos(r),-math.sin(r),0],[math.sin(r),math.cos(r),0],[0,0,1]])
    return R0@X@Y@Z
def mask(parts,p,sc=.5,pad=60):
    im=np.zeros((int((480+2*pad)*sc),int((640+2*pad)*sc)),np.uint8); R=camR(*p[3:])
    for v in parts.values():
        c=(v-p[:3])@R; z=-c[...,2]; ok=(z>.02).all(1); c,z=c[ok],z[ok]
        uv=np.stack([CX+FX*c[...,0]/z,CY-FY*c[...,1]/z],-1); uv=((uv+pad)*sc)
        uv=uv[((uv.max(1)>0)&(uv.min(1)<[im.shape[1],im.shape[0]])).all(1)]
        for t in np.round(np.clip(uv,-3000,3000)*16).astype(np.int32): cv2.fillConvexPoly(im,t,1,shift=4)
    a=int(pad*sc); return im[a:im.shape[0]-a,a:im.shape[1]-a]
C=cv2.imread(REF+"_closed.png"); O=cv2.imread(REF+".png")
d=cv2.GaussianBlur(cv2.absdiff(C,O),(5,5),0).max(2); D=cv2.morphologyEx((d>22).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); D[200:]=0
mc,mo=D.copy(),D.copy(); mc[:,352:]=0; mo[:,:352]=0
mc,mo=[cv2.resize(m,(320,240),interpolation=cv2.INTER_NEAREST) for m in (mc,mo)]
dt=[(cv2.distanceTransform(1-m,cv2.DIST_L2,5)+cv2.distanceTransform(m,cv2.DIST_L2,5)) for m in (mc,mo)]
def cost(p):
    e=0
    for g,m,w in ((closed,mc,dt[0]),(opened,mo,dt[1])):
        r=mask(g,p); x=(r!=m); e+=(x*np.minimum(w,30)).sum()/m.sum()+x.sum()/m.sum()
    return e
S=np.array([.01,.01,.01,3,3,3])
def fit(a):
    free,start=a; free=np.array(free); base=np.array(start,float)
    f=lambda u:cost(base+np.bincount(free,u,6)*S)
    n=len(free); sim=np.vstack([np.zeros(n),np.eye(n)*1.0])
    r=minimize(f,np.zeros(n),method="Nelder-Mead",options=dict(maxfev=450,xatol=.01,fatol=1e-4,initial_simplex=sim))
    return r.fun,base+np.bincount(free,r.x,6)*S,len(free)
def iou(p): return [round(float((mask(g,p)&m).sum()/(mask(g,p)|m).sum()),3) for g,m in ((closed,mc),(opened,mo))]
if __name__=="__main__":
    print("tris",{k:len(v) for k,v in mesh.items()},"closed tip z",closed["right_finger_dist"][...,2].max().round(4),"mask px",mc.sum(),mo.sum())
    sims=[.065,0,.028,12,0,0]; print("sim pose cost",round(cost(np.array(sims)),2),"IoU",iou(np.array(sims,float)))
    jobs=[((0,1,2,3),(x,y,z,t,0,0)) for x,y,z,t in ((.065,-.035,.028,12),(.055,-.03,.04,14),(.06,-.02,.05,12),(.07,-.045,.01,12))]
    jobs+=[((0,1,2,3,4,5),(x,y,z,t,pn,0)) for x,y,z,t,pn in ((.065,-.035,.028,12,0),(.055,-.03,.04,14,3),(.065,0,.028,12,-15),(.065,0,.028,12,15))]
    import time; t0=time.time()
    with ProcessPoolExecutor(4) as ex: res=list(ex.map(fit,jobs))
    for c,p,n in sorted(res,key=lambda r:r[0]): print(n,"free cost %.3f"%c,"x y z mm",(p[:3]*1000).round(1),"tilt pan roll",p[3:].round(1),"IoU",iou(p))
    print(round(time.time()-t0),"s"); best=min(res,key=lambda r:r[0])[1]; np.save("/tmp/fit_wrist_cam_best.npy",best)
    out=[]
    for im,g in ((C,closed),(O,opened)):
        r=mask(g,best,1.0,60); o=im.copy(); cs,_=cv2.findContours(r,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,(0,79,255),2); out.append(o)
    cv2.imwrite("/tmp/fit_wrist_cam_overlay.png",np.hstack(out))
