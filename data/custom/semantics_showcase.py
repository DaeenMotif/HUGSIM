#!/usr/bin/env python3
"""Build a reviewable montage of InverseForm semantics: per frame, [ RGB | colorized-semantic | overlay ],
plus a Cityscapes class-color legend so quality can be judged by eye."""
import os, argparse
import numpy as np
import cv2

# Cityscapes trainId -> (name, RGB)
PALETTE = {
    0:('road',(128,64,128)),1:('sidewalk',(244,35,232)),2:('building',(70,70,70)),
    3:('wall',(102,102,156)),4:('fence',(190,153,153)),5:('pole',(153,153,153)),
    6:('traffic light',(250,170,30)),7:('traffic sign',(220,220,0)),8:('vegetation',(107,142,35)),
    9:('terrain',(152,251,152)),10:('sky',(70,130,180)),11:('person',(220,20,60)),
    12:('rider',(255,0,0)),13:('car',(0,0,142)),14:('truck',(0,0,70)),15:('bus',(0,60,100)),
    16:('train',(0,80,100)),17:('motorcycle',(0,0,230)),18:('bicycle',(119,11,32)),
}

def colorize(sem):
    h,w = sem.shape; out = np.zeros((h,w,3),np.uint8)
    for k,(_,rgb) in PALETTE.items():
        out[sem==k] = rgb[::-1]  # BGR
    return out

def legend(width):
    rows = (len(PALETTE)+3)//4
    cell_h=34; img=np.full((rows*cell_h+8, width, 3),255,np.uint8)
    cw = width//4
    for i,(k,(name,rgb)) in enumerate(PALETTE.items()):
        r,c = divmod(i,4); x=c*cw+8; y=r*cell_h+8
        cv2.rectangle(img,(x,y),(x+26,y+24),tuple(int(v) for v in rgb[::-1]),-1)
        cv2.rectangle(img,(x,y),(x+26,y+24),(0,0,0),1)
        cv2.putText(img,f"{k} {name}",(x+32,y+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    return img

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--scene',required=True)
    ap.add_argument('--cam',type=int,default=1)   # 1-based cam_N
    ap.add_argument('--frames',type=int,nargs='+',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--panel-w',type=int,default=640)
    args=ap.parse_args()

    rows=[]
    for fi in args.frames:
        rgb=cv2.imread(os.path.join(args.scene,'images',f'cam_{args.cam}',f'{fi:06d}.png'))
        sem=np.load(os.path.join(args.scene,'semantics',f'cam_{args.cam}',f'{fi:06d}.npy'))
        if rgb is None: continue
        col=colorize(sem)
        ovl=cv2.addWeighted(rgb,0.55,col,0.45,0)
        H,W=rgb.shape[:2]; pw=args.panel_w; ph=int(H*pw/W)
        trip=np.hstack([cv2.resize(rgb,(pw,ph)),
                        np.full((ph,4,3),255,np.uint8),cv2.resize(col,(pw,ph)),
                        np.full((ph,4,3),255,np.uint8),cv2.resize(ovl,(pw,ph))])
        cv2.putText(trip,f"frame {fi}: RGB | semantic | overlay",(10,26),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
        rows.append(trip); rows.append(np.full((4,trip.shape[1],3),255,np.uint8))
    montage=np.vstack(rows)
    montage=np.vstack([montage, legend(montage.shape[1])])
    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    cv2.imwrite(args.out,montage)
    print("wrote",args.out, montage.shape)

if __name__=='__main__':
    main()
