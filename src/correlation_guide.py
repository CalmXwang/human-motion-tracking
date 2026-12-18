"""Online multi-channel discriminative correlation filter, implemented in NumPy.

No detector, pretrained weights, annotations, or video-specific parameters.
"""
import cv2
import numpy as np

from tracking_utils import clip_box


class CorrelationGuide:
    PARAMS=dict(search_padding=2.5,feature_size=32,learning_rate=.025,
                ridge=.01,scale_factors=[.96,.98,1.,1.02,1.04],scale_penalty=.985,
                update_psr=6.,version=1)

    def __init__(self,frame,box):
        self.window=tuple(box)
        self.initial_size=np.array(box[2:],dtype=float)
        self.size=np.array(box[2:],dtype=float)
        self.center=np.array([box[0]+box[2]/2,box[1]+box[3]/2],dtype=float)
        self.hann=np.outer(np.hanning(32),np.hanning(32)).astype(np.float32)
        yy,xx=np.indices((32,32));yy=np.minimum(yy,32-yy);xx=np.minimum(xx,32-xx)
        self.yf=np.fft.fft2(np.exp(-.5*(xx*xx+yy*yy)/(1.8**2)))
        self.numerator,self.denominator=self.train(self.features(frame,self.center,self.size))
        self.quality=0.

    def features(self,frame,center,size):
        patchsize=np.maximum(8,np.rint(size*2.5)).astype(int)
        # Replicated image borders allow partially truncated targets.
        px,py=map(int,patchsize//2+2)
        padded=cv2.copyMakeBorder(frame,py,py,px,px,cv2.BORDER_REPLICATE)
        patch=cv2.getRectSubPix(padded,tuple(map(int,patchsize)),tuple(map(float,center+[px,py])))
        patch=cv2.resize(patch,(128,128))
        gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=1);dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=1)
        magnitude,angle=cv2.cartToPolar(dx,dy)
        bins=(angle*(9/np.pi)).astype(np.int32)%9
        hog=np.stack([cv2.resize(np.where(bins==i,magnitude,0),(32,32),interpolation=cv2.INTER_AREA) for i in range(9)])
        norm=np.sqrt(np.sum(hog*hog,axis=0)+.005)
        hog=np.minimum(hog/norm,.4)
        intensity=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA)
        intensity=(intensity-intensity.mean())/(intensity.std()+.05)
        lab=cv2.cvtColor(patch,cv2.COLOR_BGR2LAB).astype(np.float32)/255-.5
        colors=cv2.resize(lab,(32,32),interpolation=cv2.INTER_AREA).transpose(2,0,1)
        return np.concatenate([hog, intensity[None]*.2, colors*.5])*self.hann

    def train(self,features):
        xf=np.fft.fft2(features,axes=(-2,-1))
        return self.yf[None]*np.conj(xf),np.sum(np.abs(xf)**2,axis=0)

    def update(self,frame):
        best=None
        for scale in self.PARAMS['scale_factors']:
            feature=self.features(frame,self.center,self.size*scale)
            zf=np.fft.fft2(feature,axes=(-2,-1))
            response=np.real(np.fft.ifft2(np.sum(self.numerator*zf,axis=0)/(self.denominator+.01)))
            y,x=np.unravel_index(np.argmax(response),response.shape)
            score=response[y,x]*(1 if scale==1 else .985)
            if best is None or score>best[0]:best=score,x,y,scale,response
        score,x,y,scale,response=best
        shift=np.array([x if x<=16 else x-32,y if y<=16 else y-32],dtype=float)
        # Parabolic subpixel peak fit.
        for axis,(index,other) in enumerate(((x,y),(y,x))):
            if axis==0:a,b,c=response[y,(x-1)%32],response[y,x],response[y,(x+1)%32]
            else:a,b,c=response[(y-1)%32,x],response[y,x],response[(y+1)%32,x]
            denom=a-2*b+c
            if abs(denom)>1e-8:shift[axis]+=.5*(a-c)/denom
        self.center+=shift*self.size*2.5*scale/32
        self.size=np.clip(self.size*scale,self.initial_size*.4,self.initial_size*3.)
        box=clip_box((* (self.center-self.size/2),*self.size),frame.shape)
        self.window=box
        sidelobe=response.copy()
        for dy in range(-4,5):
            for dx in range(-4,5):sidelobe[(y+dy)%32,(x+dx)%32]=np.nan
        self.quality=float((response[y,x]-np.nanmean(sidelobe))/(np.nanstd(sidelobe)+1e-6))
        if self.quality>6:
            num,den=self.train(self.features(frame,self.center,self.size))
            self.numerator=.975*self.numerator+.025*num
            self.denominator=.975*self.denominator+.025*den
        return box
