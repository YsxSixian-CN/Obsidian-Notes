#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager
import os
for cand in ["Microsoft YaHei", "SimHei", "Microsoft JhengHei", "DengXian"]:
    try:
        font_manager.findfont(cand, fallback_to_default=False)
        plt.rcParams["font.family"] = cand
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
OUT = r"C:\Users\YSX\Documents\Obsidian Vault\汇报笔记\多模态基础\llm\assets\images"
os.makedirs(OUT, exist_ok=True)
NAVY="#1f3b73"; TEAL="#0f9d8f"; ORANGE="#e8743b"; PURPLE="#7b5ea7"
GREY="#6b7280"; LBLUE="#dbe7f3"; LGREEN="#d8eeda"; LORANGE="#fbe3d2"
LGREY="#eef0f3"; RED="#c0392b"; GREEN="#2e8b57"
def synth_image(n=96):
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n, 3), dtype=np.float32)
    for c,(a,b) in enumerate([(0.95,0.55),(0.55,0.75),(0.35,0.85)]):
        img[..., c] = a*(1-yy)+b*yy
    img[yy>0.66] = [0.20,0.42,0.22]
    cy,cx,r = 0.30*n,0.66*n,0.12*n
    sun=(yy*n-cy)**2+(xx*n-cx)**2 < r**2
    img[sun]=[1.0,0.82,0.28]
    halo=(yy*n-cy)**2+(xx*n-cx)**2 < (r*1.7)**2
    img[halo]=np.clip(img[halo]+0.12,0,1)
    return np.clip(img,0,1)
def add_noise(img,t):
    a_bar=np.cos((t*np.pi)/2)**2
    return a_bar*img+(1-a_bar)*np.random.randn(*img.shape).astype(np.float32)
np.random.seed(7)
x0=synth_image()
ts=[0.0,0.25,0.5,0.75,1.0]
panels=[add_noise(x0,t) for t in ts]
fig,ax=plt.subplots(figsize=(13,5.6),dpi=150)
ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis("off")
bw,bh,gap,x0pos=1.5,1.9,0.45,0.5
for i,(t,im) in enumerate(zip(ts,panels)):
    x=x0pos+i*(bw+gap)
    ax.add_patch(FancyBboxPatch((x,2.0),bw,bh,boxstyle="round,pad=0.02,rounding_size=0.08",linewidth=1.2,edgecolor=NAVY,facecolor="white"))
    ax.imshow(im,extent=[x+0.13,x+0.13+bw-0.26,2.45,2.45+bh-0.6],aspect="auto")
    lbl=["$x_0$ (原图)","$x_{250}$","$x_{500}$","$x_{750}$","$x_T$ (纯噪声)"][i]
    ax.text(x+bw/2,4.12,lbl,ha="center",va="bottom",fontsize=11.5,color=NAVY)
    ax.text(x+bw/2,1.78,"t = %d"%(t*1000),ha="center",va="top",fontsize=9.5,color=GREY)
ax.annotate("",xy=(x0pos+4*(bw+gap)+bw-0.05,1.15),xytext=(x0pos+0.05,1.15),arrowprops=dict(arrowstyle="-|>",color=ORANGE,lw=3))
ax.text(x0pos+2*(bw+gap)+bw/2,0.70,"前向过程 $q$：逐步加噪（固定、无需学习）",ha="center",va="top",fontsize=12,color=ORANGE,fontweight="bold")
ax.annotate("",xy=(x0pos+0.05,5.35),xytext=(x0pos+4*(bw+gap)+bw-0.05,5.35),arrowprops=dict(arrowstyle="-|>",color=TEAL,lw=3))
ax.text(x0pos+2*(bw+gap)+bw/2,5.77,"反向过程 $p_\\theta$：逐步去噪（神经网络 $\\epsilon_\\theta$ 学习）",ha="center",va="bottom",fontsize=12,color=TEAL,fontweight="bold")
plt.tight_layout(pad=0.4)
plt.savefig(os.path.join(OUT,"diffusion-01-forward-reverse.png"),dpi=150,bbox_inches="tight",facecolor="white")
plt.close(); print("saved diffusion-01")
fig,ax=plt.subplots(figsize=(13.5,7.2),dpi=150)
ax.set_xlim(0,13.5); ax.set_ylim(0,7.2); ax.axis("off")
def box(x,y,w,h,text,fc,ec=NAVY,fs=10.5,fw="normal",tc="#10243f"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.10",linewidth=1.4,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,color=tc,fontweight=fw)
def arrow(x1,y1,x2,y2,color=GREY,lw=2.0):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=color,lw=lw))
box(0.3,5.3,1.6,0.9,"输入图像\n$x \\in \\mathbb{R}^{HWC}$",LGREY)
box(2.4,5.3,1.9,0.9,"VAE 编码器\n$\\mathcal{E}$",LBLUE)
box(4.9,5.3,2.0,0.9,"潜变量 $z$\n$\\in \\mathbb{R}^{hwc}$",LORANGE,ec=ORANGE,fw="bold")
box(7.4,4.6,3.2,2.2,"","#fbf6ec",ec=PURPLE)
ax.text(9.0,6.62,"扩散去噪（在潜空间进行）",ha="center",fontsize=11,color=PURPLE,fontweight="bold")
box(7.6,5.7,2.8,0.8,"U-Net / DiT 去噪网络\n$\\epsilon_\\theta(z_t, t, c)$","#efe6f6",ec=PURPLE)
box(10.9,5.3,1.9,0.9,"VAE 解码器\n$\\mathcal{D}$",LBLUE)
box(9.5,3.4,1.9,0.9,"输出图像",LGREEN,ec=GREEN,fw="bold")
box(0.6,1.7,3.2,1.0,"文本提示 prompt\n\"一只戴墨镜的柴犬，赛博朋克\"",LORANGE,ec=ORANGE)
box(4.4,1.7,2.6,1.0,"文本编码器\nCLIP / T5-XXL",LBLUE)
box(7.5,1.7,3.1,1.0,"条件向量 $c$\n经 Cross-Attn 注入","#efe6f6",ec=PURPLE)
arrow(1.9,5.75,2.4,5.75); arrow(4.3,5.75,4.9,5.75)
arrow(6.9,5.75,7.6,6.1,color=PURPLE); arrow(10.4,6.1,10.9,5.75,color=PURPLE)
arrow(11.4,5.3,11.2,4.3)
arrow(3.8,2.2,4.4,2.2,color=ORANGE); arrow(7.0,2.2,7.5,2.2,color=PURPLE)
arrow(9.0,2.7,9.0,5.7,color=PURPLE)
box(11.0,1.7,2.2,1.0,"时间步 $t$\n+ guidance $\\omega$",LGREEN,ec=GREEN)
arrow(11.7,2.7,10.0,5.7,color=GREEN)
ax.text(6.75,0.55,"核心：把昂贵的像素空间扩散，搬到 VAE 压缩后的潜空间 $z$（约压缩 8×）",ha="center",fontsize=11.5,color=RED,fontweight="bold")
plt.tight_layout(pad=0.4)
plt.savefig(os.path.join(OUT,"diffusion-02-ldm-architecture.png"),dpi=150,bbox_inches="tight",facecolor="white")
plt.close(); print("saved diffusion-02")
fig,axes=plt.subplots(1,2,figsize=(13.5,5.6),dpi=150)
x,w,h,dy=0.9,4.7,0.78,0.5
ax=axes[0]; ax.set_xlim(0,6.5); ax.set_ylim(0,7.2); ax.axis("off")
ax.text(3.25,6.8,"训练 Training",ha="center",fontsize=13.5,color=NAVY,fontweight="bold")
train=[("采样数据 $x_0$；随机采样 $t\\sim U(1,T)$",LBLUE,NAVY),("采样噪声 $\\epsilon \\sim \\mathcal{N}(0,I)$",LBLUE,NAVY),("前向加噪 $x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon$",LORANGE,ORANGE),("网络预测 $\\hat\\epsilon = \\epsilon_\\theta(x_t, t)$","#efe6f6",PURPLE),("损失 $\\mathcal{L} = \\|\\epsilon - \\hat\\epsilon\\|^2$，梯度更新 $\\theta$",LGREEN,GREEN)]
yy=5.6
for i,(txt,fc,ec) in enumerate(train):
    ax.add_patch(FancyBboxPatch((x,yy),w,h,boxstyle="round,pad=0.02,rounding_size=0.10",linewidth=1.4,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,yy+h/2,txt,ha="center",va="center",fontsize=10.2,color="#10243f")
    if i<len(train)-1:
        ax.annotate("",xy=(x+w/2,yy-dy+h-0.02),xytext=(x+w/2,yy-0.02),arrowprops=dict(arrowstyle="-|>",color=GREY,lw=2.0))
    yy-=(h+dy)
ax.text(3.25,0.55,"关键：训练只练“预测噪声”，从不反向逐步采样",ha="center",fontsize=10.5,color=RED,fontweight="bold")
ax=axes[1]; ax.set_xlim(0,6.5); ax.set_ylim(0,7.2); ax.axis("off")
ax.text(3.25,6.8,"采样 Sampling（推理）",ha="center",fontsize=13.5,color=TEAL,fontweight="bold")
samp=[("从纯噪声开始 $x_T \\sim \\mathcal{N}(0,I)$",LBLUE,NAVY),("for $t = T, T-1, \\dots, 1$：","#f3f4f6",GREY),("预测噪声 $\\epsilon_\\theta(x_t, t, c)$（CFG 合并条件/无条件）","#efe6f6",PURPLE),("更新 $x_{t-1}$（DDPM / DDIM / DPM-Solver 采样器）",LORANGE,ORANGE),("得到 $x_0$（生成图像）",LGREEN,GREEN)]
yy=5.6
for i,(txt,fc,ec) in enumerate(samp):
    ax.add_patch(FancyBboxPatch((x,yy),w,h,boxstyle="round,pad=0.02,rounding_size=0.10",linewidth=1.4,edgecolor=ec,facecolor=fc))
    ax.text(x+w/2,yy+h/2,txt,ha="center",va="center",fontsize=10.2,color="#10243f")
    if i<len(samp)-1:
        ax.annotate("",xy=(x+w/2,yy-dy+h-0.02),xytext=(x+w/2,yy-0.02),arrowprops=dict(arrowstyle="-|>",color=GREY,lw=2.0))
    yy-=(h+dy)
ax.text(3.25,0.55,"采样步数 = 质量与速度的权衡（1 步 ~ 1000 步）",ha="center",fontsize=10.5,color=RED,fontweight="bold")
plt.tight_layout(pad=0.6)
plt.savefig(os.path.join(OUT,"diffusion-03-training-inference.png"),dpi=150,bbox_inches="tight",facecolor="white")
plt.close(); print("saved diffusion-03"); print("ALL DONE")
