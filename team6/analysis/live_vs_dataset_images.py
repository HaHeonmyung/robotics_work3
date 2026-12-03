"""Are the images the policy was trained on (decoded from the dataset videos) the same as what it sees live for the same layout seed?"""
import numpy as np, json, sys
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401 (import order: lets the video decoder load)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
live=np.load(sys.argv[1],allow_pickle=True); root=sys.argv[2]; tidx=int(sys.argv[3])
ds=LeRobotDataset("local/merged",root=root); hf=ds.hf_dataset
ep=np.array(hf["episode_index"]); fr=np.array(hf["frame_index"]); ti=np.array(hf["task_index"])
print("dataset features:", {k:v["shape"] for k,v in ds.meta.features.items() if "image" in k}, "| video info:", {k:v.get("info") for k,v in ds.meta.features.items() if "image" in k})
idx0=[int(np.where((ep==e)&(fr==0))[0][0]) for e in sorted(set(ep[ti==tidx].tolist()))]
items=[ds[i] for i in idx0]
print("dataset state frame 0:", np.round(items[0]["observation.state"].numpy(),3).tolist()); print("live state:           ", np.round(live["states"][0],3).tolist())
for cam in ("front","left","right"):
    L=live["img_"+cam].astype(np.float32)   # (6,H,W,3) 0..255
    Dm=np.stack([(it["observation.images."+cam].permute(1,2,0).numpy()*255.0) for it in items])
    print(cam,"live shape",L.shape[1:],"dataset shape",Dm.shape[1:])
    if L.shape[1:]!=Dm.shape[1:]: continue
    for s in range(3):
        diff=np.abs(Dm-L[s][None]).mean((1,2,3)); j=int(diff.argmin()); o=np.sort(diff)
        dd=Dm[j]-L[s]
        print("  live seed",s,"best dataset episode",j,"mean |diff| %.2f (next best %.2f) | signed mean per channel"%(o[0],o[1]),np.round(dd.mean((0,1)),2).tolist(),"| p99 |diff| %.1f"%np.percentile(np.abs(dd),99),"| live mean",np.round(L[s].mean((0,1)),1).tolist(),"dataset mean",np.round(Dm[j].mean((0,1)),1).tolist())
