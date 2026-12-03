"""T10: a joints -> hand map fitted on EVALUATION episodes (commanded left-arm joints at step t, measured hand at step t; the hand is slow
there), which covers joint combinations the demos never contain. With it: where do the DEMO targets and the policy targets put the hand?"""
import numpy as np, json, glob
np.set_printoptions(precision=3, suppress=True, linewidth=200)
RUNS=["eval_smolvla_t1_t10","eval_baseline_rep2","eval_base_rerun_rep1","eval_base_rerun_rep2"]
Qe=[];Pe=[];EV=[]
for run in RUNS:
    for f in sorted(glob.glob("/home/cai/vla_lab_runs/%s/T10/episode_seed*.npz"%run)):
        d=np.load(f,allow_pickle=True); tr=[json.loads(s) for s in d["trace"]]; a=d["actions"]
        if len(tr)<60: continue
        tcp=np.array([r["tcp_left"] for r in tr]); can=np.array(tr[0]["alphabet_soup"])
        for k in range(38,50,2): Qe.append(a[k-2,7:14]); Pe.append(tcp[k])
        EV.append((a[45,7:14],tcp[47],can))
Qe=np.array(Qe);Pe=np.array(Pe); A=np.c_[Qe,np.ones(len(Qe))]; We=np.linalg.lstsq(A,Pe,rcond=None)[0]
print("eval-fitted map: n",len(Qe),"rms mm",np.round(np.sqrt(((A@We-Pe)**2).mean(0))*1000,1),"| singular values of centred joints",np.round(np.linalg.svd(Qe-Qe.mean(0),compute_uv=False),2))
def m(a):
    a=np.array(a,float); return "%+.2f [%+.2f, %+.2f]"%(np.median(a),np.percentile(a,25),np.percentile(a,75))
D=[];JD=[]
for e in sorted(glob.glob("/home/cai/datasets/vla_lab/T10/oracle_raw/episode-*")):
    t=np.load(e+"/trajectory.npz",allow_pickle=True); g=np.abs(t["action"][:,15]); c=int(np.where(g<0.5*g.max())[0][0])
    o=json.load(open(e+"/initial_state.json"))["layout"]["objects_robot_frame"]["alphabet_soup"]
    D.append((np.r_[t["action"][c,0:14:2],1.0]@We-t["observation.ee_pose"][c,0:3])*100); JD.append(t["action"][c,0:14:2])
D=np.array(D); print("check on demos: map(demo target) minus demo hand at close (cm): x",m(D[:,0]),"y",m(D[:,1]),"z",m(D[:,2]))
JD=np.array(JD); JE=np.array([q for q,_,_ in EV])
print("left-arm joint targets near the grasp: demo mean",JD.mean(0),"std",JD.std(0)); print("                                     eval mean",JE.mean(0),"std",JE.std(0)); print("  eval minus demo",JE.mean(0)-JD.mean(0))
J=We[:7]   # d(hand)/d(joint), m per rad
dq=JE.mean(0)-JD.mean(0)
print("hand shift implied by the mean joint difference (cm): total",np.round(dq@J*100,2),"| per joint (x,y,z):"); print(np.round(dq[:,None]*J*100,2))
