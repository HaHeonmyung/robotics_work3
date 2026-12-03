"""T10: where the commanded left-arm joint targets would put the hand (local linear map fitted on the demos) against where the hand is,
and against the soup can; evaluation episodes and demonstrations."""
import numpy as np, json, glob
Q=[];P=[];D=[]
for e in sorted(glob.glob("/home/cai/datasets/vla_lab/T10/oracle_raw/episode-*")):
    t=np.load(e+"/trajectory.npz",allow_pickle=True); g=np.abs(t["action"][:,15]); c=int(np.where(g<0.5*g.max())[0][0])
    Q.append(t["observation.state"][max(c-25,0):c+1,0:14:2]); P.append(t["observation.ee_pose"][max(c-25,0):c+1,0:3]); D.append((c,t["action"][:,0:14:2],t["observation.ee_pose"][:,0:3]))
Q=np.concatenate(Q);P=np.concatenate(P);W=np.linalg.lstsq(np.c_[Q,np.ones(len(Q))],P,rcond=None)[0]
def m(a):
    a=np.array(a,float); return "%+.2f [%+.2f, %+.2f]"%(np.median(a),np.percentile(a,25),np.percentile(a,75))
for k in (30,40,45):
    d=np.array([(ee[k]-np.r_[a[k],1.0]@W)*100 for c,a,ee in D]); print("demo step",k,"actual minus commanded (cm): x",m(d[:,0]),"y",m(d[:,1]),"z",m(d[:,2]))
for run in ["eval_smolvla_t1_t10","eval_base_rerun_rep1"]:
    R={30:[],40:[],45:[]}; C=[]; A=[]
    for f in sorted(glob.glob("/home/cai/vla_lab_runs/%s/T10/episode_seed*.npz"%run)):
        d=np.load(f,allow_pickle=True); tr=[json.loads(s) for s in d["trace"]]; a=d["actions"]
        if len(tr)<50: continue
        tcp=np.array([r["tcp_left"] for r in tr]); can=np.array(tr[0]["alphabet_soup"])
        for k in R: R[k].append((tcp[k]-np.r_[a[k,7:14],1.0]@W)*100)
        C.append((np.r_[a[45,7:14],1.0]@W-can)[:2]*100); A.append((tcp[45]-can)[:2]*100)
    for k in R:
        d=np.array(R[k]); print(run,"step",k,"actual minus commanded (cm): x",m(d[:,0]),"y",m(d[:,1]),"z",m(d[:,2]))
    C=np.array(C);A=np.array(A); print(run,"step 45: commanded minus can x",m(C[:,0]),"y",m(C[:,1]),"| actual minus can x",m(A[:,0]),"y",m(A[:,1]))
