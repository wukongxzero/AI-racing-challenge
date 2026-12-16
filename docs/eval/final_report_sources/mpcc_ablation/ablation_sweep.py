import sys, json, os, time
sys.path.insert(0, os.getcwd())
from sim import RacingEnv
from eval.metrics import run_episode
from controllers.mpc import driver as d
from controllers.mpc.driver import MPCCDriver
from controllers.mpc.dynamic_mpcc import DynamicConfig
from eval.drivers import AssumedGrip
name=sys.argv[1]; over=json.loads(sys.argv[2]); track=sys.argv[3]
mu=float(sys.argv[4]) if len(sys.argv)>4 else 1.0
told=(sys.argv[5]=="told") if len(sys.argv)>5 else True
realtime=(sys.argv[6]=="rt") if len(sys.argv)>6 else False
cfg=dict(d.RACE); cfg.update(over)
env=RacingEnv(car="mujoco",track=track,off_track="grass",max_laps=3,time_limit=180.0,mu_scale=mu)
pe=env if told else AssumedGrip(env,1.0,car="mujoco")
pol=MPCCDriver(pe,DynamicConfig(**cfg))
t=time.time()
r=run_episode(env,pol,name=name,seed=0,realtime=realtime)
m=r["metrics"]
import numpy as np
c=r["compute_s"]; c=c[~np.isnan(c)]*1000
out=dict(name=name,track=track,mu=mu,told=told,rt=realtime,laps=m["lap_times"],best=m.get("best_lap"),
 clean=m.get("clean_laps"),off=m["off_track_events"],maxec=m.get("max_abs_e_c"),steer=m.get("steer_rate_rms"),
 ms_mean=float(c.mean()),ms_p95=float(np.percentile(c,95)),ms_max=float(c.max()),misses=m.get("deadline_misses"),
 meanv=m.get("mean_speed"),reuse=pol.plan_reuses,fb=pol.fallbacks,rec=pol.recoveries,wall=time.time()-t)
print(json.dumps(out))
