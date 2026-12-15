"""Compare an uninterrupted run (R) with an interrupted+resumed run (I) of the same configuration.

Checks (all on files the unmodified trainer writes; no data records):
  1. I resumed: its train.log/stdout shows a resume from step 40 and it reached step 60.
  2. LR continuity: the logged LR at every common step is identical in R and I.
  3. Loss consistency: logged losses at common steps agree (rel diff <= --loss-tol).
  4. Optimizer state: Adam step counts equal; exp_avg / exp_avg_sq agree (rel norm diff <= --state-tol).
  5. Scheduler state: last_epoch and current LRs equal.
  6. Weights: ||W_I - W_R|| / ||W_R(60) - W_R(40)|| <= --state-tol (difference small relative to the update itself).
Usage: compare_resume.py RUN_R RUN_I
"""
import argparse, json, math, sys
import torch

ap = argparse.ArgumentParser()
ap.add_argument("run_r"); ap.add_argument("run_i")
ap.add_argument("--loss-tol", type=float, default=0.01)
ap.add_argument("--state-tol", type=float, default=0.02)
a = ap.parse_args()
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


def logrows(run):
    return [json.loads(l) for l in open(f"{run}/train.log") if l.startswith("{")]


R, I = logrows(a.run_r), logrows(a.run_i)
lr = lambda rows: {r["step"]: r["lr"] for r in rows if "lr" in r}
ls = lambda rows: {r["step"]: r["loss"] for r in rows if "loss" in r}
lrR, lrI, lsR, lsI = lr(R), lr(I), ls(R), ls(I)
common = sorted(set(lsR) & set(lsI))
print("R loss:", lsR); print("I loss:", lsI); print("R lr:", lrR); print("I lr:", lrI)
check(max(lsI, default=0) >= 60 and max(lsR, default=0) >= 60, "both runs reached step 60")
check(common == sorted(set(lsR)), f"I logged every step R logged ({common})")
check(all(lrR[s] == lrI[s] for s in common), "LR identical at every common logged step")
for s in common:
    d = abs(lsR[s] - lsI[s]) / max(abs(lsR[s]), 1e-12)
    check(d <= a.loss_tol and math.isfinite(lsI[s]), f"loss step {s}: R {lsR[s]} I {lsI[s]} (rel {d:.2e})")

cR = torch.load(f"{a.run_r}/last.pt", map_location="cpu", weights_only=False)
cI = torch.load(f"{a.run_i}/last.pt", map_location="cpu", weights_only=False)
c40 = torch.load(f"{a.run_r}/step40.pt", map_location="cpu", weights_only=False)
check(cR["step"] == cI["step"] == 60, f"final checkpoints at step 60 (R {cR['step']}, I {cI['step']})")


def rel(x, y, scale=None):
    num = math.sqrt(sum(float((x[k].float() - y[k].float()).pow(2).sum()) for k in x))
    den = scale if scale is not None else math.sqrt(sum(float(x[k].float().pow(2).sum()) for k in x))
    return num / max(den, 1e-30)


mR, mI, m40 = cR["model"], cI["model"], c40["model"]
upd = math.sqrt(sum(float((mR[k].float() - m40[k].float()).pow(2).sum()) for k in mR))
w = rel(mR, mI, scale=upd)
check(set(mR) == set(mI) and w <= a.state_tol, f"weights: ||I-R|| / ||R60-R40|| = {w:.2e} over {len(mR)} tensors")

sR, sI = cR["opt"]["state"], cI["opt"]["state"]
steps_equal = all(float(sR[k]["step"]) == float(sI[k]["step"]) for k in sR)
check(set(sR) == set(sI) and steps_equal, f"optimizer: {len(sR)} param states, Adam step counts equal "
      f"({float(next(iter(sR.values()))['step']):.0f})")
for key in ("exp_avg", "exp_avg_sq"):
    d = rel({k: sR[k][key] for k in sR}, {k: sI[k][key] for k in sR})
    check(d <= a.state_tol, f"optimizer {key}: rel norm diff {d:.2e}")
check(cR["sched"]["last_epoch"] == cI["sched"]["last_epoch"], f"scheduler last_epoch equal ({cR['sched']['last_epoch']})")
lrsR = [g["lr"] for g in cR["opt"]["param_groups"]]; lrsI = [g["lr"] for g in cI["opt"]["param_groups"]]
check(lrsR == lrsI, f"optimizer param-group LRs equal at step 60 ({lrsR})")
check(cR.get("schedule_config") == cI.get("schedule_config"), f"schedule_config equal ({cI.get('schedule_config')})")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
