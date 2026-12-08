# pi_eval.py - Danh gia DQN-CAECO (ONNX) va Rule-based tren cung 200 episode mo phong
import time, platform, numpy as np, onnxruntime as ort
from env import CAECOEnv
from baseline import rule_based_policy
sess = ort.InferenceSession("models/dqn_caeco_V7.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
def dqn_policy(s):
    q = sess.run(None, {inp: np.asarray(s, dtype=np.float32)[None, :]})[0]
    return int(np.argmax(q))
def run(policy, label, n=200, seed=99):
    env = CAECOEnv(); R=[]; dm=cc=dup=calls=steps=0; warn=warn_p0=0
    t0=time.time()
    for ep in range(n):
        s,_=env.reset(seed=seed+ep); done=False; er=0.0
        while not done:
            a=policy(s); risk=round(s[0]*2); cd=s[5]
            if risk==2 and a==0: dm+=1
            if a in (1,2,3) and risk>0 and cd>0.125: cc+=1
            if a in (1,2,3) and cd<0.125: dup+=1
            if a in (1,2,3): calls+=1
            if risk==1: warn+=1; warn_p0+=(a==0)
            s,r,te,tr,_=env.step(a); er+=r; steps+=1; done=te or tr
        R.append(er)
    print(f"\n== {label} ({time.time()-t0:.1f} s)")
    print(f"Reward TB +- std : {np.mean(R):.0f} +- {np.std(R):.0f} | min/median/max {np.min(R):.0f}/{np.median(R):.0f}/{np.max(R):.0f}")
    print(f"Danger bo sot    : {dm}")
    print(f"Goi dung luc     : {cc}")
    print(f"Canh bao lap     : {dup}")
    print(f"Tong goi Cloud   : {calls}")
    print(f"P0 khi Warning   : {warn_p0/warn*100:.1f}%")
print("Thiet bi:", platform.node(), platform.machine(), platform.platform())
print("Thoi diem:", time.strftime("%Y-%m-%d %H:%M:%S"))
run(dqn_policy, "DQN-CAECO (ONNX)")
run(rule_based_policy, "Rule-based")
