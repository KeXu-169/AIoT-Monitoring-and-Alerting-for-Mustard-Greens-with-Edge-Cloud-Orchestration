# esp32_eval.py - Chay 200 episode mo phong, moi buoc gui trang thai cho ESP32-S3 va nhan hanh dong
# Dung: python esp32_eval.py COM5          (Windows)   |   python esp32_eval.py /dev/ttyACM0
import sys, time, numpy as np, serial, onnxruntime as ort
from env import CAECOEnv
from baseline import rule_based_policy
PORT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
ser = serial.Serial(PORT, 115200, timeout=3); time.sleep(3); ser.reset_input_buffer()
sess = ort.InferenceSession("models/dqn_caeco_V7.onnx", providers=["CPUExecutionProvider"]); inp = sess.get_inputs()[0].name
SEQ = [0]
def esp_policy(s):
    SEQ[0] += 1; sid = SEQ[0]
    msg = (str(sid) + "," + ",".join(f"{v:.6f}" for v in s) + "\n").encode()
    for attempt in range(5):
        ser.write(msg)
        t_end = time.time() + 3
        while time.time() < t_end:
            line = ser.readline().decode(errors="ignore").strip()
            p = line.split(",")
            if len(p) == 3 and all(x.lstrip("-").isdigit() for x in p):
                if int(p[0]) == sid: return int(p[1]), int(p[2])
                continue          # tra loi cu (lech buoc) -> bo qua
            if line: print("ESP32 tra ve:", line)
    raise SystemExit("ESP32 khong phan hoi: kiem tra USB CDC On Boot = Enabled, dung cong COM, da dong Serial Monitor")
def onnx_policy(s): return int(np.argmax(sess.run(None, {inp: np.asarray(s, np.float32)[None]})[0]))
def run(label, policy, use_esp=False, seed=99):
    env = CAECOEnv(); R = []; dm = cc = dup = calls = warn = warn_p0 = agree = steps = 0; T = []
    for ep in range(N):
        s, _ = env.reset(seed=seed + ep); done = False; er = 0.0
        while not done:
            if use_esp:
                a, us = esp_policy(s); T.append(us); agree += (a == onnx_policy(s))
            else: a = policy(s)
            risk = round(s[0]*2); cd = s[5]
            if risk == 2 and a == 0: dm += 1
            if a in (1,2,3) and risk > 0 and cd > 0.125: cc += 1
            if a in (1,2,3) and cd < 0.125: dup += 1
            if a in (1,2,3): calls += 1
            if risk == 1: warn += 1; warn_p0 += (a == 0)
            s, r, te, tr, _ = env.step(a); er += r; steps += 1; done = te or tr
        R.append(er)
    print(f"\n== {label} ({N} episode)")
    print(f"Reward TB +- std : {np.mean(R):.0f} +- {np.std(R):.0f}")
    print(f"Danger bo sot {dm} | Goi dung luc {cc} | Canh bao lap {dup} | Tong goi Cloud {calls} | P0 khi Warning {warn_p0/warn*100:.1f}%")
    if use_esp:
        print(f"Trung hanh dong voi ONNX: {agree}/{steps} | Suy luan tren ESP32-S3: trung vi {np.median(T):.0f} us, max {np.max(T)} us")
run("DQN-CAECO tren ESP32-S3", None, use_esp=True)
run("Rule-based (doi chung, chay tren PC)", rule_based_policy)
