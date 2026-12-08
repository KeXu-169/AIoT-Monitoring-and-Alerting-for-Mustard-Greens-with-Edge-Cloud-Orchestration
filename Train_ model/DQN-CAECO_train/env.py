# env.py
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from config import ENV

class CAECOEnv(gym.Env):
    """
    DQN-CAECO: Collaborative AI Edge-Cloud Orchestration

    State (7 chiều, normalize [0,1]):
        [risk_level, severity_index, network_status,
         cpu_usage, ram_usage, ai_cooldown_norm,
         consecutive_warning_norm]

    Action (4):
        0 = P0 — Autonomous Edge (không gọi Cloud)
        1 = P1 — Predictive Collaboration (LSTM Forecast)
        2 = P2 — Decision Support (Forecast + Agent)
        3 = P3 — Emergency Collaboration (Forecast + Agent + Alert)

    Reward:
        Ưu tiên: không bỏ sót Danger > gọi đúng lúc > giảm dư thừa
    """

    ACTION_NAMES = {
        0: "P0_AUTONOMOUS",
        1: "P1_FORECAST",
        2: "P2_DECISION",
        3: "P3_EMERGENCY",
    }

    # Risk level encoding
    NORMAL  = 0
    WARNING = 1
    DANGER  = 2

    # Network status encoding
    NET_GOOD   = 0
    NET_NORMAL = 1
    NET_POOR   = 2

    MAX_COOLDOWN  = 120.0   # phút — normalize ceiling
    MAX_CONSEC    = 20.0    # consecutive warning ceiling

    def __init__(self, cfg: dict = ENV):
        super().__init__()
        self.cfg = cfg

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        self._step_count         = 0
        self._risk_level         = self.NORMAL
        self._severity           = 0.0
        self._network_status     = self.NET_GOOD
        self._cpu_usage          = 0.0
        self._ram_usage          = 0.0
        self._ai_cooldown_min    = 0.0   # phút từ lần gọi Cloud gần nhất
        self._consecutive_warn   = 0
        self._last_alert_risk    = self.NORMAL  # để detect duplicate alert
        self._state = np.zeros(7, dtype=np.float32)

    # ---------------------------------------------------------------- reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count       = 0
        self._risk_level       = self.NORMAL
        self._severity         = 0.0
        self._network_status   = self.NET_GOOD
        self._cpu_usage        = 0.3
        self._ram_usage        = 0.3
        self._ai_cooldown_min  = self.np_random.uniform(0, 60)
        self._consecutive_warn = 0
        self._last_alert_risk  = self.NORMAL
        self._state = self._build_state()
        return self._state.copy(), {}

    # ---------------------------------------------------------------- step
    def step(self, action: int):
        assert self.action_space.contains(action)

        risk     = self._risk_level
        severity = self._severity
        net      = self._network_status
        cooldown = self._ai_cooldown_min
        consec   = self._consecutive_warn
        cfg      = self.cfg

        is_danger    = risk == self.DANGER
        is_warning   = risk == self.WARNING
        is_normal    = risk == self.NORMAL
        net_ok       = net in [self.NET_GOOD, self.NET_NORMAL]
        just_called  = cooldown < cfg["min_cooldown_minutes"]
        need_escalate= consec >= cfg["warning_escalate_threshold"]

        reward = 0.0

        # ── P0: Autonomous Edge ───────────────────────────────────────
        if action == 0:
            if is_danger:
                reward += cfg["r_danger_missed"]
            elif is_normal:
                reward += cfg["r_autonomous_correct"]
            else:  # WARNING
                if consec >= 2:
                    # Warning kéo dài ≥2 bước mà vẫn P0 → phạt tăng dần
                    reward -= cfg["r_autonomous_correct"] * consec * 0.5
                else:
                    reward += 0.5  # Warning mới → chấp nhận được

        # ── P1: Predictive Collaboration ─────────────────────────────
        elif action == 1:
            if is_normal:
                reward += cfg["r_redundant_call"]
            elif is_warning and not just_called:
                # Thuong ti le voi muc do Warning, NHUNG GIOI HAN TRAN o
                # he so 1.2 (tuong duong consec=2) - tranh P1 tang thuong
                # vo han theo consec, lan at vai tro cua P2 khi Warning
                # THAT SU keo dai (sua sau khi phat hien P2=0% trong eval,
                # do cong thuc cu khong co tran nen P1 luon thang P2).
                reward += cfg["r_p1_warning_early"] * min(1 + consec * 0.1, 1.2)
            elif is_danger:
                reward += cfg["r_danger_missed"] * 0.3
            elif just_called:
                reward += cfg["r_duplicate_alert"]

        # ── P2: Decision Support ─────────────────────────────────────
        elif action == 2:
            if is_normal:
                reward += cfg["r_redundant_call"] * 1.5
            elif is_warning and need_escalate and not just_called:
                # Tang theo consec KHONG GIOI HAN (khac P1 da bi gioi han
                # tran o tren) - dam bao P2 vuot P1 khi Warning THAT SU
                # keo dai (consec lon), dung vai tro "phan tich sau khi
                # canh bao da dai dang", thay vi P1 mai thang do cong
                # thuc cu khong co tran.
                reward += cfg["r_p2_warning"] * (1 + consec * 0.1)
            elif is_danger and not just_called:
                reward += cfg["r_p2_warning"] * 0.8
            elif just_called:
                reward += cfg["r_duplicate_alert"]

        # ── P3: Emergency Collaboration ──────────────────────────────
        else:
            if is_danger and not just_called:
                reward += cfg["r_p3_correct"]
            elif is_danger and just_called:
                reward += cfg["r_p3_correct"] * 0.5
            elif is_warning:
                # P3 khi Warning → quá mức cần thiết
                reward += cfg["r_redundant_call"] * 3.0
            elif is_normal:
                reward += cfg["r_redundant_call"] * 2.0

        # ── Cập nhật cooldown ────────────────────────────────────────
        if action in [1, 2, 3]:
            self._ai_cooldown_min = 0.0   # reset cooldown
            self._last_alert_risk = risk
        else:
            # mỗi step = 10 phút thực tế
            self._ai_cooldown_min = min(
                self._ai_cooldown_min + 10.0,
                self.MAX_COOLDOWN
            )

        # ── Transition ───────────────────────────────────────────────
        self._sample_next_state()
        self._step_count += 1
        truncated  = self._step_count >= self.cfg["max_steps"]
        terminated = False

        info = {
            "action_name"  : self.ACTION_NAMES[action],
            "risk_level"   : ["NORMAL","WARNING","DANGER"][risk],
            "severity"     : severity,
            "net_status"   : ["GOOD","NORMAL","POOR"][net],
            "cooldown_min" : self._ai_cooldown_min,
            "consecutive"  : consec,
        }

        return self._state.copy(), float(reward), terminated, truncated, info

    # -------------------------------------------------------------- build
    def _build_state(self) -> np.ndarray:
        return np.array([
            self._risk_level    / 2.0,                          # [0,1]
            float(self._severity),                              # [0,1]
            self._network_status / 2.0,                        # [0,1]
            float(self._cpu_usage),                             # [0,1]
            float(self._ram_usage),                             # [0,1]
            min(self._ai_cooldown_min, self.MAX_COOLDOWN)
                / self.MAX_COOLDOWN,                            # [0,1]
            min(self._consecutive_warn, self.MAX_CONSEC)
                / self.MAX_CONSEC,                              # [0,1]
        ], dtype=np.float32)

    # --------------------------------------------------------- transition
    def _sample_next_state(self):
        """Synthetic state transition theo 3 scenario."""
        scenario = self.np_random.choice(
            [0, 1, 2], p=self.cfg["scenario_probs"]
        )
        rng = self.np_random

        if scenario == 0:      # bình thường (50%)
            self._risk_level = self.NORMAL
            self._severity   = rng.uniform(0.0, 0.3)
            self._network_status = self.NET_GOOD \
                if rng.random() > 0.2 else self.NET_NORMAL
            self._consecutive_warn = 0

        elif scenario == 1:    # warning (30%)
            self._risk_level = self.WARNING
            self._severity   = rng.uniform(0.3, 0.7)
            self._network_status = self.np_random.choice(
                [self.NET_GOOD, self.NET_NORMAL, self.NET_POOR],
                p=[0.4, 0.4, 0.2]
            )
            self._consecutive_warn = min(
                self._consecutive_warn + 1, int(self.MAX_CONSEC)
            )

        else:                  # danger (20%)
            self._risk_level = self.DANGER
            self._severity   = rng.uniform(0.7, 1.0)
            self._network_status = self.np_random.choice(
                [self.NET_GOOD, self.NET_NORMAL, self.NET_POOR],
                p=[0.5, 0.3, 0.2]
            )
            self._consecutive_warn = min(
                self._consecutive_warn + 1, int(self.MAX_CONSEC)
            )

        self._cpu_usage = float(rng.uniform(0.2, 0.8))
        self._ram_usage = float(rng.uniform(0.2, 0.7))
        self._state = self._build_state()