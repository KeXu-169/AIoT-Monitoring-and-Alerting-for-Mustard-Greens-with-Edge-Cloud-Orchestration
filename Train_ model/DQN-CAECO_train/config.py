# config.py
ENV = dict(
    max_steps = 500,

    # Action cooldown — tránh gọi Cloud liên tục
    min_cooldown_minutes = 10.0,   # tối thiểu phút giữa 2 lần gọi Cloud

    # Reward weights
    r_danger_missed      = -100.0, # bỏ sót Danger
    r_forecast_correct   =  35.0,  # gọi Cloud đúng lúc
    r_p3_correct       =   50.0,   # thưởng P3 khi Danger
    r_p2_warning       = 45.0,   # thưởng P2 khi Warning kéo dài
    r_p1_warning_early = 40.0,   # thưởng P1 khi Warning mới
    r_redundant_call     = -20.0,  # gọi Cloud dư thừa
    r_duplicate_alert    =  -20.0,  # cảnh báo lặp
    r_autonomous_correct =   5.0,  # P0 đúng khi bình thường

    # Network thresholds
    net_good_latency  = 50,    # ms
    net_poor_latency  = 150,   # ms
    net_good_pkt_loss = 1.0,   # %
    net_poor_pkt_loss = 5.0,   # %

    # Consecutive warning để trigger escalation
    warning_escalate_threshold = 2,   # ≥2 Warning liên tiếp → nên P2+

    # Scenario probs
    scenario_probs = [0.50, 0.30, 0.20],  # normal/warning/danger
)