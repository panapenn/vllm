from collections import defaultdict
import time

class UserMonitor:
    def __init__(self):
        self.user_activity = defaultdict(list)  # uid -> list of timestamps
        self.attack_flags = {}  # uid -> True/False

    def record_request(self, uid: str):
        now = time.time()
        self.user_activity[uid].append(now)
        self.user_activity[uid] = [t for t in self.user_activity[uid] if now - t < 60]  # Keep only last 60s
        self.check_attack(uid)

    def check_attack(self, uid: str):
        # Example detection rule: > N requests in 60s
        N = 20
        if len(self.user_activity[uid]) > N:
            self.attack_flags[uid] = True
        else:
            self.attack_flags[uid] = False

    def is_attacker(self, uid: str) -> bool:
        return self.attack_flags.get(uid, False)
