from collections import defaultdict

class UserMonitor:
    def __init__(self):
        self.user_prompts = defaultdict(list)  # uid -> list of prompts
        self.attack_flags = {}  # uid -> True/False

    def record_request(self, uid: str, prompt: str):
        self.user_prompts[uid].append(prompt)
        self.check_attack(uid)

    def check_attack(self, uid: str):
        # Flag if the user sends the same prompt (by text) twice
        prompts = self.user_prompts[uid]
        print(prompts)
        seen = set()
        for p in prompts:
            prompt_str = str(p) if not isinstance(p, str) else p
            if prompt_str in seen:
                self.attack_flags[uid] = True
                return
            seen.add(prompt_str)
        self.attack_flags[uid] = False

    def is_attacker(self, uid: str) -> bool:
        return self.attack_flags.get(uid, False)
