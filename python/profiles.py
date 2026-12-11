import json
import re
from datetime import datetime
from pathlib import Path

NAME = re.compile(r"^[\w-]{1,32}$")

CONSENT = (
    "ShiftGuard stores numbers computed from the camera (eye openness, PERCLOS, mouth openness, head position), "
    "the model's probabilities and states, temperature, humidity, light, time, and your name. "
    "Face video and photos are never stored; they are only processed in memory and then discarded. "
    "Data is stored only on this laptop, for your history, session reports, and personal drowsiness pattern. "
    "The LLM assistant only receives number summaries, and only if you use it. "
    "You can export or delete your data at any time on the Settings page."
)


def valid_name(user):
    return bool(NAME.match(user or ""))


class Profiles:
    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, user):
        if not valid_name(user):
            raise ValueError("The name may only contain letters, numbers, underscores, or hyphens (maximum 32 characters).")
        return self.directory / f"{user}.json"

    def exists(self, user):
        return valid_name(user) and self.path(user).is_file()

    def load(self, user):
        if not self.exists(user):
            return None
        with open(self.path(user), encoding="utf-8") as file:
            return json.load(file)

    def save(self, user, profile):
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.path(user), "w", encoding="utf-8") as file:
            json.dump(profile, file, indent=2, ensure_ascii=False)
        return profile

    def create(self, user, simulated=False):
        stamp = datetime.now().isoformat(timespec="seconds")
        profile = {"user": user, "created_at": stamp, "consent_at": stamp, "simulated": simulated, "baseline": None}
        return self.save(user, profile)

    def set_baseline(self, user, ear, pitch):
        profile = self.load(user) or self.create(user)
        profile["baseline"] = {"ear": ear, "pitch": pitch, "calibrated_at": datetime.now().isoformat(timespec="seconds")}
        return self.save(user, profile)

    def set_dkal(self, user, dkal):
        profile = self.load(user) or self.create(user)
        if not profile.get("baseline"):
            raise ValueError(f"Profile {user} has no EAR and pitch baseline yet")
        profile["baseline"]["dkal"] = {key: float(value) for key, value in dkal.items()}
        profile["baseline"]["dkal_at"] = datetime.now().isoformat(timespec="seconds")
        return self.save(user, profile)

    def names(self):
        if not self.directory.is_dir():
            return []
        return sorted(path.stem for path in self.directory.glob("*.json"))

    def delete(self, user):
        if self.exists(user):
            self.path(user).unlink()
            return True
        return False
