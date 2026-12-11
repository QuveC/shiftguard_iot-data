import json
import re
from datetime import datetime
from pathlib import Path

NAME = re.compile(r"^[\w-]{1,32}$")

CONSENT = (
    "ShiftGuard menyimpan angka hasil olahan kamera (bukaan mata, PERCLOS, bukaan mulut, posisi kepala), "
    "probabilitas dan status dari model, suhu, kelembapan, cahaya, waktu, dan nama Anda. "
    "Video dan foto wajah tidak pernah disimpan, hanya diproses di memori lalu dibuang. "
    "Data disimpan di laptop ini saja untuk riwayat, laporan sesi, dan pola kantuk pribadi Anda. "
    "Asisten LLM hanya menerima ringkasan angka, dan hanya jika Anda memakainya. "
    "Anda bisa mengekspor atau menghapus data kapan saja di halaman Pengaturan."
)


def valid_name(user):
    return bool(NAME.match(user or ""))


class Profiles:
    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, user):
        if not valid_name(user):
            raise ValueError("Nama hanya boleh huruf, angka, garis bawah, atau tanda minus (maksimal 32 karakter).")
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
            raise ValueError(f"Profil {user} belum punya baseline EAR dan pitch")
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
