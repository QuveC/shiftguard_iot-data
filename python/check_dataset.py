import argparse
import csv
import os
import statistics
import sys
from collections import Counter, defaultdict

from common import DATA_DIR, ENV_FEATURES, FEATURES, LABELS, WINDOW_S

MIN_ROWS = 150
MIN_PER_CLASS = 50
MAX_IMBALANCE = 1.5
MIN_SUBJECTS = 3
LEAK_RHO = 0.3
SHOW_ROWS = 10


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load(path):
    if not os.path.isfile(path):
        sys.exit(f"File tidak ditemukan: {path}")
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        missing = [c for c in ("subject", "label") if c not in fields]
        if missing:
            sys.exit(f"Kolom wajib hilang di {path}: {', '.join(missing)}")
        return list(reader), fields


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return result


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var if var else None


class Check:
    def __init__(self, rows, fields):
        self.rows = rows
        self.fields = fields
        self.has_session = "session_id" in fields
        self.features = [f for f in FEATURES if f in fields]
        self.lines = []
        self.warnings = []

    def out(self, text=""):
        self.lines.append(text)

    def warn(self, text):
        self.warnings.append(text)
        self.out(f"  ! {text}")

    def value(self, row, column):
        return to_float(row.get(column))

    def valid_rows(self):
        return [r for r in self.rows if r["label"] in LABELS]

    def run(self):
        self.counts()
        self.table()
        self.integrity()
        self.balance()
        self.label_quality()
        self.leakage()
        return self

    def counts(self):
        class_counts = Counter(r["label"] for r in self.rows)
        self.out(f"Total baris: {len(self.rows)}")
        self.out("\nPer kelas:")
        for label in sorted(set(LABELS) | set(class_counts)):
            self.out(f"  {label} {LABELS.get(label, ('TIDAK DIKENAL',))[0]:<14}{class_counts.get(label, 0)}")
        if not self.has_session:
            self.out("\n  ! Tidak ada kolom session_id (format v1): cek per sesi dilewati.")

    def group_key(self, row):
        return (row["subject"], row["session_id"]) if self.has_session else (row["subject"],)

    def table(self):
        title = "subject x session_id x label" if self.has_session else "subject x label"
        self.out(f"\nTabel {title}:")
        groups = defaultdict(Counter)
        for row in self.rows:
            groups[self.group_key(row)][row["label"]] += 1
        head = ("subject", "session_id")[: len(next(iter(groups), ("",)))]
        self.out("  " + "".join(f"{h:<14}" for h in head) + "".join(f"{LABELS[k][0]:>8}" for k in LABELS) + f"{'total':>8}")
        for key in sorted(groups):
            counter = groups[key]
            self.out("  " + "".join(f"{k:<14}" for k in key) + "".join(f"{counter.get(k, 0):>8}" for k in LABELS) + f"{sum(counter.values()):>8}")

    def integrity(self):
        empty = Counter()
        bad_rows = []
        for line, row in enumerate(self.rows, start=2):
            problems = []
            if row["label"] not in LABELS:
                problems.append(f"label '{row['label']}'")
            for column in self.features:
                if row.get(column) in ("", None):
                    empty[column] += 1
                    problems.append(f"{column} kosong")
                elif to_float(row[column]) is None:
                    problems.append(f"{column}='{row[column]}' bukan angka")
            if problems:
                bad_rows.append((line, problems))
        self.out(f"\nBaris kosong/rusak: {len(bad_rows)}")
        for column, n in sorted(empty.items()):
            self.out(f"  {column:<18}{n} kosong")
        for line, problems in bad_rows[:SHOW_ROWS]:
            self.out(f"  baris {line}: {', '.join(problems)}")
        if len(bad_rows) > SHOW_ROWS:
            self.out(f"  ... dan {len(bad_rows) - SHOW_ROWS} baris lain")
        env_only = all(p.split()[0] in ENV_FEATURES and p.endswith("kosong") for _, ps in bad_rows for p in ps)
        if bad_rows and env_only:
            self.out("  (hanya temp/hum/ldr kosong: rekaman tanpa Serial atau DHT_FAIL)")

    def balance(self):
        self.out("\nJumlah dan keseimbangan:")
        before = len(self.warnings)
        class_counts = Counter(r["label"] for r in self.valid_rows())
        total = sum(class_counts.values())
        if total < MIN_ROWS:
            self.warn(f"Total baris valid {total} < {MIN_ROWS} (syarat minimum SIC).")
        for label in LABELS:
            if class_counts.get(label, 0) < MIN_PER_CLASS:
                self.warn(f"Kelas {label} {LABELS[label][0]} hanya {class_counts.get(label, 0)} baris (< {MIN_PER_CLASS}).")
        present = [class_counts.get(label, 0) for label in LABELS]
        if min(present) == 0:
            self.warn("Ada kelas tanpa data, rasio keseimbangan tidak bisa dihitung.")
        elif max(present) / min(present) > MAX_IMBALANCE:
            self.warn(f"Kelas tidak seimbang: terbesar/terkecil = {max(present) / min(present):.2f} (> {MAX_IMBALANCE}).")
        if self.has_session:
            sessions = defaultdict(set)
            for row in self.valid_rows():
                sessions[row["session_id"]].add(row["label"])
            for session, labels in sorted(sessions.items()):
                if labels != set(LABELS):
                    missing = ", ".join(LABELS[k][0] for k in LABELS if k not in labels)
                    self.warn(f"Sesi {session} tidak punya kelas: {missing}.")
        subjects = {r["subject"] for r in self.rows}
        if len(subjects) < MIN_SUBJECTS:
            self.warn(f"Hanya {len(subjects)} subjek (< {MIN_SUBJECTS}).")
        if len(self.warnings) == before:
            self.out("  OK")

    def count_rows(self, predicate):
        hits = []
        for line, row in enumerate(self.rows, start=2):
            values = {c: self.value(row, c) for c in ("perclos", "longest_closure_s")}
            if None not in values.values() and predicate(row["label"], **values):
                hits.append(line)
        return hits

    def label_quality(self):
        self.out("\nKualitas label:")
        if not {"perclos", "longest_closure_s"} <= set(self.fields):
            self.out("  kolom perclos/longest_closure_s tidak ada, dilewati")
            return
        checks = [
            ("SAFE dengan perclos > 0.5 atau longest_closure_s > 1.5",
             lambda l, perclos, longest_closure_s: l == "0" and (perclos > 0.5 or longest_closure_s > 1.5)),
            ("LELAH dengan longest_closure_s > 1.5",
             lambda l, perclos, longest_closure_s: l == "1" and longest_closure_s > 1.5),
            ("perclos 0 tapi longest_closure_s > 0",
             lambda l, perclos, longest_closure_s: perclos == 0 and longest_closure_s > 0),
            (f"longest_closure_s > {WINDOW_S} (melebihi panjang jendela)",
             lambda l, perclos, longest_closure_s: longest_closure_s > WINDOW_S),
        ]
        for title, predicate in checks:
            hits = self.count_rows(predicate)
            sample = f" (baris {', '.join(map(str, hits[:SHOW_ROWS]))}{', ...' if len(hits) > SHOW_ROWS else ''})" if hits else ""
            self.out(f"  {title}: {len(hits)}{sample}")
            if hits:
                self.warnings.append(f"{len(hits)} baris {title}.")

    def leakage(self):
        self.out(f"\nCek kebocoran (Spearman terhadap label, peringatan jika |rho| > {LEAK_RHO}):")
        for column in ENV_FEATURES:
            pairs = [(self.value(r, column), int(r["label"])) for r in self.valid_rows()]
            pairs = [(v, l) for v, l in pairs if v is not None]
            rho = spearman([v for v, _ in pairs], [l for _, l in pairs])
            self.report_rho(column, rho, len(pairs), "nilai sensor ini bisa mengikuti urutan/kondisi rekam per kelas, bukan kantuk")
        time_column = "session_s" if "session_s" in self.fields else "window_id"
        scope = "sesi" if self.has_session else "subjek (v1 tanpa sesi)"
        self.out(f"\n  Label vs urutan waktu ({time_column}) di dalam tiap {scope}:")
        groups = defaultdict(list)
        for row in self.valid_rows():
            t = self.value(row, time_column)
            if t is not None:
                groups[row["session_id"] if self.has_session else row["subject"]].append((t, int(row["label"])))
        for name, pairs in sorted(groups.items()):
            rho = spearman([t for t, _ in pairs], [l for _, l in pairs])
            self.report_rho(f"{scope.split()[0]} {name}", rho, len(pairs), "label mengikuti urutan rekam, sehingga waktu dan sensor yang berubah pelan ikut terkorelasi dengan label; acak urutan kelas di sesi berikutnya")

    def report_rho(self, name, rho, n, reason):
        if rho is None:
            self.out(f"    {name:<22}tidak bisa dihitung (n={n} atau nilai konstan)")
            return
        flag = abs(rho) > LEAK_RHO
        self.out(f"    {name:<22}rho = {rho:+.2f}  (n={n}){'  <-- KEBOCORAN?' if flag else ''}")
        if flag:
            self.warnings.append(f"Kebocoran {name}: |rho| = {abs(rho):.2f} > {LEAK_RHO}; {reason}.")

    def summary(self):
        result = []
        for label in sorted({r["label"] for r in self.valid_rows()}):
            group = [r for r in self.valid_rows() if r["label"] == label]
            line = {"label": label, "kelas": LABELS[label][0], "n": len(group)}
            for feature in self.features:
                values = [v for v in (self.value(r, feature) for r in group) if v is not None]
                line[feature] = round(statistics.fmean(values), 4) if values else ""
            result.append(line)
        return result

    def text(self, path):
        lines = [f"Dataset: {path}", *self.lines, "", f"RINGKASAN PERINGATAN ({len(self.warnings)}):"]
        lines += [f"  - {w}" for w in self.warnings] or ["  tidak ada"]
        return "\n".join(lines)


def save_summary(check, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["label", "kelas", "n"] + check.features)
        writer.writeheader()
        writer.writerows(check.summary())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cek kelengkapan, kualitas label, dan kebocoran dataset ShiftGuard.")
    parser.add_argument("--data", default=os.path.join(DATA_DIR, "dataset_v2.csv"))
    parser.add_argument("--summary", default=os.path.join(DATA_DIR, "dataset_summary.csv"))
    parser.add_argument("--report", default=os.path.join(DATA_DIR, "dataset_check.txt"))
    args = parser.parse_args(argv)
    rows, fields = load(args.data)
    check = Check(rows, fields).run()
    text = check.text(args.data)
    print(text)
    with open(args.report, "w", encoding="utf-8") as file:
        file.write(text + "\n")
    if rows:
        save_summary(check, args.summary)
    print(f"\nRingkasan per kelas: {args.summary}\nLaporan lengkap: {args.report}")
    return check


if __name__ == "__main__":
    main()
