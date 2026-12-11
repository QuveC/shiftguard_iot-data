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
        sys.exit(f"File not found: {path}")
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        missing = [c for c in ("subject", "label") if c not in fields]
        if missing:
            sys.exit(f"Required columns missing in {path}: {', '.join(missing)}")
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
        self.out(f"Total rows: {len(self.rows)}")
        self.out("\nPer class:")
        for label in sorted(set(LABELS) | set(class_counts)):
            self.out(f"  {label} {LABELS.get(label, ('UNKNOWN',))[0]:<14}{class_counts.get(label, 0)}")
        if not self.has_session:
            self.out("\n  ! No session_id column (v1 format): per-session checks skipped.")

    def group_key(self, row):
        return (row["subject"], row["session_id"]) if self.has_session else (row["subject"],)

    def table(self):
        title = "subject x session_id x label" if self.has_session else "subject x label"
        self.out(f"\nTable {title}:")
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
                    problems.append(f"{column} empty")
                elif to_float(row[column]) is None:
                    problems.append(f"{column}='{row[column]}' is not a number")
            if problems:
                bad_rows.append((line, problems))
        self.out(f"\nEmpty/broken rows: {len(bad_rows)}")
        for column, n in sorted(empty.items()):
            self.out(f"  {column:<18}{n} empty")
        for line, problems in bad_rows[:SHOW_ROWS]:
            self.out(f"  line {line}: {', '.join(problems)}")
        if len(bad_rows) > SHOW_ROWS:
            self.out(f"  ... and {len(bad_rows) - SHOW_ROWS} more rows")
        env_only = all(p.split()[0] in ENV_FEATURES and p.endswith("empty") for _, ps in bad_rows for p in ps)
        if bad_rows and env_only:
            self.out("  (only temp/hum/ldr empty: recording without Serial or DHT_FAIL)")

    def balance(self):
        self.out("\nCounts and balance:")
        before = len(self.warnings)
        class_counts = Counter(r["label"] for r in self.valid_rows())
        total = sum(class_counts.values())
        if total < MIN_ROWS:
            self.warn(f"Total valid rows {total} < {MIN_ROWS} (SIC minimum requirement).")
        for label in LABELS:
            if class_counts.get(label, 0) < MIN_PER_CLASS:
                self.warn(f"Class {label} {LABELS[label][0]} has only {class_counts.get(label, 0)} rows (< {MIN_PER_CLASS}).")
        present = [class_counts.get(label, 0) for label in LABELS]
        if min(present) == 0:
            self.warn("A class has no data; the balance ratio cannot be computed.")
        elif max(present) / min(present) > MAX_IMBALANCE:
            self.warn(f"Imbalanced classes: largest/smallest = {max(present) / min(present):.2f} (> {MAX_IMBALANCE}).")
        if self.has_session:
            sessions = defaultdict(set)
            for row in self.valid_rows():
                sessions[row["session_id"]].add(row["label"])
            for session, labels in sorted(sessions.items()):
                if labels != set(LABELS):
                    missing = ", ".join(LABELS[k][0] for k in LABELS if k not in labels)
                    self.warn(f"Session {session} is missing classes: {missing}.")
        subjects = {r["subject"] for r in self.rows}
        if len(subjects) < MIN_SUBJECTS:
            self.warn(f"Only {len(subjects)} subjects (< {MIN_SUBJECTS}).")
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
        self.out("\nLabel quality:")
        if not {"perclos", "longest_closure_s"} <= set(self.fields):
            self.out("  perclos/longest_closure_s columns missing, skipped")
            return
        checks = [
            ("SAFE with perclos > 0.5 or longest_closure_s > 1.5",
             lambda l, perclos, longest_closure_s: l == "0" and (perclos > 0.5 or longest_closure_s > 1.5)),
            ("DROWSY with longest_closure_s > 1.5",
             lambda l, perclos, longest_closure_s: l == "1" and longest_closure_s > 1.5),
            ("perclos 0 but longest_closure_s > 0",
             lambda l, perclos, longest_closure_s: perclos == 0 and longest_closure_s > 0),
            (f"longest_closure_s > {WINDOW_S} (exceeds the window length)",
             lambda l, perclos, longest_closure_s: longest_closure_s > WINDOW_S),
        ]
        for title, predicate in checks:
            hits = self.count_rows(predicate)
            sample = f" (rows {', '.join(map(str, hits[:SHOW_ROWS]))}{', ...' if len(hits) > SHOW_ROWS else ''})" if hits else ""
            self.out(f"  {title}: {len(hits)}{sample}")
            if hits:
                self.warnings.append(f"{len(hits)} rows: {title}.")

    def leakage(self):
        self.out(f"\nLeakage check (Spearman against the label, warn if |rho| > {LEAK_RHO}):")
        for column in ENV_FEATURES:
            pairs = [(self.value(r, column), int(r["label"])) for r in self.valid_rows()]
            pairs = [(v, l) for v, l in pairs if v is not None]
            rho = spearman([v for v, _ in pairs], [l for _, l in pairs])
            self.report_rho(column, rho, len(pairs), "this sensor value may follow the recording order/conditions per class, not drowsiness")
        time_column = "session_s" if "session_s" in self.fields else "window_id"
        scope = "session" if self.has_session else "subject (v1 without session)"
        self.out(f"\n  Label vs time order ({time_column}) within each {scope}:")
        groups = defaultdict(list)
        for row in self.valid_rows():
            t = self.value(row, time_column)
            if t is not None:
                groups[row["session_id"] if self.has_session else row["subject"]].append((t, int(row["label"])))
        for name, pairs in sorted(groups.items()):
            rho = spearman([t for t, _ in pairs], [l for _, l in pairs])
            self.report_rho(f"{scope.split()[0]} {name}", rho, len(pairs), "the label follows the recording order, so time and slowly changing sensors also correlate with the label; shuffle the class order in future sessions")

    def report_rho(self, name, rho, n, reason):
        if rho is None:
            self.out(f"    {name:<22}cannot be computed (n={n} or constant value)")
            return
        flag = abs(rho) > LEAK_RHO
        self.out(f"    {name:<22}rho = {rho:+.2f}  (n={n}){'  <-- LEAKAGE?' if flag else ''}")
        if flag:
            self.warnings.append(f"Leakage {name}: |rho| = {abs(rho):.2f} > {LEAK_RHO}; {reason}.")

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
        lines = [f"Dataset: {path}", *self.lines, "", f"WARNING SUMMARY ({len(self.warnings)}):"]
        lines += [f"  - {w}" for w in self.warnings] or ["  none"]
        return "\n".join(lines)


def save_summary(check, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["label", "kelas", "n"] + check.features)
        writer.writeheader()
        writer.writerows(check.summary())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check completeness, label quality, and leakage of the ShiftGuard dataset.")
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
    print(f"\nSummary per class: {args.summary}\nFull report: {args.report}")
    return check


if __name__ == "__main__":
    main()
