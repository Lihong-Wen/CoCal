"""End-to-end smoke test on generated TOY data (no real EHR needed, ~seconds on CPU).

Verifies that (1) the evaluation pipeline runs under the patient-disjoint protocol and
(2) it REFUSES to run without --patient_counts (no silent cal=test fallback).

    python smoke_test.py
"""
import os, sys, json, pickle, random, tempfile, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(0)
ORDER = ["diag", "med", "lab"]
VSZ = {"diag": 15, "med": 15, "lab": 15}


def rec():
    return {m: sorted(set(rng.randrange(VSZ[m]) for _ in range(rng.randint(2, 6)))) for m in ORDER}


def recs(n):
    return [rec() for _ in range(n)]


def main():
    root = tempfile.mkdtemp(prefix="cocal_smoke_")
    d = {"order": ORDER, "vocab_sizes": VSZ,
         "real": recs(200), "real_train": recs(400), "synth": recs(300), "meta": {"toy": True}}
    rec_path = os.path.join(root, "toy_records.pkl")
    pickle.dump(d, open(rec_path, "wb"))
    # per-patient record counts (1-3 records/patient) summing to len(real)
    counts, tot = [], 0
    while tot < len(d["real"]):
        c = min(rng.randint(1, 3), len(d["real"]) - tot); counts.append(c); tot += c
    counts_path = os.path.join(root, "toy_counts.json")
    json.dump(counts, open(counts_path, "w"))
    env = dict(os.environ, COCAL_ROOT=root)

    # (1) patient-disjoint protocol runs end-to-end
    r = subprocess.run([sys.executable, os.path.join(HERE, "standard_metrics.py"),
                        "--rec", rec_path, "--name", "TOY", "--select", "60",
                        "--patient_counts", counts_path],
                       env=env, capture_output=True, text=True)
    print(r.stdout[-1200:])
    assert r.returncode == 0, "standard_metrics failed:\n" + r.stderr[-2000:]
    assert "cal!=test" in r.stdout, "cal!=test split did not run"
    out = json.load(open(rec_path.replace(".pkl", "_stdmetrics.json")))
    assert "rows" in out and "Ours dist-match" in out["rows"], "unexpected output schema"
    print("PASS 1: patient-disjoint protocol ran end-to-end on toy data.")

    # (2) missing --patient_counts is refused (no silent cal=test)
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "standard_metrics.py"),
                         "--rec", rec_path, "--name", "TOY2", "--select", "60"],
                        env=env, capture_output=True, text=True)
    assert r2.returncode != 0 and "patient_counts is required" in (r2.stderr + r2.stdout), \
        "missing --patient_counts was NOT refused!"
    print("PASS 2: missing --patient_counts is correctly refused (no cal=test fallback).")
    print("\nSMOKE TEST OK")


if __name__ == "__main__":
    main()
