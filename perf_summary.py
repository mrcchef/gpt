"""Summarize the training-loop output in a notebook: average ms/step and tok/s.

Usage: python perf_summary.py play.ipynb [--skip N]
Reads the printed lines `step: i -> loss: L dt: Xms, toks/sec: Y` from the
notebook's saved outputs. The first N steps (default 10) are skipped because
they include CUDA warmup and, with torch.compile, compilation time.
"""
import json, re, sys, statistics

# Old format: step: i -> loss: L dt: Xms, toks/sec: Y
# New format: step    i | loss L | lr R | norm N | dt Xms | tok/sec Y
OLD = re.compile(r"step: (\d+) -> loss: ([\d.]+) dt: ([\d.]+)ms, toks/sec: ([\d.]+)")
NEW = re.compile(r"step\s+(\d+) \| loss ([\d.]+) \| lr ([\d.e+-]+) \| norm ([\d.]+) \| dt ([\d.]+)ms \| tok/sec ([\d.]+)")

def parse(text):
    """Return rows of (step, loss, ms, tok/s, norm or None)."""
    rows = [(float(a), float(b), float(c), float(d), None) for a, b, c, d in OLD.findall(text)]
    rows += [(float(a), float(b), float(e), float(f), float(n)) for a, b, _, n, e, f in NEW.findall(text)]
    return rows

def main():
    path = sys.argv[1]
    skip = int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 10
    nb = json.load(open(path))
    for idx, cell in enumerate(nb["cells"]):
        text = "".join("".join(o.get("text", "")) for o in cell.get("outputs", []))
        rows = parse(text)
        if not rows:
            continue
        steady = [r for r in rows if r[0] >= skip]
        ms = [r[2] for r in steady]
        tps = [r[3] for r in steady]
        print(f"cell {idx}: {len(rows)} steps, averaging steps {skip}..{int(rows[-1][0])}")
        print(f"  first step : {rows[0][2]:.0f} ms")
        print(f"  ms/step    : mean {statistics.mean(ms):.1f}, median {statistics.median(ms):.1f}")
        print(f"  tok/s      : mean {statistics.mean(tps):,.0f}, median {statistics.median(tps):,.0f}")
        print(f"  final loss : {rows[-1][1]:.4f}")
        norms = [r[4] for r in rows if r[4] is not None]
        if norms:
            print(f"  grad norm  : first {norms[0]:.2f}, max {max(norms):.2f}, last {norms[-1]:.2f}, "
                  f"steps clipped (>1.0) {sum(n > 1.0 for n in norms)}/{len(norms)}")

if __name__ == "__main__":
    main()
