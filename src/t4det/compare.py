"""Compare the row 0 hashes of two runs, for example from two Colab sessions.

Usage: t4det-compare first.json second.json
"""
import json
import sys

ENV_KEYS = ("gpu_name", "compute_capability", "driver", "torch", "torch_cuda", "triton")


def _key(rec: dict) -> tuple:
    return (rec["kernel"], rec["dtype"], rec["K"], rec["N"])


def compare_runs(a: dict, b: dict) -> dict:
    """Match invariance records by kernel, dtype and shape and compare their hashes."""
    recs_a = {_key(r): r for r in a.get("invariance", []) if r.get("status") == "ok"}
    recs_b = {_key(r): r for r in b.get("invariance", []) if r.get("status") == "ok"}

    same, different = [], []
    for key in sorted(recs_a.keys() & recs_b.keys()):
        ha, hb = recs_a[key]["row0_hashes"], recs_b[key]["row0_hashes"]
        sizes = sorted(ha.keys() & hb.keys(), key=int)
        bad = [m for m in sizes if ha[m] != hb[m]]
        (different if bad else same).append({"case": list(key), "batch_sizes_differing": bad})

    env_a, env_b = a.get("env", {}), b.get("env", {})
    return {
        "same": same,
        "different": different,
        "only_in_first": [list(k) for k in sorted(recs_a.keys() - recs_b.keys())],
        "only_in_second": [list(k) for k in sorted(recs_b.keys() - recs_a.keys())],
        "env_changes": {k: [env_a.get(k), env_b.get(k)] for k in ENV_KEYS if env_a.get(k) != env_b.get(k)},
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__.strip())
        return 2
    with open(argv[0]) as f:
        a = json.load(f)
    with open(argv[1]) as f:
        b = json.load(f)
    result = compare_runs(a, b)

    for k, (va, vb) in result["env_changes"].items():
        print(f"env {k}: {va} -> {vb}")
    print(f"{len(result['same'])} cases match bit for bit, {len(result['different'])} differ")
    for d in result["different"]:
        kernel, dtype, K, N = d["case"]
        print(f"  differs: {kernel} {dtype} K={K} N={N} at batch sizes {', '.join(d['batch_sizes_differing'])}")
    for name in ("only_in_first", "only_in_second"):
        if result[name]:
            print(f"{name.replace('_', ' ')}: {len(result[name])} cases")
    return 1 if result["different"] else 0


if __name__ == "__main__":
    sys.exit(main())
