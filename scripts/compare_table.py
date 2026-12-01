#!/usr/bin/env python3
"""Markdown comparison table from results/baselines (PPL json files + llama-bench json).

bpw = file size in bits / parameter count of the *dense* model the file was made from
(incl. embeddings and lm_head, tied embeddings counted once), the same definition as
scripts/gguf_size_report.py. The count is read from <family>-bf16.gguf (sum of tensor elements);
LittleBit files use the dense Qwen3-8B count.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def family(name: str) -> str:
    if name.startswith("littlebit-qwen3-8b"):
        return "qwen3-8b"
    return name.rsplit("-", 1)[0]


def dense_params(gguf_dir: Path, fam: str, cache: dict) -> int:
    if fam not in cache:
        import sys
        sys.path.insert(0, str(ROOT.parent / "llama.cpp" / "gguf-py"))
        import gguf
        r = gguf.GGUFReader(str(gguf_dir / f"{fam}-bf16.gguf"))
        cache[fam] = sum(int(t.n_elements) for t in r.tensors)
    return cache[fam]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results/baselines"))
    ap.add_argument("--gguf-dir", default=str(ROOT.parent / "gguf"))
    ap.add_argument("--init-results", default=str(ROOT / "results/llamacpp"))
    args = ap.parse_args()
    res = Path(args.results)

    bench = {}
    for bf in sorted(res.glob("llama-bench_hip*.json")):
        for row in json.loads(bf.read_text()):
            name = Path(row["model_filename"]).stem
            key = "pp" if row["n_prompt"] > 0 else "tg"
            bench.setdefault(name, {})[key] = (row["avg_ts"], row["stddev_ts"])

    pcache: dict = {}
    rows = []
    for f in sorted(res.glob("ppl_wikitext2_s2048_*.json")):
        r = json.loads(f.read_text())
        name = f.stem.removeprefix("ppl_wikitext2_s2048_")
        size = (Path(args.gguf_dir) / f"{name}.gguf").stat().st_size
        done = r["n_chunks_done"] == r["n_chunks_total"]
        b = bench.get(name, {})
        n_par = dense_params(Path(args.gguf_dir), family(name), pcache)
        part = "" if done else f" ({r['n_chunks_done']}/{r['n_chunks_total']} Fenster)"
        ppl_s = f"{r['ppl']:.4g}" if r["ppl"] > 1e4 else f"{r['ppl']:.2f}"
        tg = b.get("tg")
        rows.append((size, name, n_par, ppl_s + part, b.get("pp"), f"{tg[0]:.1f}" if tg else "–"))

    # Untrained LittleBit inits (Phase 5): size and speed only, never PPL. Sizes and dense parameter
    # counts come from gguf_size_report.py, speeds from the Phase 5 llama-bench runs (fusion at the
    # default = fused on AMD, and GGML_CUDA_LB_FUSION=0), where the same-size baselines ran too.
    init_bench: dict = {}
    for mode in ("default", "0"):
        for bf in sorted(Path(args.init_results).glob(f"llama-bench_hip_phase5-*_fusion-{mode}.json")):
            for row in json.loads(bf.read_text()):
                name = Path(row["model_filename"]).stem
                key = "pp" if row["n_prompt"] > 0 else "tg"
                init_bench.setdefault(name, {})[(key, mode)] = (row["avg_ts"], row["stddev_ts"])
    for f in sorted(Path(args.init_results).glob("size_*-init-*.json")):
        s = json.loads(f.read_text())
        name = Path(s["file"]).stem
        b = init_bench.get(name, {})
        size = round(s["file_MiB"] * 2**20)
        tg_f, tg_u = b.get(("tg", "default")), b.get(("tg", "0"))
        tg_s = (f"{tg_f[0]:.1f} fusioniert / {tg_u[0]:.1f} ungefusioniert" if tg_f and tg_u
                else f"{tg_f[0]:.1f}" if tg_f else "–")
        rows.append((size, name, s["dense_params"], "n/a (untrainiertes Init: nur Größe/Geschwindigkeit)",
                     b.get(("pp", "default")), tg_s))

    print("| Modell | Parameter | Größe (MiB) | bpw (ganze Datei) | PPL WikiText-2 | pp512 t/s | tg128 t/s |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    fmt = lambda v: f"{v[0]:.0f} ± {v[1]:.0f}" if v else "–"  # noqa: E731
    for size, name, n_par, ppl_s, pp, tg_s in sorted(rows):
        print(f"| {name} | {n_par / 1e9:.2f} B | {size / 2**20:.0f} | {size * 8 / n_par:.2f} | {ppl_s} | "
              f"{fmt(pp)} | {tg_s} |")
    print()
    print("Zeilen `*-init-*`: untrainierte LittleBit-Inits (Phase 5), nur Größe und Geschwindigkeit, keine PPL. "
          "Ihre Geschwindigkeit stammt aus `results/llamacpp/llama-bench_hip_phase5-*.json` (eigener Lauf mit "
          "den Baselines gleicher Größe, pp512 mit Fusion im Standard); die übrigen Zeilen aus "
          "`results/baselines/llama-bench_hip*.json`. Läufe aus verschiedenen Sitzungen sind nur grob vergleichbar.")


if __name__ == "__main__":
    main()
