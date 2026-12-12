"""Export one completed OxfordPets run as a shareable results file."""

import argparse
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


REPO_DIR = Path(__file__).resolve().parents[1]
SUMMARY_PATH = "logs/CoOp_LOREAL/oxford_pets/res*/seed*/lr_base_new_summary.txt"
EVAL_LOGS = (
    ("CoOp LR base", "baseline_lr_base_stage2.log"),
    ("CoOp LR new", "baseline_lr_new_eval.log"),
    ("LOREAL LR base", "loreal_lr_base_stage3.log"),
    ("LOREAL LR new", "loreal_lr_new_stage4.log"),
)
RESULT_PATTERN = re.compile(
    r"total: ([\d,]+) \* correct: ([\d,]+) \* accuracy: [\d.]+%"
    r" \* error: [\d.]+% \* macro_f1: ([\d.]+)%"
)


def read_results(log_dir):
    results = []
    for label, name in EVAL_LOGS:
        log = log_dir / name
        if not log.is_file():
            return []
        matches = RESULT_PATTERN.findall(log.read_text(encoding="utf-8", errors="replace"))
        if not matches:
            return []
        total_text, correct_text, f1 = matches[-1]
        total = int(total_text.replace(",", ""))
        correct = int(correct_text.replace(",", ""))
        if not 0 <= correct <= total or total == 0:
            return []
        results.append((label, correct, total, f1))
    return results


def write_report(destination, header, results, run_dir, log_dir):
    lines = [header.rstrip(), "", "Low-resolution results"]
    accuracies = []
    for label, correct, total, f1 in results:
        accuracy = 100 * correct / total
        accuracies.append(accuracy)
        lines.append(
            f"{label:<18} accuracy={accuracy:.2f}%   "
            f"macro_f1={f1}%   correct={correct:,}/{total:,}"
        )
    lines.append("")
    for label, start in (("CoOp LR", 0), ("LOREAL LR", 2)):
        base, new = accuracies[start:start + 2]
        harmonic_mean = 2 * base * new / (base + new) if base + new else 0.0
        lines.append(f"{label} H={harmonic_mean:.2f}%")
    lines.extend(("", f"Run: {run_dir.resolve()}", f"Logs: {log_dir.resolve()}", ""))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, delete=False
    ) as report:
        temporary = Path(report.name)
        try:
            report.write("\n".join(lines))
            report.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, help="一个已有的运行目录")
    parser.add_argument("--seed", type=int, help="按随机种子查找已完成的运行")
    parser.add_argument("--ce-only", action="store_true", help="选择三项蒸馏权重均为零的运行")
    args = parser.parse_args()

    if args.run_dir is None:
        run_dirs = list(REPO_DIR.glob("runs/loreal-offline-*"))
        run_dirs.extend(REPO_DIR.glob("runs/history/loreal-offline-*"))
    else:
        run_dirs = [args.run_dir]
    candidates = [
        (run_dir, summary)
        for run_dir in run_dirs
        for summary in run_dir.glob(SUMMARY_PATH)
    ]
    candidates.sort(key=lambda item: item[1].stat().st_mtime_ns, reverse=True)

    for run_dir, summary in candidates:
        contents = summary.read_text(encoding="utf-8")
        header, _, footer = contents.partition("\nKey low-resolution results\n")
        if "\nOutputs: " not in footer:
            continue
        settings = dict(line.split("=", 1) for line in header.splitlines() if "=" in line)
        try:
            seed = int(settings["seed"])
            res = int(settings["resolution"])
            shots = int(settings["shots"])
            margin_weight = float(settings.get("loreal_coef_margin", "0.0"))
            ce_only = margin_weight == 0.0 and all(
                float(settings[key]) == 0.0
                for key in ("loreal_coef1", "loreal_coef2", "loreal_coef_bpd")
            )
        except (KeyError, ValueError):
            continue
        if args.seed is not None and seed != args.seed:
            continue
        if args.ce_only and not ce_only:
            continue
        results = read_results(summary.parent)
        if not results:
            continue

        variant = "ce-only" if ce_only else "loreal"
        if margin_weight > 0.0:
            variant = "margin"
        run_id = run_dir.name.split("loreal-offline-", 1)[-1]
        filename = f"oxfordpets-res{res}-shot{shots}-seed{seed}-{variant}-{run_id}.txt"
        destination = REPO_DIR / "results" / filename
        write_report(destination, header, results, run_dir, summary.parent)
        print(f"结果文件 {destination}")
        return

    parser.exit(1, "找不到符合条件且已完成的 OxfordPets 实验。\n")


if __name__ == "__main__":
    main()
