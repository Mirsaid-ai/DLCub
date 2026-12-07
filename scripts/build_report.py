"""Compile the report and record page counts and unresolved-reference diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", help="Optional Tectonic support-bundle URL or local path")
    parser.add_argument("--only-cached", action="store_true", help="Disable Tectonic downloads")
    args = parser.parse_args()
    keys = {}
    for name in ("a_references.bib", "b_references.bib"):
        for key in re.findall(r"@\w+\s*\{\s*([^,]+)", (REPORT / name).read_text(encoding="utf-8")):
            keys.setdefault(key, []).append(name)
    duplicates = {key: files for key, files in keys.items() if len(files) > 1}
    source = "\n".join(path.read_text(encoding="utf-8") for path in REPORT.glob("*.tex"))
    cited = {key.strip() for block in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}", source)
             for key in block.split(",")}
    result = {
        "status": "not_compiled", "bibliography_entries": len(keys),
        "duplicate_bibliography_keys": duplicates,
        "missing_citation_keys_in_sources": sorted(cited - keys.keys()),
        "total_pages": None, "body_pages": None, "body_page_limit": 9,
        "remaining_body_pages": None, "unresolved_references": None,
    }
    commands = []
    if shutil.which("pdflatex") and shutil.which("bibtex"):
        latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "main.tex"]
        commands = [latex, ["bibtex", "main"], latex, latex]
        result["engine"] = "pdflatex + bibtex + pdflatex x2"
    elif shutil.which("tectonic"):
        command = ["tectonic", "--keep-logs", "--keep-intermediates", "--untrusted"]
        if args.bundle:
            command.extend(["--bundle", args.bundle])
        if args.only_cached:
            command.append("--only-cached")
        commands = [command + ["main.tex"]]
        result["engine"] = "Tectonic (automatic TeX/BibTeX reruns)"
    else:
        result["error"] = "Neither pdflatex+BibTeX nor Tectonic is installed"
    log_path = REPORT / "main.build.log"
    with log_path.open("w", encoding="utf-8") as log:
        for command in commands:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            completed = subprocess.run(command, cwd=REPORT, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                result.update(status="failed", return_code=completed.returncode,
                              error="Compilation failed; see report/main.build.log")
                break
        else:
            if commands and (REPORT / "main.pdf").exists():
                tex_log = (REPORT / "main.log").read_text(encoding="utf-8", errors="replace")
                body = re.findall(r"DLFINAL-BODY-PAGES:\s*(\d+)", tex_log)
                pages = re.findall(r"Output written on .*?\((\d+) pages?", tex_log)
                if shutil.which("pdfinfo"):
                    info = subprocess.run(["pdfinfo", "main.pdf"], cwd=REPORT, capture_output=True,
                                          text=True, check=True).stdout
                    pages = re.findall(r"^Pages:\s*(\d+)", info, flags=re.MULTILINE)
                unresolved = [line.strip() for line in tex_log.splitlines()
                              if "undefined" in line.lower()
                              and any(word in line.lower() for word in ("citation", "reference"))]
                body_count, total = (int(body[-1]) if body else None), (int(pages[-1]) if pages else None)
                result.update(status="compiled", total_pages=total, body_pages=body_count,
                              remaining_body_pages=9 - body_count if body_count is not None else None,
                              unresolved_references=unresolved)
    (ROOT / "results" / "a_report_build.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "compiled":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
