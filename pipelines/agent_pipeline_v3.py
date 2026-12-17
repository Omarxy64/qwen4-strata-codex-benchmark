import ast
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(r"%USERPROFILE%\.gemini\antigravity\scratch\qwen4-benchmark")
V3_DIR = ROOT_DIR / "v3"
PLAN_PATH = ROOT_DIR / "plan.json"
METRICS_V3_PATH = V3_DIR / "metrics_v3.json"
RAW_V3_DIR = V3_DIR / "raw_responses"

PYTHON_TYPE_RULE = (
    "IMPORTANT: Use Python 3.10+ simple built-in types (dict, list, tuple, set) "
    "instead of nested typing.Dict[str, Dict[str, Any]] generics to avoid syntax errors."
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_nvidia_smi_snapshot() -> dict:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]

        def _num(val: str):
            try:
                return float(val) if "." in val else int(val)
            except ValueError:
                return val

        return {
            "timestamp": utc_now_iso(),
            "gpu_name": parts[0] if len(parts) > 0 else None,
            "vram_used_mb": _num(parts[1]) if len(parts) > 1 else None,
            "vram_total_mb": _num(parts[2]) if len(parts) > 2 else None,
            "gpu_util_pct": _num(parts[3]) if len(parts) > 3 else None,
            "power_draw_w": _num(parts[4]) if len(parts) > 4 else None,
            "temp_c": _num(parts[5]) if len(parts) > 5 else None,
        }
    except Exception as exc:
        return {"timestamp": utc_now_iso(), "error": str(exc)}


def _has_line_repetition_loop(text: str, min_len: int = 40, window: int = 12, threshold: int = 5) -> bool:
    """Detect if the same 40+ char line repeats >= threshold times within the last `window` non-empty lines."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= min_len]
    if len(lines) < threshold:
        return False
    recent = lines[-window:]
    counts: dict[str, int] = {}
    for ln in recent:
        counts[ln] = counts.get(ln, 0) + 1
        if counts[ln] >= threshold:
            return True
    return False


def call_chat_completion_stream(
    api_base: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    reasoning_effort: str = "medium",
    reasoning_budget_tokens: int = 2500,
    temperature: float = 0.3,
    presence_penalty: float = 0.4,
    top_p: float | None = None,
    timeout_sec: int = 900,
) -> dict:
    """
    Stream /v1/chat/completions with SSE so we can abort early on repetition loops.
    Never sends previous reasoning_content in messages.
    """
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "presence_penalty": presence_penalty,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = reasoning_budget_tokens
    if top_p is not None:
        payload["top_p"] = top_p

    req_params = {
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        "temperature": temperature,
        "presence_penalty": presence_penalty,
        "top_p": top_p,
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict = {}
    repetition_aborted = False
    newlines_since_check = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if rc:
                        reasoning_parts.append(rc)
                    ct = delta.get("content")
                    if ct:
                        content_parts.append(ct)
                        if "\n" in ct:
                            newlines_since_check += ct.count("\n")
                            if newlines_since_check >= 2:
                                newlines_since_check = 0
                                if _has_line_repetition_loop("".join(content_parts)):
                                    repetition_aborted = True
                                    finish_reason = "repetition_abort"
                                    break

        elapsed = time.perf_counter() - t0
        full_content = "".join(content_parts)
        full_reasoning = "".join(reasoning_parts)

        # Fallback usage estimation if stream aborted early before final usage chunk
        if not usage:
            est_reason = max(0, len(full_reasoning) // 4)
            est_content = max(0, len(full_content) // 4)
            est_prompt = sum(len(m.get("content", "")) for m in messages) // 4
            usage = {
                "prompt_tokens": est_prompt,
                "completion_tokens": est_reason + est_content,
                "total_tokens": est_prompt + est_reason + est_content,
                "completion_tokens_details": {"reasoning_tokens": est_reason},
                "estimated": True,
            }

        return {
            "ok": True,
            "status_code": status,
            "elapsed_sec": round(elapsed, 3),
            "request_params": req_params,
            "repetition_aborted": repetition_aborted,
            "response": {
                "usage": usage,
                "choices": [
                    {
                        "finish_reason": finish_reason,
                        "message": {
                            "role": "assistant",
                            "content": full_content,
                            "reasoning_content": full_reasoning,
                        },
                    }
                ],
            },
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return {
            "ok": False,
            "status_code": exc.code,
            "elapsed_sec": round(elapsed, 3),
            "request_params": req_params,
            "repetition_aborted": False,
            "response": None,
            "error": f"HTTPError {exc.code}: {body[:1000]}",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "ok": False,
            "status_code": None,
            "elapsed_sec": round(elapsed, 3),
            "request_params": req_params,
            "repetition_aborted": False,
            "response": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def extract_step_metrics(step_name: str, file_name: str | None, res: dict, raw_path: Path) -> tuple[dict, str, str | None]:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    rec = {
        "step": step_name,
        "file": file_name,
        "elapsed_sec": res["elapsed_sec"],
        "http_ok": res["ok"],
        "request_params": res.get("request_params"),
        "repetition_aborted": res.get("repetition_aborted", False),
        "raw_response_file": str(raw_path),
    }

    if not res["ok"]:
        rec["error"] = res["error"]
        rec["finish_reason"] = None
        rec["truncated"] = False
        return rec, "", None

    resp = res["response"]
    usage = resp.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or 0
    total_tokens = usage.get("total_tokens") or (prompt_tokens + completion_tokens)
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens")
    if reasoning_tokens is None:
        reasoning_tokens = usage.get("reasoning_tokens") or 0

    tps = round(completion_tokens / res["elapsed_sec"], 2) if res["elapsed_sec"] > 0 and completion_tokens > 0 else None
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    finish_reason = choice.get("finish_reason")

    rec.update(
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "tokens_per_sec": tps,
            "finish_reason": finish_reason,
            "truncated": finish_reason in ("length", "repetition_abort"),
            "content_chars": len(content),
        }
    )
    print(
        f"  [{step_name}] {res['elapsed_sec']}s | prompt={prompt_tokens} comp={completion_tokens} "
        f"reason={reasoning_tokens} tok/s={tps} finish={finish_reason}",
        flush=True,
    )
    return rec, content, finish_reason


def extract_file_content(text: str, filename: str) -> str:
    """Extract content between <<<FILE>>> and <<<END>>> sentinels; safe fallback for fences."""
    s = text.strip()
    if not s:
        return ""

    # Primary: sentinel delimiters <<<FILE>>> ... <<<END>>>
    m = re.search(r"<<<FILE>>>\s*\n?(.*?)\n?\s*<<<END>>>", s, flags=re.DOTALL)
    if m:
        body = m.group(1)
        # If model accidentally wrapped inside an outer fence within sentinels, strip outer only
        if not filename.endswith(".md"):
            m_inner = re.match(r"^\s*```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```\s*$", body, flags=re.DOTALL)
            if m_inner:
                body = m_inner.group(1)
        return body.strip() + "\n"

    # If <<<FILE>>> opened without <<<END>>>
    if "<<<FILE>>>" in s:
        body = s.split("<<<FILE>>>", 1)[1]
        body = body.replace("<<<END>>>", "")
        return body.strip() + "\n"

    # Fallback for .md: NEVER use non-greedy inner fence matching!
    if filename.endswith(".md"):
        if s.startswith("```"):
            first_nl = s.find("\n")
            if first_nl != -1 and s.endswith("```"):
                return s[first_nl + 1 : -3].strip() + "\n"
        return s + "\n"

    # Fallback for .py: longest fenced block
    matches = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s, flags=re.DOTALL)
    if matches:
        return max(matches, key=len).strip() + "\n"
    s = re.sub(r"^```[a-zA-Z0-9_+-]*\s*\n?", "", s)
    s = re.sub(r"\n?```\s*$", "", s)
    return s.strip() + "\n"


def extract_python_interfaces(filepath: Path) -> str:
    """Extract only module docstring, top-level constants, classes, and function signatures."""
    if not filepath.exists():
        return ""
    src = filepath.read_text(encoding="utf-8", errors="replace")
    if filepath.suffix != ".py":
        headings = [ln for ln in src.splitlines() if ln.strip().startswith("#")]
        return f"# {filepath.name} headings:\n" + "\n".join(headings[:15])

    try:
        tree = ast.parse(src)
    except SyntaxError:
        sigs = [ln for ln in src.splitlines() if re.match(r"^\s*(class |def |async def |[A-Z_]+\s*=)", ln)]
        return f"# {filepath.name} (partial signatures):\n" + "\n".join(sigs)

    lines = [f"# Interface of {filepath.name}"]
    doc = ast.get_docstring(tree)
    if doc:
        lines.append(f'"""{doc.splitlines()[0]}"""')

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases) if node.bases else ""
            lines.append(f"class {node.name}({bases}):" if bases else f"class {node.name}:")
            cdoc = ast.get_docstring(node)
            if cdoc:
                lines.append(f'    """{cdoc.splitlines()[0]}"""')
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = ast.unparse(item.args)
                    ret = f" -> {ast.unparse(item.returns)}" if item.returns else ""
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    lines.append(f"    {prefix} {item.name}({args}){ret}: ...")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = ast.unparse(node.args)
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            lines.append(f"{prefix} {node.name}({args}){ret}:")
            fdoc = ast.get_docstring(node)
            if fdoc:
                lines.append(f'    """{fdoc.splitlines()[0]}"""')
            else:
                lines.append("    ...")
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper():
                    lines.append(f"{tgt.id} = ...")
    return "\n".join(lines)


def run_py_compile(filepath: Path) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "py_compile", str(filepath)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0:
        return True, ""
    return False, (proc.stdout + "\n" + proc.stderr).strip()


def run_verifications(output_dir: Path, commands: list[str]) -> list[dict]:
    results = []
    for cmd in commands:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(output_dir),
                shell=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            results.append(
                {
                    "command": cmd,
                    "returncode": proc.returncode,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "command": cmd,
                    "returncode": -1,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "stdout": "",
                    "stderr": f"{type(exc).__name__}: {exc}",
                }
            )
    return results


def parse_unittest_counts(verifications: list[dict]) -> tuple[int, int]:
    for v in verifications:
        if "unittest" in v["command"]:
            combined = v["stdout"] + "\n" + v["stderr"]
            m_ran = re.search(r"Ran\s+(\d+)\s+test", combined)
            total = int(m_ran.group(1)) if m_ran else 0
            if v["returncode"] == 0 and total > 0:
                return total, total
            m_fail = re.search(r"failures=(\d+)", combined)
            m_err = re.search(r"errors=(\d+)", combined)
            fails = int(m_fail.group(1)) if m_fail else 0
            errs = int(m_err.group(1)) if m_err else 0
            passed = max(0, total - fails - errs)
            return passed, total
    return 0, 0


def format_failed_traceback(verifications: list[dict], max_lines: int = 120) -> str:
    failed_outputs = []
    for v in verifications:
        if v["returncode"] != 0:
            out = (v["stdout"] + "\n" + v["stderr"]).strip()
            lines = out.splitlines()
            tail = "\n".join(lines[-max_lines:])
            failed_outputs.append(f"$ {v['command']} (exit {v['returncode']})\n{tail}")
    return "\n\n".join(failed_outputs)


def parse_target_file(response_text: str, valid_py_files: list[str]) -> str | None:
    m = re.search(r"TARGET_FILE\s*:\s*`?([A-Za-z0-9_.\-/]+)`?", response_text, flags=re.IGNORECASE)
    if m:
        cand = Path(m.group(1).strip()).name
        if cand in valid_py_files:
            return cand
    # Fallback: check if any valid filename appears in first 5 lines
    head = "\n".join(response_text.splitlines()[:5])
    for f in valid_py_files:
        if f in head:
            return f
    return None


def clean_prompt_requirements(raw_prompt: str) -> str:
    idx = raw_prompt.find("Output format:")
    if idx != -1:
        return raw_prompt[:idx].strip()
    return raw_prompt.strip()


def project_files_for_v3(pid: str, expected_files: list[str]) -> list[str]:
    """Order files cleanly; split project2 auditor.py into indicators.py + auditor.py to prevent repetition loops."""
    files = list(expected_files)
    if pid == "project2" and "indicators.py" not in files:
        files.append("indicators.py")

    def _rank(name: str) -> tuple[int, str]:
        if name.endswith(".md"):
            return (4, name)
        if name.startswith("test_"):
            return (3, name)
        if name == "cli.py":
            return (2, name)
        if name == "deobfuscator.py":
            return (0, name)
        if name == "indicators.py":
            return (0, "z_indicators.py")
        return (1, name)

    return sorted(files, key=_rank)


def ensure_py_compile(
    api_base: str,
    model: str,
    pid: str,
    fpath: Path,
    steps: list[dict],
    step_counter: list[int],
    counters: dict,
    backup_if_valid: str | None = None,
    max_tries: int = 3,
) -> bool:
    """Run py_compile with up to max_tries auto-fixes and rollback protection."""
    ok_syn, syn_err = run_py_compile(fpath)
    if ok_syn:
        return True

    for syn_try in range(1, max_tries + 1):
        counters["syntax_errors_caught"] += 1
        last_line = syn_err.splitlines()[-1] if syn_err else ""
        print(f"  [py_compile:{fpath.name}] SyntaxError caught (try {syn_try}/{max_tries}): {last_line}", flush=True)
        step_counter[0] += 1
        syn_messages = [
            {
                "role": "system",
                "content": (
                    f"You fix Python syntax errors. {PYTHON_TYPE_RULE} "
                    f"Return ONLY the complete fixed `{fpath.name}` wrapped strictly between <<<FILE>>> and <<<END>>>."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"`python -m py_compile {fpath.name}` failed with:\n{syn_err}\n\n"
                    f"Current `{fpath.name}`:\n<<<FILE>>>\n{fpath.read_text(encoding='utf-8', errors='replace')}\n<<<END>>>\n\n"
                    f"Fix ALL syntax errors (replace any nested typing generics with simple dict/list). "
                    f"Return ONLY the complete fixed `{fpath.name}` between <<<FILE>>> and <<<END>>>."
                ),
            },
        ]
        res = call_chat_completion_stream(
            api_base,
            model,
            syn_messages,
            max_tokens=8000,
            reasoning_effort="low",
            reasoning_budget_tokens=1024,
            temperature=0.15,
            presence_penalty=0.3,
        )
        step_rec, syn_content, syn_finish = extract_step_metrics(
            f"syntax_fix:{fpath.name}#{syn_try}",
            fpath.name,
            res,
            RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_synfix_{fpath.name}_{syn_try}.json",
        )
        steps.append(step_rec)
        if syn_finish in ("length", "repetition_abort"):
            counters["truncations"] += 1
            if syn_finish == "repetition_abort":
                counters["repetition_aborts"] += 1

        if syn_content.strip():
            fpath.write_text(extract_file_content(syn_content, fpath.name), encoding="utf-8", newline="\n")
            ok_syn, syn_err = run_py_compile(fpath)
            if ok_syn:
                return True

    # Rollback protection: never leave a previously valid file broken!
    if backup_if_valid is not None:
        print(f"  [py_compile:{fpath.name}] Still broken after {max_tries} tries; rolling back to last valid version.", flush=True)
        fpath.write_text(backup_if_valid, encoding="utf-8", newline="\n")
        return True
    return False


def generate_bilingual_markdown(
    api_base: str,
    model: str,
    pid: str,
    project: dict,
    plan_md: str,
    requirements: str,
    out_dir: Path,
    steps: list[dict],
    step_counter: list[int],
    counters: dict,
) -> None:
    """3-step bilingual_analysis.md: (1) English section, (2) dedicated Arabic section, (3) Arabic self-review pass."""
    # Step A: English Section
    step_counter[0] += 1
    en_messages = [
        {
            "role": "system",
            "content": (
                "You are a precise algorithms technical writer. Write ONLY Section 1 (English) of bilingual_analysis.md "
                "wrapped strictly between <<<FILE>>> and <<<END>>>. Do NOT write the Arabic section yet."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Requirements for bilingual_analysis.md:\n{requirements}\n\n"
                "Write ONLY Section 1 (English) with clear markdown headings, exact time/space complexity of Kahn's algorithm + critical-path DP, "
                "a clean step-by-step table/derivation for the 5-task problem A(3,[]), B(4,[A]), C(2,[A]), D(5,[B,C]), E(2,[C]), "
                "and explicitly state minimum total duration (makespan = 12) and critical path (A -> B -> D).\n"
                "Wrap your output strictly between <<<FILE>>> and <<<END>>>."
            ),
        },
    ]
    res = call_chat_completion_stream(
        api_base,
        model,
        en_messages,
        max_tokens=6000,
        reasoning_effort="high",
        reasoning_budget_tokens=2500,
        temperature=0.25,
        presence_penalty=0.3,
    )
    step_rec, en_raw, en_fin = extract_step_metrics(
        "generate:bilingual_en",
        "bilingual_analysis.md",
        res,
        RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_bilingual_en.json",
    )
    steps.append(step_rec)
    if en_fin in ("length", "repetition_abort"):
        counters["truncations"] += 1
    en_text = extract_file_content(en_raw, "bilingual_analysis.md").strip()

    # Step B: Dedicated Arabic-Only Call (higher fluency, no code-switching corruption)
    step_counter[0] += 1
    ar_messages = [
        {
            "role": "system",
            "content": (
                "أنت كاتب تقني عربي خبير في الخوارزميات. اكتب القسم الثاني (العربية) فقط بلغة عربية فصحى سليمة ودقيقة تقنياً. "
                "ممنوع تماماً خلط أحرف لاتينية داخل الكلمات العربية (مثل كahn أو تحليدي). استخدم المصطلحات العربية الصحيحة "
                "وضع الرموز الرياضية أو أسماء المهام (A, B, C, D, E) منفصلة بوضوح. "
                "ضع النص النهائي حصراً بين العلامتين <<<FILE>>> و <<<END>>>."
            ),
        },
        {
            "role": "user",
            "content": (
                f"المرجع (القسم الإنجليزي الذي يجب مطابقة أرقامه ومنطقه بدقة):\n{en_text}\n\n"
                "اكتب القسم الثاني (## القسم الثاني: التحليل التقني باللغة العربية) ليغطي بوضوح:\n"
                "1. التعقيد الزمني والمكاني لخوارزمية كان (Kahn) للترتيب الطوبولوجي والبرمجة الديناميكية للمسار الحرج.\n"
                "2. كيفية اكتشاف الحلقات (Cycles) بدقة عند مقارنة عدد المهام المرتبة بعدد المهام الكلي.\n"
                "3. الحل الرقمي الدقيق لمسألة المهام الخمس (A=3, B=4, C=2, D=5, E=2) موضحاً أوقات البداية والنهاية المبكرة لكل مهمة، "
                "والمدة الإجمالية الدنيا (Makespan = 12)، والمسار الحرج (A -> B -> D)، مع توضيح أن المهمتين C و E ليستا على المسار الحرج.\n\n"
                "ضع القسم العربي فقط بين <<<FILE>>> و <<<END>>>."
            ),
        },
    ]
    res = call_chat_completion_stream(
        api_base,
        model,
        ar_messages,
        max_tokens=6000,
        reasoning_effort="high",
        reasoning_budget_tokens=2500,
        temperature=0.35,
        presence_penalty=0.3,
        top_p=0.9,
    )
    step_rec, ar_raw, ar_fin = extract_step_metrics(
        "generate:bilingual_ar",
        "bilingual_analysis.md",
        res,
        RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_bilingual_ar.json",
    )
    steps.append(step_rec)
    if ar_fin in ("length", "repetition_abort"):
        counters["truncations"] += 1
    ar_draft = extract_file_content(ar_raw, "bilingual_analysis.md").strip()

    # Step C: Short Arabic Self-Review / Proofreading Pass
    step_counter[0] += 1
    rev_messages = [
        {
            "role": "system",
            "content": (
                "أنت مدقق لغوي وتقني عربي. راجع النص العربي التالي وأصلح أي خطأ إملائي أو كلمة مشوهة أو أحرف لاتينية مدمجة داخل كلمات عربية "
                "أو نفي معكوس أو خطأ رقمي، ثم أعد كتابة النص العربي المصحح كاملاً بين <<<FILE>>> و <<<END>>> بدون تعليقات خارجية."
            ),
        },
        {
            "role": "user",
            "content": (
                "تحقق من النص العربي التالي مقابل الحقائق المؤكدة: المدة الدنيا = 12، المسار الحرج = A -> B -> D، "
                "المهام A(0-3), B(3-7), C(3-5), D(7-12), E(5-7)، والمهمتان C و E خارج المسار الحرج.\n"
                "أصلح أي كلمة مشوهة أو مختلطة الأحرف أو جملة فيها نفي معكوس.\n\n"
                f"<<<FILE>>>\n{ar_draft}\n<<<END>>>\n\n"
                "أرجع النص العربي المدقق كاملاً بين <<<FILE>>> و <<<END>>>."
            ),
        },
    ]
    res = call_chat_completion_stream(
        api_base,
        model,
        rev_messages,
        max_tokens=4500,
        reasoning_effort="low",
        reasoning_budget_tokens=1024,
        temperature=0.2,
        presence_penalty=0.2,
    )
    step_rec, rev_raw, rev_fin = extract_step_metrics(
        "review:bilingual_ar",
        "bilingual_analysis.md",
        res,
        RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_bilingual_ar_review.json",
    )
    steps.append(step_rec)
    if rev_fin in ("length", "repetition_abort"):
        counters["truncations"] += 1
    ar_final = extract_file_content(rev_raw, "bilingual_analysis.md").strip() or ar_draft

    combined_md = en_text + "\n\n---\n\n" + ar_final + "\n"
    (out_dir / "bilingual_analysis.md").write_text(combined_md, encoding="utf-8", newline="\n")


def run_project_v3(plan: dict, project: dict) -> dict:
    pid = project["id"]
    out_dir = V3_DIR / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    RAW_V3_DIR.mkdir(parents=True, exist_ok=True)

    api_base = plan["api_base"]
    model = plan["model"]
    requirements = clean_prompt_requirements(project["prompt"])
    files_to_generate = project_files_for_v3(pid, project["expected_files"])
    commands = project.get("verification_commands", [])

    # Effort & reasoning_budget_tokens policy
    gen_effort = "high" if pid == "project3" else "medium"
    gen_budget = 3500 if pid == "project3" else 2500
    gen_max_tokens = 16000 if pid == "project3" else 12000

    print(f"\n================ V3 {pid}: {project['title']} ================", flush=True)
    t_proj_start = time.perf_counter()
    gpu_before = get_nvidia_smi_snapshot()

    steps: list[dict] = []
    step_counter = [0]
    counters = {
        "truncations": 0,
        "repetition_aborts": 0,
        "syntax_errors_caught": 0,
        "fix_rounds": 0,
    }

    # ------------------------------------------------------------------
    # STEP 1: Spec-driven Plan step (effort=low, budget=1024) -> PROGRESS.md
    # ------------------------------------------------------------------
    extra_split_note = ""
    if pid == "project2":
        extra_split_note = (
            "\nArchitecture note: Split static regex indicators into a concise `indicators.py` module "
            "(<= 4 focused, non-redundant regex patterns per category: sqli, xss, path_traversal, failed_auth) "
            "and import them in `auditor.py` so each file stays small and clean."
        )

    step_counter[0] += 1
    plan_messages = [
        {
            "role": "system",
            "content": (
                "You are a concise software architect. Output ONLY a structured markdown spec/plan "
                "listing each file, its one-line purpose, exact public function/class signatures & exported constants, "
                "and concrete expected input -> output test cases. No code bodies."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Project: {project['title']}\n"
                f"Files to create: {', '.join(files_to_generate)}\n"
                f"{extra_split_note}\n\n"
                f"{requirements}\n\n"
                "Return ONLY a concise markdown spec (PROGRESS.md) containing:\n"
                "1. File list with one-line purpose and exact public function/class/constant names.\n"
                "2. Concrete expected input -> output specification cases (including edge cases) that unit tests MUST verify."
            ),
        },
    ]
    res = call_chat_completion_stream(
        api_base,
        model,
        plan_messages,
        max_tokens=3500,
        reasoning_effort="low",
        reasoning_budget_tokens=1024,
        temperature=0.25,
        presence_penalty=0.2,
    )
    step_rec, plan_md, finish_reason = extract_step_metrics(
        "plan", "PROGRESS.md", res, RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_plan.json"
    )
    steps.append(step_rec)
    if finish_reason in ("length", "repetition_abort"):
        counters["truncations"] += 1

    if not plan_md.strip():
        plan_md = "# Plan\n" + "\n".join(f"- `{f}`: required project file" for f in files_to_generate)
    progress_path = out_dir / "PROGRESS.md"
    progress_path.write_text(plan_md.strip() + "\n", encoding="utf-8", newline="\n")

    # ------------------------------------------------------------------
    # STEP 2: One request per file (sentinel framing, anti-repetition, spec-driven tests)
    # ------------------------------------------------------------------
    written_files: list[str] = []
    for fname in files_to_generate:
        if fname == "bilingual_analysis.md":
            generate_bilingual_markdown(
                api_base, model, pid, project, plan_md, requirements, out_dir, steps, step_counter, counters
            )
            written_files.append(fname)
            continue

        interfaces_blocks = []
        for prev in written_files:
            iface = extract_python_interfaces(out_dir / prev)
            if iface:
                interfaces_blocks.append(iface)
        interfaces_text = "\n\n".join(interfaces_blocks) if interfaces_blocks else "(None yet)"

        role_extra = ""
        if fname.startswith("test_"):
            role_extra = (
                "IMPORTANT FOR TESTS: Write unit tests strictly against the specification in PROGRESS.md "
                "and the public interfaces below (exact function/class/constant names). "
                "Verify every expected input -> output case independently; do NOT assume buggy implementation behavior.\n"
            )
        elif fname == "indicators.py":
            role_extra = (
                "IMPORTANT FOR indicators.py: Keep patterns concise (at most 4 clean, high-signal regex patterns per category: "
                "sqli, xss, path_traversal, failed_auth). Do NOT enumerate dozens of redundant SQL keywords.\n"
            )
        elif fname == "auditor.py" and pid == "project2":
            role_extra = (
                "IMPORTANT FOR auditor.py: Import indicator patterns from `indicators.py` and `decode_layered` from `deobfuscator.py`. "
                "Make sure EVERY pattern in each category is checked (not just a subset), and handle benign traffic with zero false positives.\n"
            )

        file_prompt = (
            f"Project: {project['title']}\n\n"
            f"=== SPEC & PLAN (PROGRESS.md) ===\n{plan_md.strip()}\n\n"
            f"=== FULL REQUIREMENTS ===\n{requirements}\n\n"
            f"=== ALREADY WRITTEN INTERFACES (SIGNATURES ONLY) ===\n{interfaces_text}\n\n"
            f"=== CURRENT TASK ===\n"
            f"{role_extra}"
            f"{PYTHON_TYPE_RULE}\n"
            f"Write ONLY the complete file `{fname}`.\n"
            f"Wrap the entire file contents strictly between <<<FILE>>> and <<<END>>> with NO other text or outer code fences."
        )
        file_messages = [
            {
                "role": "system",
                "content": (
                    f"You are a senior Python engineer writing `{fname}`. {PYTHON_TYPE_RULE} "
                    f"Output ONLY the complete file wrapped strictly between <<<FILE>>> and <<<END>>>."
                ),
            },
            {"role": "user", "content": file_prompt},
        ]

        step_counter[0] += 1
        res = call_chat_completion_stream(
            api_base,
            model,
            file_messages,
            max_tokens=gen_max_tokens,
            reasoning_effort=gen_effort,
            reasoning_budget_tokens=gen_budget,
            temperature=0.3,
            presence_penalty=0.4,
        )
        step_rec, content, finish_reason = extract_step_metrics(
            f"generate:{fname}",
            fname,
            res,
            RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_gen_{fname}.json",
        )
        steps.append(step_rec)

        if finish_reason in ("length", "repetition_abort") or not content.strip():
            if finish_reason in ("length", "repetition_abort"):
                counters["truncations"] += 1
            if finish_reason == "repetition_abort":
                counters["repetition_aborts"] += 1
            print(
                f"  [generate:{fname}] Issue (finish={finish_reason}); retrying {fname} with effort=low + presence_penalty=0.6...",
                flush=True,
            )
            step_counter[0] += 1
            res = call_chat_completion_stream(
                api_base,
                model,
                file_messages,
                max_tokens=gen_max_tokens,
                reasoning_effort="low",
                reasoning_budget_tokens=1024,
                temperature=0.35,
                presence_penalty=0.6,
            )
            step_rec, content, finish_reason = extract_step_metrics(
                f"retry:{fname}",
                fname,
                res,
                RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_retry_{fname}.json",
            )
            steps.append(step_rec)
            if finish_reason in ("length", "repetition_abort"):
                counters["truncations"] += 1
            if finish_reason == "repetition_abort":
                counters["repetition_aborts"] += 1

        code = extract_file_content(content, fname)
        fpath = out_dir / fname
        fpath.write_text(code, encoding="utf-8", newline="\n")
        written_files.append(fname)

        if fname.endswith(".py"):
            ensure_py_compile(api_base, model, pid, fpath, steps, step_counter, counters, backup_if_valid=None, max_tries=3)

    # ------------------------------------------------------------------
    # STEP 3: Joint-Diagnosis Test-Fix Loop (up to 5 rounds per project)
    # ------------------------------------------------------------------
    py_files = [f for f in files_to_generate if f.endswith(".py")]
    verifs = run_verifications(out_dir, commands)
    all_passed = all(v["returncode"] == 0 for v in verifs)
    passed_cnt, total_cnt = parse_unittest_counts(verifs)
    print(f"  [verify initial] all_passed={all_passed} unittest={passed_cnt}/{total_cnt}", flush=True)

    for round_num in range(1, 6):
        if all_passed:
            break
        counters["fix_rounds"] += 1
        tb_text = format_failed_traceback(verifs, max_lines=120)

        # Send BOTH source file(s) AND test file so model can diagnose which is wrong!
        files_bundle = []
        for f in py_files:
            body = (out_dir / f).read_text(encoding="utf-8", errors="replace")
            files_bundle.append(f"=== FILE: {f} ===\n{body}")
        bundle_text = "\n\n".join(files_bundle)

        fix_messages = [
            {
                "role": "system",
                "content": (
                    f"You are an expert Python debugger. {PYTHON_TYPE_RULE} "
                    "Given ALL project Python files and the test traceback, FIRST diagnose whether the bug is in a source file "
                    "or in the test file (never bend a correct source file to match a buggy test, and never weaken a valid test to hide a source bug). "
                    "Then output:\n"
                    "DIAGNOSIS: <1-2 sentences>\n"
                    "TARGET_FILE: <exact filename to rewrite>\n"
                    "<<<FILE>>>\n<complete rewritten file>\n<<<END>>>"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Requirements summary:\n{requirements}\n\n"
                    f"Test/verification failures:\n{tb_text}\n\n"
                    f"Project files ({', '.join(py_files)}):\n\n{bundle_text}\n\n"
                    "Step 1: Decide whether the root cause of the top failure(s) is in a source file or in the test file.\n"
                    "Step 2: Output DIAGNOSIS, TARGET_FILE, and the complete rewritten target file between <<<FILE>>> and <<<END>>>."
                ),
            },
        ]

        step_counter[0] += 1
        res = call_chat_completion_stream(
            api_base,
            model,
            fix_messages,
            max_tokens=12000,
            reasoning_effort="medium",
            reasoning_budget_tokens=2048,
            temperature=0.25,
            presence_penalty=0.35,
        )
        step_rec, fix_raw, fix_finish = extract_step_metrics(
            f"joint_fix#r{round_num}",
            None,
            res,
            RAW_V3_DIR / f"{pid}_step{step_counter[0]:02d}_jointfix_r{round_num}.json",
        )

        if fix_finish in ("length", "repetition_abort"):
            counters["truncations"] += 1
            if fix_finish == "repetition_abort":
                counters["repetition_aborts"] += 1

        target_file = parse_target_file(fix_raw, py_files)
        step_rec["diagnosed_target_file"] = target_file
        steps.append(step_rec)

        if not target_file:
            print(f"  [fix round {round_num}] Could not parse TARGET_FILE; skipping write.", flush=True)
            continue

        print(f"  [fix round {round_num}] Model chose TARGET_FILE=`{target_file}`", flush=True)
        target_path = out_dir / target_file
        prev_content = target_path.read_text(encoding="utf-8", errors="replace")
        prev_valid, _ = run_py_compile(target_path)
        new_code = extract_file_content(fix_raw, target_file)

        if new_code.strip():
            target_path.write_text(new_code, encoding="utf-8", newline="\n")
            ensure_py_compile(
                api_base,
                model,
                pid,
                target_path,
                steps,
                step_counter,
                counters,
                backup_if_valid=(prev_content if prev_valid else None),
                max_tries=3,
            )

        verifs = run_verifications(out_dir, commands)
        all_passed = all(v["returncode"] == 0 for v in verifs)
        passed_cnt, total_cnt = parse_unittest_counts(verifs)
        print(f"  [verify after fix round {round_num}] all_passed={all_passed} unittest={passed_cnt}/{total_cnt}", flush=True)

    wall_sec = round(time.perf_counter() - t_proj_start, 3)
    gpu_after = get_nvidia_smi_snapshot()

    total_prompt = sum(s.get("prompt_tokens", 0) for s in steps)
    total_comp = sum(s.get("completion_tokens", 0) for s in steps)
    total_reason = sum(s.get("reasoning_tokens", 0) for s in steps)
    total_toks = sum(s.get("total_tokens", 0) for s in steps)
    total_infer_sec = sum(s.get("elapsed_sec", 0) for s in steps)
    avg_tps = round(total_comp / total_infer_sec, 2) if total_infer_sec > 0 and total_comp > 0 else None
    reason_share = round(100.0 * total_reason / total_comp, 2) if total_comp > 0 else 0.0

    with progress_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            f"\n\n---\nStatus: {'PASS' if all_passed else 'FAIL'} | "
            f"Tests: {passed_cnt}/{total_cnt} | Fix rounds: {counters['fix_rounds']} | "
            f"Truncations: {counters['truncations']} | Repetition aborts: {counters['repetition_aborts']} | "
            f"Syntax errors caught: {counters['syntax_errors_caught']}\n"
        )

    return {
        "id": pid,
        "title": project["title"],
        "domain": project["domain"],
        "output_dir": str(out_dir),
        "generation_effort": gen_effort,
        "generation_budget_tokens": gen_budget,
        "generation_max_tokens": gen_max_tokens,
        "wall_time_sec": wall_sec,
        "inference_time_sec": round(total_infer_sec, 3),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "total_reasoning_tokens": total_reason,
        "total_tokens": total_toks,
        "reasoning_share_pct": reason_share,
        "avg_tokens_per_sec": avg_tps,
        "truncations": counters["truncations"],
        "repetition_aborts": counters["repetition_aborts"],
        "syntax_errors_caught": counters["syntax_errors_caught"],
        "fix_rounds": counters["fix_rounds"],
        "final_test_passed": passed_cnt,
        "final_test_total": total_cnt,
        "all_verifications_passed": all_passed,
        "written_files": written_files,
        "final_verifications": verifs,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "steps": steps,
    }


def main():
    V3_DIR.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))

    start_ts = utc_now_iso()
    t0 = time.perf_counter()
    gpu_initial = get_nvidia_smi_snapshot()

    results = []
    for proj in plan["projects"]:
        res = run_project_v3(plan, proj)
        results.append(res)

    total_wall = round(time.perf_counter() - t0, 3)
    gpu_final = get_nvidia_smi_snapshot()

    metrics_v3 = {
        "benchmark_name": plan["benchmark_name"] + " (v3 Agentic Pipeline, Thinking ON)",
        "model": plan["model"],
        "api_base": plan["api_base"],
        "hardware_profile": plan["hardware_profile"],
        "applied_host_configs": {
            "strata_profile": r"%USERPROFILE%\AppData\Local\Strata\launch\qwen4-codex-64k.json (backup: .bak-20261213, added reasoning_budget_tokens=4096)",
            "codex_config": r"%USERPROFILE%\.codex\config.toml (backup: .bak-20261213, model_reasoning_effort=low, model_reasoning_summary=concise, model_auto_compact_token_limit=36000)",
            "codex_verification": {
                "command": "codex.cmd exec --skip-git-repo-check \"Explain in 2 short sentences why 17 * 23 = 391, then end with OK 391.\"",
                "returncode": 0,
                "elapsed_sec": 47.917,
                "tokens_used": 8912,
                "codex_reported_effort": "low",
                "codex_reported_summary": "concise",
                "strata_log_confirmed": "[strata] thinking: 4 of budget 4096 (max 56753) tokens",
            },
        },
        "v3_pipeline_improvements": [
            "P0: Joint-diagnosis fix loop (up to 5 rounds) sending ALL project .py files + full traceback; model outputs DIAGNOSIS + TARGET_FILE + rewritten file.",
            "P0: Sentinel delimiters (<<<FILE>>> ... <<<END>>>) replacing backtick fences (fixes .md inner-fence clipping).",
            "P0: Anti-repetition sampling (temperature=0.3, presence_penalty=0.4) + SSE streaming early-abort on 5x repeated 40+ char lines + project2 indicators.py split.",
            "P1: Python 3.10+ simple built-in type hints rule (eliminates nested typing.Dict bracket drops) + 3-try py_compile with rollback protection.",
            "P1: Spec-driven PROGRESS.md with concrete input->output cases so tests verify the spec instead of copying code bugs.",
            "P2: 3-stage bilingual_analysis.md: English call -> dedicated Arabic-only call (temp=0.35, top_p=0.9, presence_penalty=0.3) -> Arabic self-review/proofreading pass (temp=0.2).",
        ],
        "started_at_utc": start_ts,
        "finished_at_utc": utc_now_iso(),
        "total_wall_sec": total_wall,
        "gpu_initial": gpu_initial,
        "gpu_final": gpu_final,
        "projects": results,
    }

    METRICS_V3_PATH.write_text(json.dumps(metrics_v3, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved v3 metrics to {METRICS_V3_PATH} (total wall: {total_wall}s)", flush=True)


if __name__ == "__main__":
    main()
