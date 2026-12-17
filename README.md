# Local Qwen4-35B-A3B Compact (IQ3S) + Strata + Codex CLI Benchmark on an 8GB Laptop GPU

> **Can a 35B MoE reasoning model running locally on an 8GB VRAM gaming laptop actually power Codex CLI end-to-end?**  
> This repository documents **5 controlled benchmark rounds (`v1` → `codex_v5`)** with zero hand-edits to model-generated code, full telemetry, sanitized configs, and brutally honest independent audits.

```text
Hardware : NVIDIA GeForce RTX 4070 Laptop GPU (8GB VRAM) | 16GB RAM | Intel Core i7-13620H | Windows 11
Runtime  : Strata 0.2.29 (strata-q4-lite, 64K context, q4_0 KV, MTP speculative decoding)
Model    : qwen4-35b-a3b-compact (IQ3S, ~89.3% precision)
Agent    : OpenAI Codex CLI 0.177.3 (local /v1/responses, native Windows unelevated sandbox)
```

---

## Executive Summary (`v1` → `codex_v5` Progression)

| Round | Mode & Key Changes | Truncations (`length`) | `py_compile` Syntax Errors | Speed (`tok/s`) | VRAM Experts | Test Pass Rate | Wall Time | Electricity Cost (vs Cloud API) | Overall Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1` Primary** | Single-shot 3-file JSON, thinking ON (`max_tokens` 3.8K–4.5K, no budget cap) | **5 / 6 (83.3%)** | 10+ *(no-think pass)* | `21.9 – 30.5` | ~31.2% | `8 / 9` *(1/3 projects wrote files)* | `16.0 min` | `~$0.003` *(vs ~$0.25–$0.37)* | **`2.6 / 10`** *(5.5/10 w/ no-think)* |
| **`v2` Agentic** | 1 file/call, fenced blocks, `reasoning_budget_tokens` (1K–3.5K), `py_compile` + 3-round fix | **1 / 26 (3.8%)** | 5 *(caught & fixed)* | `21.4 – 27.5` | ~31.2% | `22 / 33` (66.7%) *(P1 12/12)* | `59.0 min` | `~$0.012` *(vs ~$1.04–$1.51)* | **`7.0 / 10`** |
| **`v3` Hardened** | Joint-diagnosis fix loop, `<<<FILE>>>` sentinels, `presence_penalty=0.4`, simple Py3.10 types, 3-stage Arabic | **0 / 25 (0%)** | **0** | `19.5 – 22.8` | ~31.2% | `67 / 83` (80.7%) *(P3 11/11 1st-shot)* | `85.7 min` | `~$0.018` *(vs ~$1.34–$1.92)* | **`8.1 / 10`** |
| **`codex_v4` (Real Codex CLI)** | Native `codex exec -`, `[windows] sandbox="unelevated"`, `budget=2560`, server `presence_penalty=0.4`, `AGENTS.md` | **0 / 108 turns (0%)** | **0** | `26.3 – 29.9` *(peak 33.6)* | `31.2%` | **`24 / 24` (100%)** *(P1 `rc=0` 10.9m; P2/P3 >15m)* | `53.3 min` *(38% faster than v3)* | `~$0.011` *(vs ~$0.80–$1.20)* | **`8.4 / 10`** |
| **`codex_v5` (SecNote Full-Stack)** | `--vram-reserve 768`, `budget=2048`, `AGENTS.md` Rule 8 (no bash heredocs), 3-phase SQLite+API+UI+CLI app (660s/phase) | **0 / 20 turns (0%)** | **0** | **`28.1 – 30.9`** *(peak **36.3**)* | **`35.7%`** *(+455 experts)* | `0 / 0` *(all 3 cold phases timed out at 660s)* | `33.0 min` *(20 turns vs 108 in v4)* | `~$0.007` | **Infra: `9.0 / 10`**<br>**App: `4.2 / 10`** |

> **Cost Reality:** Local inference on an RTX 4070 Laptop (~50W GPU / ~100W total wall draw at $0.10–$0.15/kWh) costs **~$0.0003–$0.018 per benchmark run** — roughly **60x–100x cheaper** than GPT-4o or Claude 3.5/3.7 Sonnet with **100% offline privacy**, trading off cloud latency and IQ3S edge-case precision.

---

## Key Engineering Discoveries

1. **The 75% Thinking Collapse (`answer_room` Rule) & Its Fix:**  
   When `reasoning_budget_tokens` is omitted and thinking is ON, Strata auto-caps thinking at **75% of `max_tokens`** (or up to **42,512 tokens** in 64K context!). In `v1`, that caused **83.3% of calls to hit `finish_reason=length`**. Setting `"reasoning_budget_tokens": 2048` (or `2560`) in `qwen4-codex-64k.json` forces a clean `</think>` wrap-up and cut truncations to **0% across 153 consecutive calls (`v3` + `v4` + `v5`)**. Also note: Qwen4's Strata dialect maps `"medium"` directly to `"high"`.
2. **`--vram-reserve 768` Unlocked +455 GPU Experts & 30.9+ tok/s:**  
   Strata defaults to a 1536 MiB WDDM reserve on Windows (`31.2%` GPU experts). Passing `--vram-reserve 768` (auto-clamped to `1169 MiB` for the MTP drafter) lifted GPU expert residency to **`35.7%`** (`3,655` experts in 7.02 GB VRAM) and pushed sustained generation to **`28.1–30.92 tok/s`** (peaking at **`36.3 tok/s`**) at a cool **53–56°C**.
3. **Native Windows Sandbox for Codex CLI (No `danger-full-access` Needed):**  
   `sandbox_mode = "workspace-write"` silently falls back to `read-only` on Windows unless you add:
   ```toml
   [windows]
   sandbox = "unelevated"
   ```
   With this enabled, Codex CLI safely writes files and executes `python -m py_compile` / `unittest` strictly inside the workspace. Also on Windows, always pipe multiline prompts via `codex.cmd exec -` (stdin), because `.cmd` wrappers truncate multiline CLI arguments at the first newline.
4. **Eliminating IQ3S Quantization Artifacts & Turn Bloat:**  
   - **Bracket-drop `SyntaxError`s (`10+` → `5` → `0`):** Instructing *simple Python 3.10+ built-in types (`dict`, `list`)* instead of nested `typing.Dict[str, Dict[str, Any]]` completely eliminated IQ3S bracket drops.
   - **12K Repetition Loops → `0`:** Adding server-side `"sampling": {"temperature": 0.3, "top_p": 0.9, "top_k": 20, "presence_penalty": 0.4}` in `qwen4-codex-64k.json` stopped long regex enumeration loops completely.
   - **81% Turn Reduction (`108` → `20` turns):** Adding **Rule 8** in `AGENTS.md` (forbidding bash heredocs like `cat << 'EOF'` / `apply_patch << 'EOF'` in Windows PowerShell 5.1, enforcing UTF-8 writes, and batching `py_compile` + `unittest`) eliminated 180+ failed PowerShell retries.
5. **The 16GB RAM Cold-Start Bottleneck (`codex_v5` Honest Lesson):**  
   With 16GB RAM, the `10.7 GiB` PLE table remains on SSD (`7.3 GiB` RAM budget left after pinned experts). Launching 3 fresh cold `codex exec -` processes paid heavy ~9K–12K prompt-prefill latency each time (~160s/turn in Phase 1), causing all 3 `SecNote` phases to hit the 660s timeout before writing unit tests. Because `test_api.py` never ran, a live HTTP audit caught a real `sqlite3.ProgrammingError` (`ThreadingHTTPServer` sharing one default SQLite connection without `check_same_thread=False`) and a missing `commit()` — even though `db.py` was 100% SQLi-parameterized, `server.py` bound strictly to `127.0.0.1`, and `static/index.html` was 100% XSS-safe!  
   **Takeaway:** Keep a **single warm session** (`codex` interactive or `codex exec resume`) and scope each request to **1–2 files + test**.
6. **Honest Cybersecurity & Arabic Assessment:**  
   - **Cybersecurity:** Great for **100% private offline labs, study notes (8/10), triage scripts, and layered decoding** (zero false positives on `POST /auth/login 200 OK` and `v1..v2` by `v3`/`v4`), but **do not trust IQ3S zero-shot for production WAF/SIEM rules or unverified security audits** without automated tests.
   - **Arabic on IQ3S:** Single-pass bilingual outputs can leak Latin or Chinese (`空间`) subwords. A dedicated Arabic call + short self-review pass (`v3`) raised Arabic quality from `4.0–6.0/10` to **`8.5/10`** with zero mixed-script tokens.

---

## Repository Structure

```text
qwen4-strata-codex-benchmark/
├── README.md                        # English + Arabic executive summary & reproduction guide
├── LICENSE                          # MIT License
├── .gitignore
├── configs/                         # Ready-to-use, sanitized production configs (127.0.0.1 only)
│   ├── qwen4-codex-64k.json         # Strata profile (--vram-reserve 768, budget 2048, sampling, compaction cache)
│   ├── config.toml                  # Codex CLI config ([windows] sandbox = "unelevated", compact = 36000)
│   ├── AGENTS.md                    # Global project rules (Rules 1–8: PROGRESS.md, Py3.10 types, PowerShell UTF-8)
│   └── run-qwen4-codex-64k.bat      # Safe localhost-only Strata launcher (unsets STRATA_API_KEY)
├── reports/                         # Full Arabic independent audit reports for all 5 rounds
│   ├── REPORT_v1.md
│   ├── REPORT_v2.md
│   ├── REPORT_v3.md
│   ├── REPORT_CODEX_v4.md
│   └── REPORT_V5.md
├── metrics/                         # Sanitized raw benchmark telemetry JSONs (v1–codex_v5)
│   ├── metrics_v1.json
│   ├── metrics_v2.json
│   ├── metrics_v3.json
│   ├── metrics_codex_v4.json
│   └── metrics_v5.json
└── pipelines/                       # Reusable v3 agentic pipeline & benchmark specs
    ├── agent_pipeline_v3.py
    ├── plan.json
    └── plan_v5.json
```

---

## Quick Start (Safe Localhost-Only Setup)

1. **Copy Strata profile** (`configs/qwen4-codex-64k.json`) to `%LOCALAPPDATA%\Strata\launch\qwen4-codex-64k.json` and update `<USER_HOME>` / model paths (`D:\Strata\...`) to match your install. Ensure `"host": "127.0.0.1"` is preserved.
2. **Copy Codex CLI configs** (`configs/config.toml` and `configs/AGENTS.md`) to `%USERPROFILE%\.codex\`. Verify with:
   ```powershell
   codex --strict-config doctor
   ```
3. **Start Strata locally** using `configs/run-qwen4-codex-64k.bat` (unsets `STRATA_API_KEY` and binds strictly to `127.0.0.1:8080`).
4. **Run Codex CLI** interactively inside any git project folder (or pipe multiline prompts via `Get-Content prompt.txt -Raw | codex exec -`).

---

## الملخص التنفيذي بالعربية

يُوثّق هذا المستودع **5 جولات اختبار ميدانية متدرّجة (`v1` ← `codex_v5`)** لتشغيل النموذج المحلي **`qwen4-35b-a3b-compact` (كمّية `IQ3S`)** عبر محرك **Strata** وأداة **Codex CLI** على لابتوب ببطاقة **RTX 4070 (8GB VRAM) و16GB RAM**، مع تدقيق مستقل وصريح دون أي تعديل يدوي على كود النموذج:

- **تطوّر النتائج:** ارتفع التقييم العام من **`2.6 / 10` (في v1)** بسبب انقطاع 83.3% من الردود (قاعدة 75% `answer_room`) إلى **`7.0 / 10` (v2)** ثم **`8.1 / 10` (v3)** ثم **`8.4 / 10` (في `codex_v4` باستخدام Codex CLI الحقيقي، بنجاح 24/24 اختبار وبسرعة أعلى 38% من السكريبت المخصص)**.
- **تحسينات العتاد والسرعة (`codex_v5` — تقييم البنية `9.0 / 10`):** رفع خيار `--vram-reserve 768` نسبة خبراء النموذج داخل VRAM من **`31.2%` إلى `35.7%`**، فوصلت السرعة إلى **`28.1 – 30.9 tok/s` (ذروة `36.3 tok/s`)**، وخفّضت القاعدة 8 في `AGENTS.md` عدد الجولات بنسبة **81%** (`108` ← `20` جولة) مع **صفر انقطاعات وصفر أخطاء صياغة**.
- **الدرس العملي الصريح (`SecNote` في `codex_v5` — تقييم التطبيق `4.2 / 10`):** مع رام 16GB يبقى جدول `PLE` (`10.7 GiB`) على القرص، لذا فإن فتح 3 جلسات `codex exec -` باردة بمهلة 11 دقيقة لكل مرحلة تسبّب في انتهاء المهلة قبل كتابة الاختبارات، فبقي عطل تعدد خيوط SQLite (`check_same_thread=False`) ونسيان `commit()` دون اكتشاف. **القاعدة الذهبية:** احتفظ بجلسة تفاعلية دافئة واحدة (`codex` أو `codex exec resume`) واطلب ملفاً إلى ملفين مع الاختبار في كل خطوة.
- **الأمن السيبراني والتكلفة:** تكلفة الكهرباء المحلية أقل بـ **60x–100x** من واجهات السحابة مع خصوصية 100% بلا إنترنت؛ ممتاز للمختبرات التعليمية وملاحظات Obsidian والفرز الأولي، مع ضرورة التحقق الآلي/البشري دائماً قبل أي استخدام إنتاجي.
