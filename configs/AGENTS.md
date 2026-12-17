# Global Project & Context-Management Rules (Local Strata 64K)

When building or modifying multi-file projects, follow these rules strictly to avoid context bloat and maintain full project coherence across auto-compaction:

1. **Externalize Project Memory (`PROGRESS.md`):**
   - At the start of any multi-step project, create or update a concise `PROGRESS.md` (under 60 lines) in the project root with:
     - Goal & architecture (2–5 bullets)
     - File map (path -> purpose)
     - Checklist of phases (`[x]` done / `[ ]` pending)
     - Current active step & key decisions
   - Update `PROGRESS.md` after each completed phase so that if context is compacted, reading `PROGRESS.md` restores full project state immediately.

2. **Work Incrementally, One Phase at a Time:**
   - Plan first, then implement one module or feature at a time and verify it (build/lint/test) before moving on.
   - Keep explanations brief and focused on diffs and verification results.

3. **Protect the Context Window from Noise:**
   - Never print entire large files, lockfiles (`package-lock.json`, `yarn.lock`), `node_modules`, `.git`, or huge build logs.
   - Read only the specific line ranges you need, and pipe noisy command output to bounded views (e.g., first/last 50 lines).
   - Prefer targeted edits over rewriting whole files unnecessarily.

4. **Workspace-Only Boundary:**
   - Never read, write, modify, or delete any file outside the current working directory. Run all commands inside the project folder only.

5. **Python Style & Small Modular Files (IQ3S Reliability):**
   - Use simple Python 3.10+ built-in type hints (`dict`, `list`, `str | None`) — NEVER use nested `typing.Dict[str, Dict[str, Any]]` generics (prevents bracket-drop syntax errors).
   - Keep every file focused and under ~200 lines; split large pattern/data catalogs (e.g., `indicators.py`) into their own small module.

6. **Mandatory Compile-and-Test Loop:**
   - Immediately after writing or editing any `.py` file, run `python -m py_compile <file>` and fix any syntax error before moving on.
   - Generate unit tests from the project specification (expected inputs/outputs), not by copying implementation bugs.
   - Run `python -m unittest discover -s . -p "test_*.py" -v` (and any required CLI commands). When a test fails, explicitly diagnose whether the source or the test is wrong before editing.

7. **Arabic & Bilingual Writing Quality:**
   - Write Arabic sections in clean, fluent Modern Standard Arabic with zero Latin letters or English fragments mixed inside Arabic words.
   - Before finishing, re-read any Arabic section against the English section to verify exact numerical parity and ensure no inverted negations or garbled words.

8. **Windows PowerShell & Anti-Turn-Bloat:**
   - NEVER run bash heredocs (`cat << 'EOF'` or `apply_patch << 'EOF'`) in Windows PowerShell 5.1. Write complete files in ONE command per file using Python (`Path(...).write_text(..., encoding='utf-8')`, no BOM) or PowerShell single-quoted here-strings with `-Encoding UTF8`.
   - Batch `python -m py_compile <files>; python -m unittest -v` into ONE shell command per verification cycle (do not split compile and test across separate turns).
   - Limit to at most 2 self-fix attempts per failing test before simplifying the design.
   - Strictly zero Chinese/CJK characters (`\u4e00-\u9fff`) or mixed-script tokens in Arabic/Markdown output.
