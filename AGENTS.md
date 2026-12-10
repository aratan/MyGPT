# AGENTS.md — Modular Rust & Low-VRAM Execution Protocol

## 1. Core Architecture & File Budget
- **Strict Size Limit:** Every `.rs` file MUST stay between **15 and 300 lines** (target: 80–220 lines).
- **Auto-Split Rule:** Before editing, check line count (`wc -l <file>`). If adding code will exceed 250 lines, split the logic into focused submodules first. Never create monoliths.
- **Single Source of Truth (`src/contracts.rs`):** All shared `struct`, `enum`, `trait`, `type` aliases, error types, and public function signatures MUST live in `src/contracts.rs` (or `src/contracts/mod.rs`).

## 2. Mandatory Workflow (Execute in Order)
1. **Contract First:** Always read `src/contracts.rs` before writing or modifying any module. Never invent types, fields, or signatures that contradict `src/contracts.rs`. If a new interface is needed, update `src/contracts.rs` FIRST and run `cargo check` before implementing consumers.
2. **Minimal Context Window:** Read ONLY `src/contracts.rs` and the single target `.rs` file you are modifying. Do not load unrelated modules.
3. **Full File Output (No Placeholders):** When writing a file under 300 lines, output the complete, compilable file. **STRICTLY FORBIDDEN:** `// ... rest of code`, `// TODO: implement`, or truncating existing functions.
4. **Compile & Verify Loop:** After EVERY file edit, run:
   `cargo check --message-format=short`
5. **Error Circuit Breaker:** Fix compiler errors strictly within the edited file or `src/contracts.rs`. If `cargo check` still fails after **2 attempts** on the same error, STOP immediately, summarize the exact type/borrow conflict, and ask the user.

## 3. Rust Coding Constraints
- **Explicit Error Handling:** Use typed errors (`thiserror` or custom enums in `contracts.rs`). Never use `.unwrap()` or `.expect()` in production paths outside tests.
- **Zero Warnings:** Resolve unused imports or dead code before finishing a task.
- **Minimal Diffs:** Do not refactor working logic outside the requested scope.
