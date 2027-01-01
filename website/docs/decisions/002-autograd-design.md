# ADR 002: Reverse-Mode Autograd Graph Design

## Decision
Use a dynamic reverse-mode computational DAG (`Var` wrapping `Arc<Mutex<VarInner>>`) with lazy parent links and iterative/recursive topological ordering at `backward()`, rather than a global thread-local Wengert tape.

## Rationale
- Each `Var` owns references (`Vec<Var>`) to its parent inputs and a backward closure (`BackwardFn`), so multiple independent graphs or sub-models can exist without clearing a global tape.
- Thread-local `no_grad(|| ...)` simply skips attaching parent edges and sets `requires_grad = false`.
- `detach()` creates a fresh leaf `Var` sharing tensor data without parent links.
- Wrapping in `Arc<Mutex<...>>` preserves `Send + Sync` while allowing in-place gradient accumulation (`grad += incoming`) and `zero_grad()`.
