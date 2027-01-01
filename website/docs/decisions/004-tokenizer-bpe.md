# ADR 004: Tokenizer & BPE Strategy

## Decision
Own lightweight `CharTokenizer` and `ByteTokenizer` implementations in `zenuro-tokenizer`, and wrap the Hugging Face `tokenizers` crate (configured in pure-Rust mode via `default-features = false, features = ["fancy-regex"]`) for BPE tokenization (`BpeTokenizer`).

## Rationale
- `CharTokenizer` and `ByteTokenizer` have zero external dependencies, deterministic vocabularies, and simple round-trip guarantees for character-level and byte-level language models.
- Wrapping `tokenizers` provides battle-tested BPE training and `tokenizer.json` interoperability without building a custom BPE merge trainer upfront.
- Disabling `onig` and `esaxx_fast` avoids C/C++ toolchain dependencies on Windows while keeping BPE fast and portable.
