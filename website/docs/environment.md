# Target Environment & Toolchain

- **Primary OS:** Windows 10/11 (x86_64)
- **Target CI Platforms:** Linux (`ubuntu-latest`), Windows (`windows-latest`), macOS (`macos-latest`)
- **Primary Development CPU:** AMD Ryzen 7 7435HS
- **Primary Development GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`wgpu` Vulkan / DX12 / OpenGL backends)
- **Rust Edition:** 2021 (`resolver = "2"`), pinned toolchain `1.98.1` (`rust-toolchain.toml` + `rust-version = "1.98.1"`)
- **Required Components:** `rustc`, `cargo`, `rustfmt`, `clippy`, `rust-analyzer`
