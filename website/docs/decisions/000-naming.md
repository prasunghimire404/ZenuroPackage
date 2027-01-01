# ADR 000: Cargo Package Naming

## Context

Zenuro is organized as a Rust workspace with one umbrella library crate and focused crates for individual framework areas. The website and package documentation need to make the relationship between these crates clear to Rust developers searching crates.io and GitHub.

## Decision

- Use `zenuro` for the umbrella crate and `zenuro-*` for focused framework crates.
- Keep each crate’s description specific to its API and role in the framework.
- Link package documentation to the corresponding crates.io page and GitHub source.

## Rationale

The shared name makes the package family easy to discover, while focused crates let users select smaller parts of the framework when they do not need the umbrella package.
