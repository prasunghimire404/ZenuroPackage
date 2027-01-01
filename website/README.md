# Zenuro Website

The official documentation and project website for [Zenuro](https://github.com/prasunghimire404/Zenuro), a modular Rust machine learning framework.

## Local development

Requirements: [Bun](https://bun.sh/) and Git.

```sh
bun install --frozen-lockfile
bun run dev
```

Create a static production build with the GitHub Pages base path:

```sh
BASE_PATH=/Zenuro bun run build
```

The generated site is written to `out/`. The GitHub Actions workflow deploys it to GitHub Pages when changes are pushed to `main`.
