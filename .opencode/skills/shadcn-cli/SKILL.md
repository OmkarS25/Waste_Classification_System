---
name: shadcn CLI
description: Use the shadcn CLI to initialize projects, add or view components, search registries such as ReUI and Aceternity, apply presets, and build registries. Covers init, add, apply, preset, view, search, build, docs, info, migrate, and eject.
---

# shadcn CLI

Official CLI reference for shadcn/ui. Use this skill whenever you need to
scaffold, inspect, search, install, or migrate shadcn components.

The full command reference is in [`references/cli.md`](references/cli.md). Read
it before running an unfamiliar command or when an option matters.

## Project facts

- This project (`web/`) is on **Base UI**, not Radix. Never run
  `shadcn migrate radix`.
- `components.json` style is `base-nova`, icon library is `lucide`.
- Configured registries:

  ```json
  {
    "@reui": "https://reui.io/r/{style}/{name}.json",
    "@aceternity": "https://ui.aceternity.com/registry/{name}.json",
    "@magicui": "https://magicui.design/r/{name}.json",
    "@kibo-ui": "https://kibo-ui.com/r/{name}.json"
  }
  ```

- Run CLI commands from `web/` (the directory containing `components.json`).

## Most-used workflows

### Inspect before installing

```bash
npx shadcn@latest info
npx shadcn@latest docs button
npx shadcn@latest view @reui/stepper-1
npx shadcn@latest add card --dry-run
```

### Find registry items

```bash
npx shadcn@latest search @reui -q "file upload"
npx shadcn@latest search @reui @aceternity -q "hero" -l 20
npx shadcn@latest list @magicui --offset 20
```

### Add components

```bash
# Base UI shadcn components (bare name)
npx shadcn@latest add button card badge tabs progress chart

# Registry components (namespaced)
npx shadcn@latest add @reui/c-button-11
npx shadcn@latest add @aceternity/bento-grid
```

Use `--overwrite` only when you intend to replace local edits, and
`--dry-run` first if a file may already exist.

### Initialize / presets

```bash
npx shadcn@latest init -b base -p nova -y --css-variables
npx shadcn@latest apply <preset> --only theme
npx shadcn@latest preset decode <code>
```

### Registries

```bash
npx shadcn@latest build
npx shadcn@latest build --output ./public/registry
```

## Rules of thumb

1. Search before guessing an item name.
2. `view` a registry item before adding it; registry APIs change.
3. Prefer `add --dry-run` when the destination may contain user edits.
4. Keep the project on Base UI: do not install Radix-only registry items.
5. Registry URLs may return HTML on error. If `search` reports
   `Unexpected token '<'`, the registry URL is wrong; fix `components.json`.
6. `eject` is irreversible; only run it when the user explicitly accepts it.
