# shadcn CLI reference

Source: the shadcn CLI documentation. Command shapes and flags can change
between CLI releases; when an option matters, confirm with
`npx shadcn@latest <command> --help` before relying on it.

## init

Initialize configuration and dependencies for an existing project, or create a
new project with `--name`.

```bash
npx shadcn@latest init
```

The `init` command installs dependencies, adds the `cn` util and configures CSS
variables for the project.

**Options**

```bash
Usage: shadcn init [options] [components...]

initialize your project and install dependencies

Arguments:
  components                 names, url or local path to component

Options:
  -t, --template <template>  the template to use. (next, vite, start, react-router, laravel, astro)
  -b, --base <base>          the component library to use. (base, radix, aria)
  -p, --preset [name]        use a preset configuration
  -y, --yes                  skip confirmation prompt. (default: true)
  -d, --defaults             use default configuration: --template=next --preset=nova (default: false)
  -f, --force                force overwrite of existing configuration. (default: false)
  -c, --cwd <cwd>            the working directory. defaults to the current directory.
  -n, --name <name>          the name for the new project.
  -s, --silent               mute output. (default: false)
  --css-variables            use css variables for theming. (default: true)
  --no-css-variables         do not use css variables for theming.
  --monorepo                 scaffold a monorepo project.
  --no-monorepo              skip the monorepo prompt.
  --rtl                      enable RTL support.
  --no-rtl                   disable RTL support.
  --pointer                  enable pointer cursor for buttons.
  --no-pointer               disable pointer cursor for buttons.
  --reinstall                re-install existing UI components.
  --no-reinstall             do not re-install existing UI components.
  -h, --help                 display help for command
```

The `create` command is an alias for `init`:

```bash
npx shadcn@latest create
```

> **This project is already initialized.** Use `info` instead of `init`.

---

## add

Add components and dependencies to the project.

```bash
npx shadcn@latest add [component]
```

**Options**

```bash
Usage: shadcn add [options] [components...]

add a component to your project

Arguments:
  components           name, url or local path to component

Options:
  -y, --yes            skip confirmation prompt. (default: false)
  -o, --overwrite      overwrite existing files. (default: false)
  -c, --cwd <cwd>      the working directory. defaults to the current directory.
  -a, --all            add all available components (default: false)
  -p, --path <path>    the path to add the component to.
  -s, --silent         mute output. (default: false)
  --dry-run            preview changes without writing files.
  --diff [path]        show diff for a file.
  --view [path]        view file contents.
  -h, --help           display help for command
```

Prefer `--dry-run` before adding when the destination may already exist. `--yes`
does not bypass per-file overwrite prompts.

---

## apply

Apply a preset to an existing project.

```bash
npx shadcn@latest apply a2r6bw
```

Apply only the theme or fonts from a preset without reinstalling UI components:

```bash
npx shadcn@latest apply a2r6bw --only theme
```

Supported values for `--only` are `theme` and `font`.

**Options**

```bash
Usage: shadcn apply [options] [preset]

apply a preset to an existing project

Arguments:
  preset             the preset to apply

Options:
  --preset <preset>  preset configuration to apply
  --only [parts]     apply only parts of a preset: theme, font
  -y, --yes          skip confirmation prompt. (default: false)
  -c, --cwd <cwd>    the working directory. defaults to the current directory.
  -s, --silent       mute output. (default: false)
  -h, --help         display help for command
```

---

## preset

Inspect preset codes and resolve the preset for an existing project.

```bash
npx shadcn@latest preset decode a2r6bw
```

### preset decode

```bash
npx shadcn@latest preset decode a2r6bw
```

**Options**

```bash
Usage: shadcn preset decode [options] <code>

decode a preset code

Arguments:
  code        the preset code

Options:
  --json      output as JSON. (default: false)
  -h, --help  display help for command
```

### preset resolve

```bash
npx shadcn@latest preset resolve
```

The `preset info` command is an alias for `preset resolve`.

**Options**

```bash
Usage: shadcn preset resolve|info [options]

resolve the preset from your project

Options:
  -c, --cwd <cwd>  the working directory. defaults to the current directory.
  --json            output as JSON. (default: false)
  -h, --help        display help for command
```

### preset url

Print the create URL for a preset code.

```bash
npx shadcn@latest preset url a2r6bw
```

**Options**

```bash
Usage: shadcn preset url [options] <code>

get the create URL for a preset code

Arguments:
  code        the preset code

Options:
  -h, --help  display help for command
```

### preset open

Open a preset code in the browser.

```bash
npx shadcn@latest preset open a2r6bw
```

**Options**

```bash
Usage: shadcn preset open [options] <code>

open a preset code in the browser

Arguments:
  code        the preset code

Options:
  -h, --help  display help for command
```

---

## view

View items from the registry before installing them.

```bash
npx shadcn@latest view [item]
```

View multiple items at once:

```bash
npx shadcn@latest view button card dialog
```

Or view items from namespaced registries:

```bash
npx shadcn@latest view @acme/auth @v0/dashboard
```

**Options**

```bash
Usage: shadcn view [options] <items...>

view items from the registry

Arguments:
  items            the item names or URLs to view

Options:
  -c, --cwd <cwd>  the working directory. defaults to the current directory.
  -h, --help       display help for command
```

---

## search

Search for items from registries.

```bash
npx shadcn@latest search [registry]
```

Search with a query:

```bash
npx shadcn@latest search @shadcn -q "button"
```

Search multiple registries at once:

```bash
npx shadcn@latest search @shadcn @v0 @acme
```

The `list` command is an alias for `search`.

**Options**

```bash
Usage: shadcn search|list [options] <registries...>

search items from registries

Arguments:
  registries             the registry names or urls to search items from. Names
                         must be prefixed with @.

Options:
  -c, --cwd <cwd>        the working directory. defaults to the current directory.
  -q, --query <query>    query string
  -l, --limit <number>   maximum number of items to display per registry (default: "100")
  -o, --offset <number>  number of items to skip (default: "0")
  -h, --help             display help for command
```

---

## build

Generate the registry JSON files.

```bash
npx shadcn@latest build
```

This command reads the `registry.json` file and generates the registry JSON
files in the `public/r` directory.

**Options**

```bash
Usage: shadcn build [options] [registry]

build components for a shadcn registry

Arguments:
  registry           path to registry.json file (default: "./registry.json")

Options:
  -o, --output <path>  destination directory for json files (default: "./public/r")
  -c, --cwd <cwd>      the working directory. defaults to the current directory.
  -h, --help           display help for command
```

To customize the output directory, use the `--output` option.

```bash
npx shadcn@latest build --output ./public/registry
```

---

## docs

Fetch documentation and API references for components.

```bash
npx shadcn@latest docs [component]
```

**Options**

```bash
Usage: shadcn docs [options] [component]

fetch documentation and API references for components

Arguments:
  component        the component to get docs for

Options:
  -c, --cwd <cwd>  the working directory. defaults to the current directory.
  -b, --base <base>  the base to use: base, radix, or aria. defaults to project base.
  --json           output as JSON. (default: false)
  -h, --help       display help for command
```

---

## info

Get information about the project.

```bash
npx shadcn@latest info
```

**Options**

```bash
Usage: shadcn info [options]

get information about the project

Options:
  -c, --cwd <cwd>  the working directory. defaults to the current directory.
  --json            output as JSON. (default: false)
  -h, --help        display help for command
```

---

## migrate

Run migrations on the project.

```bash
npx shadcn@latest migrate [migration]
```

**Available Migrations**

| Migration    | Description                                             |
| ------------ | ------------------------------------------------------- |
| `cn`         | Migrate `clsx` and `tailwind-merge` to `cn`.            |
| `icons`      | Migrate UI components to a different icon library.      |
| `base-color` | Migrate the theme to a different base color.            |
| `radix`      | Migrate to radix-ui.                                    |
| `rtl`        | Migrate components to support RTL (right-to-left).       |

**Options**

```bash
Usage: shadcn migrate [options] [migration] [path]

run a migration.

Arguments:
  migration        the migration to run.
  path             optional path or glob pattern to migrate.

Options:
  -c, --cwd <cwd>  the working directory. defaults to the current directory.
  -l, --list       list all migrations. (default: false)
  -y, --yes        skip confirmation prompt. (default: false)
  -f, --from <name>  the base color or icon library to migrate from.
  -t, --to <name>    the base color or icon library to migrate to.
  -h, --help       display help for command
```

> This project must not run `migrate radix`; it uses Base UI.

### migrate cn

The `cn` migration replaces `clsx`, `tailwind-merge` and `cnfast` with
[`cn`](https://github.com/shadcn-ui/cn).

```bash
npx shadcn@latest migrate cn
```

Unlike the other migrations, `migrate cn` does not require a `components.json`
file. It can run in any JavaScript or TypeScript package using Tailwind CSS v4.

This will:

1. Rewrite imports from `clsx`, `clsx/lite`, `tailwind-merge` and `cnfast`.
2. Replace `twMerge(clsx(...))` compositions with direct `cn(...)` calls.
3. Replace the standard shadcn utility with a direct re-export.
4. Install `cn` and remove the old packages when no references remain.

**Before**

```tsx
import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}
```

**After**

```tsx
export { cn } from "cn"
```

The migration also preserves separate APIs when they are used independently:

```diff
- import { clsx } from "clsx"
- import { twMerge } from "tailwind-merge"
+ import { clsx, twMerge } from "cn"
```

Because `cnfast` has the same root API, its module specifiers are replaced
directly:

```diff
- import { cn } from "cnfast"
+ import { cn } from "cn"
```

Custom configuration APIs are moved to `cn/config`. Existing local names are
preserved when an export was renamed:

```diff
- import { createTailwindMerge, getDefaultConfig } from "tailwind-merge"
+ import {
+   createTwMerge as createTailwindMerge,
+   defaultConfig as getDefaultConfig,
+ } from "cn/config"
```

> The `cn` merge engine supports Tailwind CSS v4, like `tailwind-merge` v3.
> Projects using Tailwind CSS v3 should continue using `tailwind-merge` v2. A
> `clsx`-only migration is safe in a Tailwind CSS v3 project.

**Migrate specific files**

```bash
# Migrate a specific file.
npx shadcn@latest migrate cn src/lib/utils.ts

# Migrate files matching a glob pattern.
npx shadcn@latest migrate cn "src/**/*.{ts,tsx}"
```

Scoped migrations install `cn` but keep `clsx`, `tailwind-merge` and `cnfast`
in `package.json`, because files outside the selected path may still use them.

The command leaves unsupported imports unchanged and reports them for manual
review. This includes `experimentalParseClassName`, namespace imports, dynamic
import shapes, direct calls to `validators` and variadic `createTailwindMerge`
calls that cannot be migrated safely. An old dependency is retained whenever
one of its references remains.

---

### migrate icons

The `icons` migration moves components from one icon library to another.

```bash
npx shadcn@latest migrate icons
```

This will prompt for the source and target libraries, rewrite icon imports and
JSX usage in the `ui` directory, install the target library and update
`iconLibrary` in `components.json` so future `shadcn add` installs use the new
library.

Supported libraries: `lucide`, `tabler`, `hugeicons`, `phosphor`, `remixicon`
and `radix` (legacy).

**Non-interactive**

```bash
npx shadcn@latest migrate icons --from lucide --to phosphor --yes
```

**Migrate specific files**

Scoped runs do not update `components.json`.

```bash
# Migrate a specific file.
npx shadcn@latest migrate icons src/components/ui/button.tsx --from lucide --to tabler

# Migrate files matching a glob pattern.
npx shadcn@latest migrate icons "src/components/**" --from lucide --to tabler
```

Icons without an equivalent in the target library are left untouched and
reported at the end of the migration.

---

### migrate base-color

The `base-color` migration switches the theme from one base color to another.

```bash
npx shadcn@latest migrate base-color
```

This will prompt for the source and target base colors, rewrite the theme CSS
variables and update `baseColor` so future `npx shadcn add` installs use the
new base color.

Supported base colors: `neutral`, `zinc`, `stone`, `mauve`, `olive`, `mist`
and `taupe`.

**Non-interactive**

```bash
npx shadcn@latest migrate base-color --to zinc --yes
```

Theme tokens that no longer match the source base color are left untouched and
reported at the end of the migration.

---

### migrate rtl

The `rtl` migration transforms components to support RTL languages.

```bash
npx shadcn@latest migrate rtl
```

This will:

1. Update `components.json` to set `rtl: true`.
2. Transform physical CSS properties to logical equivalents
   (e.g., `ml-4` → `ms-4`, `text-left` → `text-start`).
3. Add `rtl:` variants where needed
   (e.g., `space-x-4` → `space-x-4 rtl:space-x-reverse`).

**Migrate specific files**

```bash
npx shadcn@latest migrate rtl src/components/ui/button.tsx
npx shadcn@latest migrate rtl "src/components/ui/**"
```

---

### migrate radix

Updates imports from individual `@radix-ui/react-*` packages to the unified
`radix-ui` package.

```bash
npx shadcn@latest migrate radix
```

> **Forbidden here.** This project uses Base UI; do not run this migration.

---

## eject

When `init` runs, shadcn adds `@import "shadcn/tailwind.css"` to the global CSS
file. This import provides shared Tailwind v4 utilities such as custom variants
(`data-open:`, `data-closed:`, etc.) and accordion animations.

Use the `eject` command to inline `shadcn/tailwind.css` into the global CSS
file and remove the `shadcn` dependency from the project.

> This action is irreversible. After ejecting, future shadcn CLI updates to
> `shadcn/tailwind.css` will not apply automatically.

```bash
npx shadcn@latest eject
```

**Options**

```bash
Usage: shadcn eject [options]

inline shadcn/tailwind.css and remove the shadcn dependency

Options:
  -c, --cwd <cwd>  the working directory. defaults to the current directory.
  -y, --yes        skip confirmation prompt. (default: false)
  -s, --silent     mute output. (default: false)
  -h, --help       display help for command
```

> Do not run `eject` unless the user explicitly accepts the irreversible
> trade-off.
