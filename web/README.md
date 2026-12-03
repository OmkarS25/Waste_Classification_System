# EcoLens web

Next.js 16 frontend for the EcoLens waste classifier. The full project
documentation lives in the [root README](../README.md).

## Scripts

```bash
npm run dev      # start the dev server on :3000
npm run build    # production build
npm run start    # serve the production build
npm run lint     # eslint
npx tsc --noEmit # typecheck
```

## Environment

Copy `.env.example` to `.env.local`:

```bash
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
NEXT_PUBLIC_SITE_URL=http://localhost:3000
```

`NEXT_PUBLIC_API_URL` must point at the FastAPI service in [`../api`](../api).
If it is unreachable, the classifier falls back to a clearly labelled demo
distribution.

Deployment (Vercel + Hugging Face Spaces) is documented in
[`../docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md). Remember that
`NEXT_PUBLIC_API_URL` is baked in at build time, so change it in Vercel and
redeploy.

## Structure

```text
src/app/
  page.tsx              landing page
  classify/page.tsx     live classifier
  insights/page.tsx     dataset + evaluation
  model/page.tsx        model card + quickstart
  guide/page.tsx        disposal guide
src/components/
  ui/                   shadcn/ui (Base UI engine)
  reui/                 ReUI primitives (Base UI)
  landing/              landing sections
  classify/             upload, camera, result UI
  insights/             charts + gallery
  guide/                searchable guide
src/lib/
  api.ts                inference client + demo fallback
  waste-data.ts         classes, counts, metrics, guides
```

## Registries

`components.json` maps ReUI, Aceternity, Magic UI and Kibo UI. Add components
with the shadcn CLI:

```bash
npx shadcn@latest add @reui/use-file-upload @reui/icon-tile @reui/timeline @reui/stepper
npx shadcn@latest add @magicui/marquee @magicui/number-ticker
```

See [`.opencode/skills/shadcn-cli`](../.opencode/skills/shadcn-cli/SKILL.md) for
the full CLI reference stored with the project.
