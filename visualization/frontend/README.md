# STRATOS browser pages

TypeScript and three.js source of the pages that `stratos serve` shows.

| Page | Source | Shows |
|---|---|---|
| `index.html` | `src/main.ts`, `src/earth/`, `src/satellite/`, `src/ui/` | the live 3D simulator |
| `analysis.html` | `src/analysis.ts` | the live analysis console |
| `decision.html` | `src/decision.ts` | the decisions of the controller |
| `lab.html` | `src/lab/` | STRATOS Lab |

`src/connection/` receives the live data.

```bash
npm ci
npm run build    # writes to stratos/server/static
npm run dev      # development server on port 5173; needs `stratos serve` on port 8000
```

Images and sound in `public/` have their own terms; see [Third-party notices](../../THIRD_PARTY_NOTICES.md).
