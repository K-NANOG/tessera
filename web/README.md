# tessera web

The public explanation of tessera, a single page that walks the whole argument on real aging-coronal MERFISH: the perturbation sweep, the score landing, the naive interval collapsing to the spatially-valid one, the full leaderboard, and the survived-versus-died review.

## Run

```bash
npm install
npm run dev
```

The dev server prints its local URL. The build is a static site, so `npm run build` produces a fully prerendered `/`.

## Data

The charts read pre-exported JSON in `public/data`. That JSON is derived from the public aging-coronal MERFISH dataset and the canonical result CSVs. To regenerate it, place the source data and result CSVs at the repository root and run `scripts/export_data.py`.

Built with Next.js and Tailwind. There are no chart libraries; every visualization is hand-drawn SVG and canvas.
