# Status

Last updated: 30 December 2026

## Done

- The scoring rule in Python and in JavaScript. Both give the same numbers on six regions, for two sources and two rules.
- One small network for tissue and cells, trained on the CPU, exported to a 17 MB file that runs in the browser.
- Test on 35 patients from three hospitals held out of everything else, and on 44 slides from two European laboratories.
- A simple rival without learning, and swap tests that show which step causes the error.
- Two ranges for each answer, and a check of whether they hold.
- A side experiment: training on 22 local slides.
- Lesson and sources. An independent review of code and text.

## Known problems

- **It fails on slides from other laboratories** (ICC 0.23). It calls fat, glass and normal tissue stroma, and it finds the cells less well. The page says so.
- It reads about 5.5 points too high on the held-out hospitals, partly because the labels miss real TILs.
- It does not separate invasive from in-situ or normal glands, so it cannot follow that part of the guideline.
- The interval for one patient is wide: about 30 points at the middle.

## Not tested

- Against a pathologist's own TIL percentage, or against patient outcome.
- On whole slides, or on any cancer other than breast.
- **The finished page in a real browser.** An earlier version was opened in a browser engine during development, and its answer for an uploaded image
  matched Python. The final version was checked only by its tests, which run the real page code without drawing it. Please look at it once before deploying.
- Safari and Firefox. Deployed at https://digital-pathology-til.vercel.app.

## Tried and left out

- Calling very bright pixels "glass" and counting only stroma near tumor. Neither helped on the European slides (`results/simple_fixes.json`).
- The network trained on European slides is not shipped. It is still weak (ICC 0.36), and the license of that data does not allow commercial use.

## Next steps, best first

1. Train on images that include fat, normal breast and glass, from a source with an open license.
2. Ask the HTT project for access to its images (it needs an account and a request by email). Then the program can be compared with 30 readers directly.
3. Match the percentage to pathologists' readings, so that it can be read against published cut-offs.
