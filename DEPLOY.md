# Deploy to Vercel

Deployed at https://digital-pathology-til.vercel.app. These are the steps for whoever does it. The free Hobby plan is for personal, non-commercial use.

1. In Vercel, choose **Add New, Project** and import this repository.
2. Set **Root Directory** to `web`.
3. Leave the other fields alone. `vercel.json` sets the install step (`npm ci --omit=dev`), the build step (`npm run build`) and the output folder (`dist`).
4. No environment variables or keys are needed.
5. Press **Deploy**.

Check afterwards:

- The page opens with "Moderate, uneven" selected and a score in the card on the right.
- Moving the square changes the score.
- "Use my own image" with one of the pictures from `web/public/data` and `0.5` micrometers per pixel gives a result in a few seconds.
  If it takes most of a minute, the two `Cross-Origin` headers from `vercel.json` are missing and the network is running on one core.

Size: about 40 MB in total. A first visit loads about 2 MB. The network (about 17 MB) and its runtime (about 12 MB) load only when
somebody uses their own image.

To try it locally first: `cd web && npm ci && npm start`, then open http://localhost:8080.
