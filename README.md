# SURGENT project website

The project page of **SURGENT: A Benchmark for Tool-Using Agents on Cataract Surgical Videos**
(Johns Hopkins University; Wilmer Eye Institute, Johns Hopkins University). Code and data: https://github.com/Tajamul21/SURGENT

A static, single-page site: plain HTML, CSS and JavaScript modules, no build step and no external requests (fonts, images,
video clips and data are all served from this repository). It shows Figure 1 on the real operation, how the benchmark works,
the leaderboard (Tables 4, 14, 10 and 15), the paper's eight findings with their charts, an explorer of the 200-task subset with
all 17 agents side by side plus the five questions of the paper's figures that lie outside it (205 questions), the four worked
examples (Figs. 14-17), the reliability checks and the citation.

## Preview locally

```sh
cd <this folder>
python3 -m http.server 8000
# open http://localhost:8000
```

Opening `index.html` directly from the file system does not work (the page loads its data with `fetch`).
Test the other colour theme with `?theme=dark` or `?theme=light`; the default is light, and the toggle in the top bar cycles
light, dark and system.

## Edit the author settings

Everything that is still to come lives in **`data/site.json`**. A `null` value shows as an intentional "coming soon" pill. The
page reads the file at load time: replace a value and reload, no rebuild needed.

| Key | What it does |
|---|---|
| `links.paper`, `links.arxiv` | the Paper button in the top bar and the masthead links (Paper falls back to the arXiv URL) |
| `links.data` | the Data link in the masthead and the "Data release" link in the footer |
| `links.video` | adds a Video link to the masthead (optional) |
| `links.site_url` | the public URL of this site, see *Social preview* below |
| `bibtex` | the BibTeX entry; until then `bibtex_placeholder` is shown without its TODO lines, marked "preview", with Copy disabled |
| `venue` | shown under "Cite SURGENT" instead of "arXiv preprint, coming soon" (leave `null` while under review) |
| `license` | the license line in the footer ("License coming soon" while `null`) |
| `contact` | not displayed yet |

Author photos, homepages and institution logos live in **`data/people.json`**, also read at load time:

- `authors[].photo`, `photo_2x`: a `null` photo shows an initials monogram;
- `authors[].url`: a `null` homepage shows the name as plain text;
- `logos[].src`, `src_dark`: a `null` `src` shows the affiliation as text, in the masthead and in the footer.

**Johns Hopkins logo.** JHU's use-of-name policy (brand.jhu.edu) asks for written approval before the university logo is shown
on a site outside jhu.edu. Until that approval is in hand, you can show the affiliation as text: set `logos[0].src` and
`logos[0].src_dark` to `null` in `data/people.json` (no other change needed). Keep the logo box at least 222 x 68 px (the
stylesheet does).

### Social preview

Link previews need absolute URLs. Once the site is public, edit the head of `index.html`: set `og:image` and `twitter:image` to
`<site URL>/assets/og-card.png` and add `<meta property="og:url" content="<site URL>/">`.

## Publish on GitHub Pages

1. Push this folder as the root of a repository (keep `.nojekyll`).
2. On GitHub: **Settings -> Pages -> Build and deployment -> Deploy from a branch -> `main` / `(root)` -> Save**.
3. The site appears at `https://<user>.github.io/<repository>/` after a minute. All paths are relative, so a project page
   (sub-path) works as is.

## What is in here

```
index.html            the page; its frame and most of its words are written from the data files by a build script that is
                      not part of this repository: text changes there need that script or an edit of index.html by hand.
                      The explorer, the worked examples and the leaderboard read their words from data/content.json at
                      run time, and data/site.json / data/people.json are always read at run time.
assets/css/           surgent.css (design tokens, light and dark themes)
assets/js/            ES modules: main, hero (Figure 1), figure3, charts (hand-made SVG), leaderboard, explorer, cases,
                      timeline, video, theme, util
assets/fonts/         Space Grotesk (latin subset) + its SIL Open Font License
assets/video/         18 muted H.264 clips cut from the benchmark videos, with their posters
assets/frames/        still frames: explorer filmstrips and posters, the Figure 1 input-frame sprite
assets/cases/         frames of the four worked examples (paper Figs. 14-17)
assets/authors/, assets/logos/, assets/img/   photos, logos, icons
data/                 site.json, people.json (author settings); content.json (the words); benchmark.json, results.json
                      (the paper's tables); teaser.json, draft_vs_verified.json, cases.json, samples.json, media.json,
                      video.json; explorer/ (index + one file per question)
```

## Data, numbers and media

- **Numbers.** Every published number is copied from the paper's tables and figures. The explorer's per-question results and
  the per-model points behind Figure 10 are computed from the released runs; they reproduce the paper's aggregates.
- **Media.** Every surgical image and clip is a real frame, an excerpt or a time-lapse of a SURGENT benchmark video (author photos
  and the logo are credited in the footer). The videos come from three public datasets, credited on the page with their licenses:
  - Cataract-1K (Ghamsarian et al., Scientific Data 2024), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
  - Cataract-101 (Schoeffmann et al., ACM MMSys 2018), CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/
  - Cataract-LMM (Ahmadi et al., Scientific Data 2026), CC BY-NC-ND 4.0, https://creativecommons.org/licenses/by-nc-nd/4.0/

  Changes: frames and clips were cut at the stated times, cropped (burned-in hospital name and recording date on Cataract-LMM
  recordings, black borders), resized and re-encoded for this page; every file is free of metadata.
- **Fonts.** Space Grotesk, SIL Open Font License 1.1 (`assets/fonts/OFL-spacegrotesk.txt`).
- **License of this site, the data and the code:** to be announced (`license` in `data/site.json`).

## Accessibility and behaviour

Keyboard accessible throughout (tabs and steppers take the arrow keys); every video has a visible Play / Pause control, plays only
while on screen and never autoplays under *prefers-reduced-motion* or Save-Data; charts have tooltips on hover and focus and a
"Show data" table; the explorer keeps its state in the URL (`#explorer?q=KEY&left=MODEL&right=MODEL&tab=verified`) once you use it,
and links to every section (`#results`, `#leaderboard`, `#findings`, `#explorer`, `#examples`, `#reliability`, `#citation`,
`#benchmark`) open at their place. A strict Content-Security-Policy is set in the page head (only same-origin scripts, styles,
images, media, fonts and data).
