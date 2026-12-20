# Assets

The logo of astilbe and the social preview of the repository, with the scripts that draw them.

| File | What |
| --- | --- |
| `logo.svg`, `logo.png` | the mark: a plume of small round flowers in three tiers on a stem between two strap leaves, the flower at the tip pale as on the plant. Each flower stands for one vector of a multi-vector model, one per token |
| `wordmark.svg`, `wordmark-dark.svg` | the mark with the word "astilbe" beside it, for a light and for a dark ground. On GitHub the README shows the one for the light or dark theme; elsewhere it shows the light one |
| `social-preview.svg`, `social-preview.png` | 1280 x 640, for the repository's social preview |
| `../docs/assets/logo.svg`, `../docs/assets/favicon.svg` | the mark in the documentation: white on the coloured header, and the coloured mark as the favicon, lighter under a dark colour scheme |
| `scripts/mark.py`, `scripts/letters.py` | the mark and the letters as SVG elements |
| `scripts/make_logo.py`, `scripts/make_wordmark.py`, `scripts/make_social_preview.py` | write the SVG files; the PNG files are rendered from them |
| `scripts/output.py` | the command line the three scripts share |

To draw them again (the line of text in the preview needs the Inter font installed):

```bash
python assets/scripts/make_logo.py --force assets/logo.svg
python assets/scripts/make_logo.py --white --force docs/assets/logo.svg
python assets/scripts/make_logo.py --adaptive --force docs/assets/favicon.svg
python assets/scripts/make_wordmark.py --force assets/wordmark.svg
python assets/scripts/make_wordmark.py --dark --force assets/wordmark-dark.svg
python assets/scripts/make_social_preview.py --force assets/social-preview.svg
rsvg-convert -w 512 -h 512 assets/logo.svg -o assets/logo.png
rsvg-convert -w 1280 -h 640 assets/social-preview.svg -o assets/social-preview.png
```

The scripts and the letters `a`, `s` and `i` come from the assets of [muscari](https://github.com/tkhshtsh0917/muscari), a sibling project; `t`, `l`, `b` and `e` and the mark were drawn for astilbe. The letters are outlines, so no font is needed to show the wordmark. They are under the same license as the code.
