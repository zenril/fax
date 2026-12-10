# fax

Type anything and it's set large, black on white, by a neural network trained on about 2,300 fonts. It covers every printable ASCII character: A–Z, a–z, 0–9 and the punctuation on a keyboard. Moving the mouse travels across a 2D map of letterforms:

- **Centre:** Arial, standing in for Helvetica.
- **Further out:** fonts that differ more from Arial.
- **Between and beyond the real fonts:** points decode to letterforms that don't exist.

Click to lock a point, then **compile & download font** to get that point as a real `.otf` file you can install.

Live at **https://fax.org.nz**

| Input | Action |
|---|---|
| type | change the text (starts as "fax"); Enter for a new line |
| move | travel through the font space |
| click / Esc | lock or unlock the current point |
| compile & download font | build the locked point into an OpenType font (all 94 glyphs plus space) |
| follow · drift · rapid | follow the mouse · drift on its own · rapid jumps through real fonts |
| random · centre · hide | glide to a random real font · back to Arial · hide the captions |
| `?text=Hello` `?mode=drift` `?z=0.3,-0.5` `?font=Georgia` `?ui=0` | start somewhere specific |

## Layout

```
site/              the website (static, no build step)
  index.html       page, typing, layout, modes, lock and download
  fontspace.js     runs the model: trunk in JS, dense + conv layers as WebGL2 passes over a stack of glyphs, SDF rendering
  compile.js       point -> .otf: traces each glyph's distance field, fits cubic outlines, writes the font with opentype.js
  model.json       settings, font names and 2D positions, tensor index
  model.bin        trained weights (int8 with float16 scales, ~12 MB)
  vendor/          opentype.js 1.3.4 (MIT)
worker/index.js    Cloudflare Worker: serves site/, redirects www to the bare domain
wrangler.jsonc     Cloudflare config (custom domains fax.org.nz and www.fax.org.nz)
tools/             data and training scripts (Python)
```

## How the model is made

1. **`tools/fonts_get.py`**: downloads every Latin Google Fonts family, subset to printable ASCII. It takes the regular, lightest, heaviest and italic styles into `fontsrc/ascii/`.
2. **`tools/fonts_sdf.py`**: rasterises all 94 glyphs from every font, plus the fonts installed on Windows, into 96×112 signed-distance cells. It uses fontTools outlines, a matplotlib rasteriser and an exact distance transform. Each glyph is scaled to the same x-height and baseline and centred on its ink. Spacing (side bearings) and the space width are recorded too. Missing or clipped glyphs are masked out. Output: `tools/fontdata_sdf.npy` (2.4 GB, uint8) and `tools/fontdata.npz`.
3. **`tools/fonts_train.py`**: drops texture, pattern and hairline fonts, then trains a variational auto-decoder (`tools/fontmodel.py`).
   - Every font owns a learned 2D code. Arial is pinned at the origin. Each font's distance from the origin is tied to how far its glyphs are from Arial's, spread evenly over a disc.
   - The decoder takes a 2D point and a glyph. A shared trunk turns the point (with Fourier features) into a style vector. A glyph embedding joins it, and dense layers and four transposed convolutions produce that glyph's distance field and spacing. Because every glyph shares the decoder, adding punctuation costs only an embedding row and a small bias map each.
   - Losses: weighted L1 on the distance field, a gradient-matching term for smooth edges, spacing MSE and the radius tie. Codes are trained with annealed noise so the space between fonts decodes cleanly. Weights are an EMA. Mixed precision (bf16).
   - 200k steps of 384 glyphs take about 1½ hours on an RTX 3080. Writes `site/model.json` and `site/model.bin`.
4. Checking:
   - **`tools/fonts_viz.py`**: contact sheets of the space.
   - **`tools/shot.sh`**: a headless Chrome screenshot of the site.
   - **`tools/test_compile.sh`**: compiles fonts headlessly.
   - **`tools/otf_proof.py`**: a proof sheet of a compiled `.otf`.

Requirements: Python 3 with torch, numpy, scipy, fontTools, matplotlib and Pillow.

## Deploy

```
npx wrangler login     # once
npx wrangler deploy
```

The `fax.org.nz` zone must be in the same Cloudflare account. The Worker claims both custom domains and answers `www.` with a 301 to the bare domain.
