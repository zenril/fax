# fax

The word "fax", black on white, drawn live in the browser by a small neural network trained on about 2,000 fonts. Moving the mouse travels across a 2D map of letterforms:

- **Centre:** Arial, standing in for Helvetica.
- **Further out:** fonts that differ more from Arial.
- **Between and beyond the real fonts:** points decode to letterforms that don't exist.

Live at **https://fax.org.nz**

| Input | Action |
|---|---|
| move / drag | travel through the font space |
| M | mode: follow the mouse · drift on its own · rapid jumps through real fonts |
| space | glide to a random real font |
| C | back to the centre (Arial) |
| click | lock / unlock the position |
| H | hide the captions |
| `?mode=drift` `?z=0.3,-0.5` `?font=Georgia` `?ui=0` | start somewhere specific |

## Layout

```
site/            the website (static, no build step)
  index.html     page, input and modes
  fontspace.js   runs the model: dense layers in JS, convolutions as WebGL2 passes, SDF rendering
  model.js       trained weights (int8) and the 2D position + name of every font
worker/index.js  Cloudflare Worker: serves site/, redirects www to the bare domain
wrangler.jsonc   Cloudflare config (custom domains fax.org.nz and www.fax.org.nz)
tools/           data and training scripts (Python)
```

## How the model is made

1. **`tools/fonts_get.py`**: downloads every Latin Google Fonts family, subset to the glyphs f, a and x. It takes the regular, lightest, heaviest and italic styles into `fontsrc/gf/`, about 15 MB.
2. **`tools/fonts_sdf.py`**: rasterises f, a and x from every font, plus the fonts installed on Windows, into 64×96 signed-distance cells. It uses fontTools outlines, a matplotlib rasteriser and an exact distance transform. Each glyph is scaled to the same x-height and baseline and centred on its ink. Spacing (side bearings) is recorded too. Output: `tools/fontdata.npz`.
3. **`tools/fonts_train.py`**: drops texture, pattern and hairline fonts, then trains a variational auto-decoder.
   - Every font owns a learned 2D code. Arial is pinned at the origin. Each font's distance from the origin is tied to how far its glyphs are from Arial's, spread evenly over a disc.
   - The decoder maps a 2D point to three distance fields plus spacing: dense 2→256→256→6144, then four transposed convolutions.
   - Losses: weighted L1 on the distance field, a gradient-matching term for smooth edges, spacing MSE and the radius tie. Codes are trained with noise so the space between fonts decodes cleanly. Weights are an EMA.
   - Takes about 11 minutes on a GPU. Writes `site/model.js`.
4. **`tools/fonts_viz.py`**: renders a grid of the space for checking. **`tools/shot.sh`** takes a headless Chrome screenshot of the site.

Requirements: Python 3 with torch, numpy, scipy, fontTools, matplotlib and Pillow.

## Deploy

```
npx wrangler login     # once
npx wrangler deploy
```

The `fax.org.nz` zone must be in the same Cloudflare account. The Worker claims both custom domains and answers `www.` with a 301 to the bare domain.
