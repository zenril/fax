# fax: font space

The word "fax", black on white, drawn live by a small neural network trained on about 2,000 fonts. Moving the mouse travels across a 2D map of letterforms. Arial (standing in for Helvetica) is at the centre, and the further a font sits from the centre, the more it differs from Arial. Points between and beyond the real fonts decode to letterforms that don't exist.

Open `site/index.html` (it works from disk). M cycles the mode (follow the mouse / drift on its own / rapid jumps through real fonts), space jumps to a random font, C goes to the centre, click locks the position and H hides the captions. URL parameters: `?mode=drift`, `?z=0.3,-0.5`, `?font=Georgia`, `?ui=0`.

Pipeline (in `tools/`):
1. `fonts_get.py`: downloads Google Fonts families subset to f, a and x (regular, lightest, heaviest and italic) into `fontsrc/gf/`.
2. `fonts_sdf.py`: renders f, a and x from every font (plus installed Windows fonts) into 64x96 signed-distance cells, with the x-height normalised and the baseline fixed. It also records spacing.
3. `fonts_train.py`: drops texture and hairline fonts, then trains a variational auto-decoder. Each font gets a learned 2D code; Arial is pinned at the origin, and the radius is tied to how far a font is from Arial. The decoder is dense layers into four transposed convolutions. Training takes about 11 minutes on the GPU. It exports `site/model.js` (int8, about 3 MB).
4. `site/fontspace.js`: runs the dense layers in JS and the convolutions as WebGL2 passes, then draws the three cells with B-spline sampling.

`fonts_viz.py` renders a grid of the space for checking.

---

The earlier handwritten-paint version is still in `web/` and described below.

# fax

A big, hand-painted "fax" that is different on every page load. The handwriting comes from a small generative model trained on the samples in `fax samples.png`, and it runs entirely in the browser.

Open `web/index.html` (it works straight from disk, no server needed).

| Input | Action |
|---|---|
| click / space | new fax, random style |
| S | next style (same fax) |
| F | new fax, same style |
| M | morph: walk continuously through the model's latent space |
| R | rapid: a new fax every 140 ms |
| `?seed=123` | reproduce a specific fax |
| `?style=neon` | start in a given style |
| `?instant` | skip the painting animation |

From JS: `Fax.paint({seed, styleKey, temperature, z, animate:false})`, `Fax.styles` and `Fax.generate()` (strokes only, no rendering). `Fax.setMode('morph')`.

## Pipeline

1. **`tools/segment2.py`**: rotates the photo, normalises lighting, thresholds the ink and groups it into 82 words. It writes `samples/fax_NN_mask.png` (clean ink), `samples/fax_NN_photo.png` (photo crop) and `samples/index.json`.
2. **`tools/fit.py`**: vectorises each word by fitting a 5-stroke template (f stem, f crossbar, a, x stroke 1, x stroke 2; 84 points) to the ink skeleton. It fits a per-letter affine first, then refines the points freely with a smoothness prior. The stroke half-width at each point comes from the ink distance transform. Every sample then has the same points in the same order, which is what makes a generative model possible. Check `tools/_overlay.png` to see the fits.
3. **`tools/train.py`**: trains a VAE (8-dim latent, 192-unit ELU MLP) on 76 of the fits. Six were excluded because the ink had filled their 'a'. Training uses small random rotate/scale/shear augmentation. The script exports only the decoder, as base64 float16, to `web/model.js` (about 240 KB). `tools/_gen.png` shows samples from the model.
4. **Browser**:
   - `web/faxmodel.js` samples z ~ N(0, I), runs the decoder and smooths the strokes with Catmull-Rom. It takes under 1 ms.
   - `web/painter.js` (WebGL2) stamps the strokes as brush dabs into a float heightfield. The dabs carry bristle grooves, edge ridges, a loaded start, a dry streaky tail and two-colour streaks. The heightfield is blurred at two scales and then lit as wet gloss: sharp specular, a softbox reflection, fresnel, occlusion and a cast shadow on primed paper.

Re-run steps 2 and 3 after adding samples. `fit.py` takes about 10 minutes and `train.py` about 1 minute.

## Styles

Each load picks one of 11 looks at random, and re-rolls that look's colours, width and materials: paint, neon, chalk, stitch (embroidery), fax (thermal printout), balloon (foil), sand, fog (wiped window), collage (torn paper), blueprint and led.

The non-paint looks live in `web/styles.js`. Every look uses the same model strokes:
1. The brush dabs write per-pixel stroke data into a float G-buffer: position across and along the stroke, arc length, width, tangent, progress and stroke id.
2. A field (coverage, tube height, rim) is blurred at two scales.
3. A per-style fragment shader turns that data into the look.

To add a look, add a shader to `SHADERS` and a parameter roller to `STYLES`.
