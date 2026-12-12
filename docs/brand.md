# Brand

sbmlsim is one of five products which share one visual language: Voxstrata, Voxstrata Viewer, sbmlsim, sbmlsim-core and sbmlsim-web. Each has a mark drawn on the same field of 15 x 15 units, a lowercase wordmark in JetBrains Mono, the same palette and the same app icon tile. The products differ in structure, not in colour. The files of this page are in `docs/images/brand/` of the repository.

## The mark

<div class="brand-board">
<figure class="brand-ground--light"><img src="../images/brand/mark.svg" width="128" height="128" alt="The mark on a light ground"><figcaption>mark.svg, 128 px</figcaption></figure>
<figure class="brand-ground--dark"><img src="../images/brand/mark-dark.svg" width="128" height="128" alt="The mark on a dark ground"><figcaption>mark-dark.svg, 128 px</figcaption></figure>
<figure class="brand-ground--light"><span class="brand-row"><img src="../images/brand/favicon-32x32.png" width="32" height="32" alt="The favicon at 32 px"><img src="../images/brand/favicon-16x16.png" width="16" height="16" alt="The favicon at 16 px"></span><figcaption>favicon, 32 and 16 px</figcaption></figure>
<figure class="brand-ground--light"><img src="../images/brand/apple-touch-icon.png" width="90" height="90" alt="The app icon on the graphite tile"><figcaption>app icon on the tile</figcaption></figure>
</div>

The mark of sbmlsim is an abacus. Four rods carry level-1 beads: the counted beads in graphite on the left, the rest in slate on the right. Each rod has one open slot, at columns 1, 3, 2 and 1 from top to bottom, so the slots rise, peak and decay like a pharmacokinetic time course. The rod showing through each slot is vermilion, the one accent of the mark.

Every mark of the family is a field of 15 x 15 units of square cells in three levels: a coarse cell of 7 units, level-1 cells of 3 units and level-2 voxels of 1 unit, with a gap of 1 unit at every level. The levels take the colours `voxel-0` (ink), `voxel-1` (ink-muted) and `voxel-2` (accent). The mark has one vermilion element and reads in one colour too, since its levels differ in size.

Draw the mark at multiples of 16 px (16, 32, 64 or 128 px), where its edges fall on whole pixels. The smallest mark is 16 px. The favicons use a geometry snapped to 16 px, and `favicon.svg` follows the colour scheme of the browser.

## Lockups

<div class="brand-board brand-board--wide">
<figure class="brand-ground--light"><img src="../images/brand/logo.svg" width="304" height="96" alt="The lockup on a light ground"><figcaption>logo.svg</figcaption></figure>
<figure class="brand-ground--dark"><img src="../images/brand/logo-dark.svg" width="304" height="96" alt="The lockup on a dark ground"><figcaption>logo-dark.svg</figcaption></figure>
</div>

The lockup is the mark followed by the wordmark `sbmlsim`, set in JetBrains Mono Medium and converted to outlines. Use `logo.svg` on light grounds, `logo-dark.svg` on dark grounds and `logo-mono.svg`, drawn in `currentColor`, in one colour.

Keep a clear space of 4 field units, a quarter of the mark, around a lockup; the files include it. The smallest lockup has a mark of 20 px.

## The family

<div class="brand-family" markdown>

| Product | Mark | Structure | Vermilion | Lockup |
| --- | --- | --- | --- | --- |
| Voxstrata | ![Voxstrata](images/brand/family/voxstrata.svg#only-light){ width="32" height="32" }![Voxstrata](images/brand/family/voxstrata-dark.svg#only-dark){ width="32" height="32" } | Refinement grid: a coarse cell, level-1 cells and one corner of voxels | the level-2 voxels | `voxstrata` |
| Voxstrata Viewer | ![Voxstrata Viewer](images/brand/family/voxstrata-viewer.svg#only-light){ width="32" height="32" }![Voxstrata Viewer](images/brand/family/voxstrata-viewer-dark.svg#only-dark){ width="32" height="32" } | Refinement grid; the coarse cell is a lens disc | the lens | `voxstrata viewer` |
| **sbmlsim** | ![sbmlsim](images/brand/family/sbmlsim.svg#only-light){ width="32" height="32" }![sbmlsim](images/brand/family/sbmlsim-dark.svg#only-dark){ width="32" height="32" } | Abacus: four rods of beads | the rod in the open slots, stepping like a time course | `sbmlsim` |
| sbmlsim-core | ![sbmlsim-core](images/brand/family/sbmlsim-core.svg#only-light){ width="32" height="32" }![sbmlsim-core](images/brand/family/sbmlsim-core-dark.svg#only-dark){ width="32" height="32" } | Abacus on three rods; the bottom rod is a die edge with pins | the pins | `sbmlsim core` |
| sbmlsim-web | ![sbmlsim-web](images/brand/family/sbmlsim-web.svg#only-light){ width="32" height="32" }![sbmlsim-web](images/brand/family/sbmlsim-web-dark.svg#only-dark){ width="32" height="32" } | Abacus on three rods; the top rod is window chrome | the three controls | `sbmlsim web` |

</div>

The two families differ in structure: Voxstrata refines a field in space, and sbmlsim counts along rods in time. Within a family, a variant changes one element and moves the vermilion to it.

## Palette

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `canvas` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #f7f7f5"></span><code>#f7f7f5</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #121416"></span><code>#121416</code></span> | Page background |
| `surface` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #ffffff"></span><code>#ffffff</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #1b1e21"></span><code>#1b1e21</code></span> | Panels, cards and code blocks on canvas |
| `rule` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #d6d9dc"></span><code>#d6d9dc</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #2e3338"></span><code>#2e3338</code></span> | Hairline dividers; never the only border of a control |
| `ink` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #1d2024"></span><code>#1d2024</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #eceef0"></span><code>#eceef0</code></span> | Text, headings, the wordmark and the one-colour mark (15.2:1 on canvas light, 15.9:1 dark) |
| `ink-muted` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #4a5157"></span><code>#4a5157</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #aab2b9"></span><code>#aab2b9</code></span> | Secondary text, captions and the suffix of a lockup (7.5:1 on canvas light, 8.6:1 dark) |
| `accent` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #d2462a"></span><code>#d2462a</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #e5553a"></span><code>#e5553a</code></span> | Vermilion and Ember: the one vermilion element of a mark, focus rings, link underlines, the current page and the selected item |
| `link` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #1d2024"></span><code>#1d2024</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #e5553a"></span><code>#e5553a</code></span> | Link text: ink with an accent underline in light, Ember in dark (5.0:1 on canvas) |
| `tile` | <span class="brand-color"><span class="brand-swatch" style="--swatch: #1d2024"></span><code>#1d2024</code></span> | <span class="brand-color"><span class="brand-swatch" style="--swatch: #1d2024"></span><code>#1d2024</code></span> | The one ground of app icons and social cards, and the theme colour of the manifest |

Vermilion is a signal and not a surface:

- one vermilion element per mark, covering 1 to 17 % of its area
- in interfaces it marks focus, link underlines, the current page or time point and the selected item
- no small text in it on light grounds, and no text on it
- no second accent: the products never differ by colour, and indigo, blue-purple and gradients are not used

Body text in ink and captions in ink-muted hold a contrast of 4.5:1 or more on canvas and surface in both themes. Corners are square; inputs and buttons take 2 px, and tooltips and menus at most 4 px.

## Type

<p class="brand-sample brand-sample--display">sbmlsim</p>
<p class="brand-sample brand-sample--text">Simulation experiments with units</p>
<p class="brand-sample brand-sample--code">t = 12.5 min</p>

<div class="brand-type" markdown>

| Style | Font | Size / line | Weight | Use |
| --- | --- | --- | --- | --- |
| display | JetBrains Mono | 40 / 44 px | 500 | Wordmark-sized text, page titles |
| h1 | Public Sans | 28 / 34 px | 600 | Page headings |
| h2 | Public Sans | 20 / 28 px | 600 | Section headings |
| body | Public Sans | 16 / 24 px | 400 | Body text in ink |
| small | Public Sans | 14 / 20 px | 400 | Captions and secondary text in ink-muted |
| code | JetBrains Mono | 14 / 20 px | 400 | Code blocks and inline code on surface |
| label | JetBrains Mono | 12 / 16 px | 500 | Axis ticks, readouts and units |

</div>

[Public Sans](https://github.com/uswds/public-sans) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) are both under the [SIL Open Font License 1.1](https://openfontlicense.org). This site serves them itself from `docs/stylesheets/fonts/`, with their licences, and loads no font from a third party.

## Downloads

| File | Light | Dark | One colour |
| --- | --- | --- | --- |
| Lockup, SVG | [logo.svg](images/brand/logo.svg) | [logo-dark.svg](images/brand/logo-dark.svg) | [logo-mono.svg](images/brand/logo-mono.svg) |
| Mark, SVG | [mark.svg](images/brand/mark.svg) | [mark-dark.svg](images/brand/mark-dark.svg) | [mark-mono.svg](images/brand/mark-mono.svg) |

- favicon: [favicon.svg](images/brand/favicon.svg), which follows the colour scheme, [favicon.ico](images/brand/favicon.ico) with 16, 32 and 48 px, and PNG at [16 px](images/brand/favicon-16x16.png) and [32 px](images/brand/favicon-32x32.png)
- app icons on the tile: [apple-touch-icon.png](images/brand/apple-touch-icon.png) (180 px), [android-chrome-192x192.png](images/brand/android-chrome-192x192.png) and [android-chrome-512x512.png](images/brand/android-chrome-512x512.png)
- web manifest: [site.webmanifest](site.webmanifest)

The wordmark is a derived artwork of JetBrains Mono, and the symbol is original geometry which uses no font: see the [licence note](images/brand/LICENSE-NOTE.txt).
