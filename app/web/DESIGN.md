# BreakHis Workbench: design system (v2, "light table")

Research use only. Not for clinical diagnosis. This file is the source of truth for how the interface looks, moves and
speaks. Tokens live in `src/app/globals.css`, motion values in `src/lib/motion.ts`.

## Subject, audience, job

- **Subject.** One H&E-stained breast-tissue microscope photo in, one research answer out: benign or malignant, then
  (only if malignant) one of four carcinoma types, with a Grad-CAM map of where the model looked.
- **Audience.** The research team and their supervisor. They read many photos in a sitting, know what a patient split
  and a recall are, and must never mistake a model score for a diagnosis.
- **Primary job.** Put the photo and its answer in front of the reader, and make every number explain itself.

## Critique of v1 (what was weak)

Reviewed from the v1 screenshots (`light-01` to `light-10`, tablet and live captures) with the design-critique frame.

**Overall impression.** It worked and it was honest, but it read as a wireframe. Every region was the same flat,
hairline-bordered box on a grey-green page, so nothing led the eye, and the controls gave no sense of being pressable.

| Finding | Severity | Fix in v2 |
| --- | --- | --- |
| Three equal columns of identical bordered panels; the photo, the answer and the settings all had the same visual weight. | Critical | The photo sits in a dark, lit "stage" that is the only dark surface on the page; the answer gets the largest type on screen. |
| The answer ("Benign") sat in the middle of a long right column, below step 1 and step 2. | Critical | Answer first, then *how it was decided* as a connected two-step pipeline. |
| Controls had no affordance: flat grey segmented boxes, a black slab button, bare checkbox. | Moderate | Tactile 3D buttons, sunken tracks with raised sliding thumbs, a real switch. |
| Options were unexplained: Grad-CAM vs Grad-CAM++, heatmap target, opacity, threshold. | Moderate | Every control carries a one-line definition that changes with the selection, plus an info popover for the longer story. |
| Grey-green paper with grey panels: low separation, muddy, no accent. | Moderate | Cool near-white canvas, white raised cards, one cobalt accent for actions and focus. |
| 12 px captions everywhere and a paragraph-long heatmap legend. | Moderate | A 13 px floor for helper text, shorter copy, details moved into popovers. |
| Run details (8 rows of timing) always open and competing with the answer. | Minor | Collapsed under "Run details". |
| Empty state: a dashed rectangle and a stock upload icon. | Minor | A glass slide on a light tray, tilting under the pointer, that lifts when photos are dragged over it. |
| Tablet: the decision ended up far below a very tall photo. | Minor | The stage height is capped and the settings collapse into one row above it. |

What worked and is kept: the honesty rules and their wording, viridis with sub-0.2 clear, causal step order,
tabular numbers, the dot/diamond shapes that back up the benign/malignant colours.

## Direction

**A light table in a reading room.** The page is a bright, cool, airy work surface; instruments on it are precise,
tactile and quiet, like anodised aluminium and glass. The one dark object on the page is the stage, where the
stained slide is lit from below, because the stain is the subject and judging pink and purple needs a neutral,
dark surround. Everything else stays light and recedes.

**The memorable thing:** the photo is presented as a glass slide on the stage, with a faint specular edge and a
real shadow, and the empty state is that same slide waiting on a tray. Boldness is spent there; everything around
it is disciplined.

### Plan reviewed against generic defaults

| Default it could have drifted to | Choice here, and why |
| --- | --- |
| Cream background, high-contrast serif, terracotta accent | Cool near-white (`#F3F5F8`), not cream; the accent is cobalt, the blue of a microscope objective's colour ring, chosen because it cannot be confused with eosin pink, hematoxylin purple, benign teal or malignant crimson. |
| Dark mode with an acid accent | Light is the default and the hero; dark is a secondary toggle that reuses the same structure. |
| SaaS card kit: same radius, same grey shadow, gradient washes | Radii are hierarchical (6 chip, 10 control, 16 card, 20 stage) and concentric. Elevation has three named levels plus a bevel used only on things you press. No decorative gradients; gradients only model light on 3D surfaces. |
| ALL-CAPS eyebrows, middle-dot meta strings, monospace micro-labels, arrows on links | Sentence case, definition lists, tabular figures in the sans. |
| Fade-up on every section | One orchestrated reveal (the decision, in causal order). Everything else moves only in answer to the user. |
| React-three-fiber hero for "3D" | Considered and rejected: three.js would add ~600 kB for one illustration. The slide, tray and blocks are CSS 3D transforms and layered shadows driven by framer-motion, with a static fallback for reduced motion. |

## Colour tokens (light)

| Token | Value | Use | Contrast |
| --- | --- | --- | --- |
| `canvas` (`--paper`) | `#F3F5F8` | Page background | |
| `surface` | `#FFFFFF` | Raised cards and controls | |
| `sunken` | `#EDF0F4` | Tracks, wells, table headers | |
| `ink` | `#151B2B` | Primary text | 17.2 on white |
| `ink-2` | `#465065` | Secondary text | 8.1 on white |
| `ink-3` | `#5B6478` | Tertiary text, captions | 5.9 on white, 5.2 on sunken |
| `rule` / `rule-strong` | `#E3E7ED` / `#8C95A6` | Dividers / control outlines | control outline 3.0 on white |
| `accent` | `#2550E0` | Primary buttons, focus, selection, links | 6.4 on white; white on accent 6.4 |
| `accent-strong` / `accent-wash` | `#1B3FBF` / `#E9EEFE` | Pressed accent, selected tints | 7.2 text on wash |
| `benign` / wash | `#0B7566` / `#DCF2EE` | Benign everywhere, always with a dot | 5.6 on white, 4.8 on wash |
| `malignant` / wash | `#C0213D` / `#FCE6EA` | Malignant and subtypes, always with a diamond | 6.0 on white, 5.0 on wash |
| `caution` / wash | `#8A5300` / `#FFF2D6` | Warnings | 5.7 on wash |
| `danger` / wash | `#B42318` / `#FEE4E2` | Errors, destructive actions | 5.5 on wash |
| `stage` / `stage-ink` | `#161C2A` / `#C3CAD8` | The photo stage and its labels | 10.3 |

Dark mode keeps the same token names with lifted, desaturated values (see `globals.css`) and is never the default:
the theme script only applies dark when the reader has chosen it.

## Type

- **Instrument Sans** (400 to 700) for all interface text. A precise, slightly narrow grotesk with open apertures;
  it sets numbers with tabular figures for every changing value.
- **Instrument Serif** (400) only for the answer and page titles, like the diagnosis line of a report. Never for body.
- Scale (px / line height): 13/18 caption, 14/20 UI, 16/24 body, 18/28 lead, 22/28 title, 28/32 h2, 40/44 h1,
  56/58 answer display. Helper text never drops below 13 px. Headings use `text-wrap: balance`, prose `pretty`.

## Space, radius, elevation

- 4 px grid; component padding 12/16, card padding 20, section gaps 24/32/48.
- Radius: chip 6, control 10, card 16, stage 20; nested radii are concentric (outer = inner + padding).
- Elevation: `e1` resting card (hairline + 2 soft shadows), `e2` raised or hovered, `e3` popovers and the lifted
  slide. Pressable surfaces add a `bevel`: a top highlight and a bottom edge so they read as physical keys.

## Components with depth

| Component | Treatment |
| --- | --- |
| Buttons | Primary: cobalt with a top-lit gradient, inner highlight, darker bottom edge and coloured drop shadow; press moves it down 1 px and flattens the edge on a spring. Secondary: white key with the same bevel. Ghost: no chrome until hover. |
| Segmented controls | Sunken track; a raised white thumb slides between options on a spring (`layoutId`). Native radios underneath, so arrows and screen readers work. The selected option's definition shows below and cross-fades. |
| Switch | Sunken track, raised knob on a spring; `role="switch"`. |
| Cards | White, `e1`, 16 px radius. Model cards tilt up to 6° toward the pointer on fine pointers only. |
| Stage and slide | Dark well with an inner shadow; the photo sits on a glass slide with a specular edge and a soft cast shadow. Side by side shows two slides with synchronised zoom. |
| Upload tray | A tilted glass slide with a stained section on a light tray; it lifts and the tray glows on drag-over. |
| Decision pipeline | Step 1 and step 2 are plates on a rail. A skipped step is recessed and hatched, never hidden. |
| Architecture | Blocks are extruded (a darker base layer under each face) and connected by the same rail. |

## Motion

Tokens in `src/lib/motion.ts`: durations 0.08 / 0.18 / 0.32 / 0.6 s, `easeOut [0.22, 1, 0.36, 1]`, springs `snappy`
(controls), `gentle` (cards, markers), `instant` (popovers). `MotionConfig reducedMotion="user"` wraps the app, so
transforms are dropped for readers who ask for less motion; CSS motion is cut by the global media query.

- The decision reveals in causal order: answer, step 1 marker and counter, step 2 bars (staggered 50 ms), context.
- Probabilities count up; bars and the threshold marker grow with transforms only (`scaleX`, `x`).
- Selection moves between queue rows with a shared layout indicator; the viewer cross-fades between photos.
- Heatmap targets cross-fade; zoom and pan glide on a spring except while dragging, which tracks the pointer 1:1.
- Only `transform` and `opacity` animate. Nothing loops except the running spinner and the live-status pulse.

## Words

Sentence case, plain verbs, one job per line. Every control says what it changes:

| Control | Definition shown |
| --- | --- |
| Model | One line from the card's encoders, plus five-category and binary test accuracy with "test, mean of N patient splits". |
| Heatmaps | "Show where each step found its evidence. Off is faster." |
| Grad-CAM | "Weights each region by how strongly it raised the score." |
| Grad-CAM++ | "Spreads credit across several separate regions; often sharper." Both: "Changes the map, never the answer." |
| Map: step 1 / step 2 | "Evidence for P(malignant)." / "Evidence for the subtype; reference only when step 2 did not run." |
| View | "Heatmap laid over the photo." / "Photo and heatmap together; zoom and pan stay in sync." |
| Opacity | "How strongly the map covers the photo. It never changes the scores." |
| Threshold | "Set by the model on the server, not adjustable here." |

Honesty rules are unchanged: numbers only from the API, labelled "test, mean of N patient splits"; interim and
reference wording from `src/lib/decision.ts`; the research-use notice in the header, footer, decision panel and every
report.

## Accessibility

WCAG 2.1 AA contrast for every pair above; visible 2 px cobalt focus rings with offset; 40 px minimum hit areas
(icon buttons expand with padding); every control is a native element (radio, checkbox switch, range, button);
popovers close on Escape and outside click and return focus; colour is always paired with a shape or a word.
