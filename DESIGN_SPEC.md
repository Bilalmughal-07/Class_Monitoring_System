---
name: Class Monitoring Studio
colors:
  canvas_bg: '#000000'
  card_surface: '#0A0A0A'
  subtle_surface: '#1F1F1F'
  hairline_border: '#292929'
  text_primary: '#FFFFFF'
  text_muted: '#9A9A9A'
  accent_primary: '#0099FF'
  background: '#000000'
  surface: '#0A0A0A'
  surface-container: '#1F1F1F'
  outline: '#292929'
  on-surface: '#FFFFFF'
  on-surface-variant: '#9A9A9A'
  primary: '#0099FF'
  on-primary: '#000000'
typography:
  display:
    fontFamily: Geist
    fontSize: 64px
    fontWeight: '600'
    lineHeight: 0.98
    letterSpacing: -0.045em
  heading:
    fontFamily: Geist
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 1.1
    letterSpacing: -0.035em
  body:
    fontFamily: Geist
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 1.5
    letterSpacing: 0
  metadata:
    fontFamily: Geist Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 1.35
    letterSpacing: 0.01em
rounded:
  sm: 4px
  controls: 6px
  DEFAULT: 8px
  cards: 12px
  pill: 999px
spacing:
  unit: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  gutter: 20px
  workspace-max: 1360px
---

# Design System: Class Monitoring Studio

## 1. Visual Theme & Atmosphere

Translate the reference's precision design-studio language into a focused analytics workspace:
near-black planes, restrained white typography, hairline structure, and a single electric-blue
interaction color. A visibly moving blue gradient with a restrained hot-pink glow may sit behind
the workspace as ambient depth. Let the blue field and pink glow follow separate, irregular,
smooth paths across the full canvas, with their centers leaving the corners and passing through
the middle. The motion should feel organic rather than mechanical; it must not compete with charts,
labels, or the data. Keep the interface deliberate and engineered, not like a generic dashboard
assembled from bright cards. Contrast and alignment do most of the visual work; color and decoration
stay sparse.

Use the site's studio-inspector grammar for analysis settings, processing state, and metadata:
compact section headings, short labels, clearly aligned values, small controls, and thin dividers.
Use the reference's large display type and pill CTA shape sparingly, for page identity and primary
actions. Keep the product's own visual purpose clear: readable prediction coverage, uncertainty,
video analysis, and teacher reflection—not marketing-page content.

The screenshots show a black canvas, subdued bordered panels, dark-gray inspector controls,
large white headings and metrics, muted supporting labels, and blue accents. The supplied CSS
tokens corroborate those roles. `card_surface` and the opaque border hex are normalized design
choices derived from the translucent reference tokens; use them consistently rather than mixing
raw `oklab()` values and many alpha variants.

## 2. Color Palette & Roles

| Token | Hex | Role |
|---|---|---|
| `canvas_bg` | `#000000` | App canvas and deepest background |
| `card_surface` | `#0A0A0A` | Main analysis cards and contained content |
| `subtle_surface` | `#1F1F1F` | Inspector controls, selected rows, and nested panels |
| `hairline_border` | `#292929` | Structural 1px card and panel borders; equivalent to a subtle white border over black |
| `text_primary` | `#FFFFFF` | Headings, key metrics, and primary content |
| `text_muted` | `#9A9A9A` | Descriptions, field labels, and secondary navigation |
| `accent_primary` | `#0099FF` | Primary CTA, active navigation, focus, and selected data emphasis |
| `ambient_pink` | `#FF3D9A` | Low-opacity background glow only; never a status or interaction color |

### Primary Foundation

Keep the canvas at `#000000`. Use `#0A0A0A` for major cards so their edges remain perceptible
without making the workspace look tiled. Reserve `#1F1F1F` for nested control surfaces, active
selection backgrounds, and compact metadata fields. Do not promote every surface to a separate
shade.

### Accent & Interactive

Use `#0099FF` as the one primary interaction accent. Apply it to the most important action,
focused inputs, active segmented controls/navigation, and small metric highlights. The darker
extracted blue `#0068AD` may be used for a pressed/hover state only when needed. `#FF3D9A` is
reserved for a small, translucent ambient gradient and must not signal data, status, or interaction.

### Typography & Text Hierarchy

Primary text is `#FFFFFF`; supporting text is `#9A9A9A`. Use a quieter gray such as `#757575`
only for truly tertiary metadata, never for essential instructions or low-contrast interactive
labels. Keep important status meaning in text and icons as well as color.

### Functional States

The supplied reference does not establish a product-specific success, warning, or error palette.
Do not infer one from the studio site's colors. Preserve clear textual state labels and the
application's existing status semantics; choose and document accessible state colors separately
if the UI is later redesigned.

## 3. Typography Rules

### Font Loading

Use Geist for interface and display text. Load Geist Mono for compact inspector metadata:

```css
@import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@400;500;600;700&display=swap');
```

```css
font-family: "Geist", Inter, ui-sans-serif, system-ui, sans-serif;
```

The extracted `walsheim` name is a reference-site font signal, not an instruction to redistribute
or depend on a font file that is not in this project. Use Walsheim only if a properly licensed
local font is supplied; Geist is the reproducible default. Keep system fallbacks so the app remains
legible when Google Fonts cannot load.

### Hierarchy & Weights

- **Page display/title:** 48–64px, weight 500–600, line-height 0.95–1.05, letter-spacing about
  `-0.04em`. Reserve this scale for the main workspace title or a sparse landing state.
- **Section heading:** 24–32px, weight 500–600, line-height 1.1–1.2, letter-spacing
  `-0.025em` to `-0.035em`.
- **Card heading:** 16–18px, weight 500–600, tight but readable line-height.
- **Body and controls:** 14–16px, weight 400–500, line-height 1.4–1.55, neutral tracking.
- **Field labels and overlines:** 11–12px, weight 500–600, uppercase only for short metadata
  labels, with `0.06em`–`0.1em` tracking. Keep sentence-case labels for normal Streamlit forms.
- **Large metrics:** 36–56px, weight 500–600, letter-spacing `-0.04em` to `-0.055em`.
  Keep units and suffixes smaller and aligned to the baseline.

Use tabular numerals for counts, percentages, FPS, elapsed time, and confidence values:

```css
font-variant-numeric: tabular-nums;
```

Use Geist Mono for compact inspector values such as sampling rate, resolution, status IDs, and
timestamps—not for paragraphs or long tables. A metadata badge should pair a muted short label
with a bright, tabular value.

## 4. Shape & Elevation Rules

### Structural Surfaces

- Use `1px solid #292929` for cards, side panels, and principal dividers.
- Use `1px solid #171717` for low-emphasis separators inside a card.
- Use `#0A0A0A` for cards and `#1F1F1F` for inset controls; avoid stacking several nearly
  indistinguishable panel shades.
- Card radius: `8px` for dense tables or utility panels; `12px` for larger feature cards.
- Compact input/control radius: `6px`. Small chips may use `4px` when space is constrained.

### Buttons

- Primary CTA: `999px` radius, `#FFFFFF` fill with `#000000` label, or `#0099FF` fill with a
  high-contrast label when blue is the chosen primary action. Use one primary button treatment per
  view.
- Secondary action: transparent or `#1F1F1F` fill with a 1px hairline border and white label.
- Icon-only/tertiary action: transparent, compact, and bordered only when it needs a visible hit
  area.
- A restrained frosted-glass treatment is appropriate for the Streamlit toolbar, sidebar
  navigation, and buttons: translucent dark/white fills, a crisp hairline edge, and backdrop blur
  that lets the ambient gradient show through. Keep labels high-contrast and retain a non-blurred
  fallback; do not apply glass effects to dense data surfaces.
- Keep CTA height around 40–44px with 18–24px horizontal padding. Avoid oversized marketing
  buttons inside dense analysis tools.
- Focus must be visible: use an accent outline or ring that is distinguishable from the hairline
  border. Radio/segmented selections and button states may animate briefly with restrained easing;
  honor reduced-motion preferences. Hover and pressed states should change contrast slightly, not
  add heavy glow.

### Elevation

Use no heavy drop shadows. Separate regions with surface contrast and borders. A more visible,
animated blue ambient gradient with a small hot-pink accent may move behind glass surfaces, but
never obscure data or substitute for readable boundaries and focus indicators.

## 5. Layout Principles

### Workspace Grid

Treat 1200–1400px as the target desktop workspace width, with a preferred content maximum of
1360px. Use a 12-column conceptual grid with 16–20px gutters. The Streamlit sidebar is navigation
and global settings; the central area is the work canvas. Do not force a permanent right inspector
at narrower widths.

For desktop analysis views:

- Keep the title, selected video/context, and primary action in a clear top band.
- Use a 3-column KPI strip for the most important summary values when there is room.
- Use a 3/1 split for the main chart/table and supporting inspector details.
- Put related controls in a compact inspector-like panel with section dividers, left-aligned field
  names, and right-aligned values.
- Let tables and timelines use the full available width when their data needs it; avoid nested
  cards around every individual Streamlit widget.

### Density & Spacing

Use a 4px base rhythm. Standard control gaps are 8–12px; card padding is 16–24px; section gaps are
24–32px. Keep dense metadata rows compact (roughly 32–40px high) but preserve clear grouping and
readable labels. Use whitespace to distinguish functional regions, not to create large empty
marketing-style gaps.

### Inspector Metadata Grammar

Mirror the reference's Position / Size / Layout panels for analysis settings and result details:

- Group related properties under short headings such as **Processing**, **Video**, **Quality**,
  and **Prediction**.
- Separate groups with a single hairline.
- Present each property as a label/value row. Labels are muted; selected values are bright and
  visually contained only when they are editable or important.
- Use compact pills for selected modes, status, units, and short categorical values. Use Geist Mono
  with tabular numerals for measurements and time.
- Keep the analyst's primary task obvious. Inspector density must not hide the confidence,
  coverage, or uncertainty context.

### Streamlit Mapping

Apply the visual system to Streamlit's existing wide workspace: page-level title and action,
sidebar navigation/settings, KPI metrics, segmented controls, Plotly charts, uploader, dataframes,
and report downloads. Style native components consistently, but retain their labels and visible keyboard
focus. Prefer simple, reusable styling hooks over brittle selectors tied to internal Streamlit DOM
details.

The left navigation uses a compact two-part segmented switch—**Pages** and **Assets**—with a thin
divider and stacked, left-aligned entries. Pages links to Home and Live Camera; Assets reports
local model/runtime availability. Place a separate full-width workflow switcher directly below
the app's caution notice so all analysis and reporting workflows remain one click away. Hide
Streamlit's default page list so it does not duplicate this custom rail.

For Plotly, use transparent/black plot backgrounds, white primary labels, muted gridlines, and
blue only for the selected or primary series. Tables should use dark surfaces, 1px separators,
compact row height, and strong column headings. Keep uncertainty visually distinct from both
attentive and inattentive states without implying it is a third trained class.

### Responsive Behavior & Touch

At desktop widths, allow the sidebar and optional inspector to coexist with the central canvas.
Around tablet widths, collapse the inspector into a stacked section and reduce the KPI columns.
Below roughly 760px, use one column, full-width primary actions, and horizontally scrollable tables
or purpose-built summaries rather than squeezing metadata. Maintain at least 40px control targets
and visible focus at every size.

## 6. Design System Notes for Stitch Generation

### Language to Use

Describe the interface as a **precision analytics studio**: matte black canvas, quiet dark panels,
hairline dividers, crisp white type, restrained electric-blue focus, oversized but tightly tracked
metrics, and compact inspector metadata. Allow separate, irregularly wandering blue and small
hot-pink ambient glows behind frosted navigation/button surfaces; keep them behind the information
and use pink only decoratively. Avoid heavy shadows and effects that compete with the data.

### Color References

- Canvas black — `#000000`
- Matte card — `#0A0A0A`
- Inspector/control charcoal — `#1F1F1F`
- Hairline graphite — `#292929`
- Primary white — `#FFFFFF`
- Muted silver — `#9A9A9A`
- Electric blue — `#0099FF`

### Component Prompts

- **Analysis workspace:** “Create a matte-black Streamlit analytics workspace with a compact
  title/action header, three bordered KPI cards, one dominant time-series chart, and an
  inspector-style processing panel. Use white typography, muted labels, #292929 hairlines, and
  electric-blue emphasis only for active controls and the primary series.”
- **Processing inspector:** “Create a dense right-side property inspector with grouped Processing,
  Quality, and Prediction sections. Use 1px dividers, short muted labels, aligned Geist Mono
  values, dark charcoal controls, and small selected-value pills. Keep every setting readable and
  keyboard-focusable.”
- **Lesson timeline:** “Create a dark, bordered timeline view with clear attentive-looking rate,
  prediction coverage, and uncertainty. Use restrained blue for the primary series, quiet grid
  lines, compact tabular metadata, and explicit labels so color is never the only way to interpret
  a state.”

### Incremental Iteration

Establish the canvas, typography, and border contrast before styling individual widgets. Then
standardize buttons, inputs, metric cards, and data tables; apply the inspector grammar to settings;
and finally refine timeline/report layouts at desktop, tablet, and phone widths. Preserve the
application's semantics and privacy/uncertainty explanations while changing presentation. Treat
the exact grid breakpoints and functional status colors as implementation decisions to validate
against the running Streamlit app, not as measured properties of the reference site.
