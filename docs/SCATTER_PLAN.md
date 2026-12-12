# Plan: one scatter plot with layers (scatter + density 2 + regression)

Status: proposal, not implemented. Target release: 0.5.0, because the Plot dropdown
changes.

## 1. The overlap today

Three Visualization plots draw `y` against `x` for two numeric columns:

| | scatter | density 2 (`density2d`) | regression |
|---|---|---|---|
| Points | ✅ always | optional (`scatter=True`, faded where sparse) | ✅ always |
| Colour, facet col/row | ✅ | ✅ | ✅ |
| Size, style (symbol) | ✅ | — | — |
| Opacity | ✅ | — | — |
| 2D histogram | — | ✅ `kind="hist"`, `counts` | — |
| KDE contours | — | ✅ `kind="kde"`, `gradient` (filled) | — |
| Fitted lines | — | — | ✅ polynomial 1–3 with CI band, LOWESS, per colour or overall |
| Fit table | — | — | ✅ `table("summary")` (n, coefficients, R², p) |
| Marginals | — | — | ✅ rug / histogram / box / violin (no facets) |
| Rug ticks | ✅ `rug` | ✅ `rug` | ✅ `rug` (in facets) |
| 3D (`z`) | ✅ with wall projections | — | — |
| Row sampling (50,000) | ✅ | ✅ | ✅ |

The user picks a plot to get a layer, then loses the other layers. Common requests
need two plots that can't be combined: points coloured and sized with a trend line, a
2D density with a fit on top, or marginal histograms on a sized scatter.

## 2. The idea: one plot, four layers

Keep **scatter** as the single XY plot. It draws any combination of four layers, each
off or on by its own control:

| Layer | Options | Replaces |
|---|---|---|
| **Points** | on/off · size · style · opacity · "fade where sparse" | scatter, `density2d(scatter=True)` |
| **Density** | none · 2D histogram (`counts`) · contours · filled contours | density 2 |
| **Fit** | none · polynomial (order 1–3, CI) · LOWESS · both · per colour or overall | regression |
| **Margins** | none · rug · histogram · box · violin, for X and Y | regression marginals, `rug` |

3D stays a mode of scatter: with `z`, only the Points layer and wall projections apply,
and the other layers are disabled with a note.

Library call:

```python
eda.viz.scatter(
    df, x="bill_length_mm", y="bill_depth_mm", color="species", size="body_mass_g",
    density="contours",          # None | "hist" | "contours" | "filled"
    fit="polynomial", order=2,   # None | "polynomial" | "lowess" | ("polynomial", "lowess")
    marginal_x="histogram",      # None | "rug" | "histogram" | "box" | "violin"
)
```

The Result keeps the names it has today: `figure("chart")`, and `table("summary")`
when a fit is drawn.

## 3. Rules where the layers meet

| Combination | Rule |
|---|---|
| Margins + facets | Plotly cannot put marginal plots next to facets (the rule regression has today). With facets, Margins offers only rug ticks inside each panel. |
| 2D histogram + colour | One histogram per colour would hide the others. The histogram uses all rows; colour applies to the points, contours and fits. Contours keep one set per colour. |
| Density or fit + sampling | **Change:** fits and densities use every row, and only the points are sampled. Today all three sample. A note says how many points are drawn. |
| Fit per colour + facets | One fit per panel and colour, as regression does today. |
| Size or style + fit | Allowed. The fit ignores size; style only changes markers. |
| Points off | Allowed when Density or Fit is on (a pure density plot); otherwise there is nothing to draw, so an error asks for a layer. |
| 3D (`z`) | Points and projections only; Density, Fit and Margins are disabled with a note. |

## 4. Compatibility

- `eda.viz.density2d(...)` and `eda.viz.regression(...)` keep working as thin wrappers
  that call `scatter` with the matching layers. They return the same figure and table
  names, and their old options map one to one:

  | Old | New |
  |---|---|
  | `density2d(kind="hist", counts=c)` | `scatter(points=False, density="hist", counts=c)` |
  | `density2d(kind="kde", gradient=g, scatter=s)` | `scatter(points=s, fade=True, density="filled" if g else "contours")` |
  | `regression(methods=m, order=o, ci=c, per_color=p)` | `scatter(fit=m, order=o, ci=c, per_color=p)` |
  | `regression(marginal_x=a, marginal_y=b)` | `scatter(marginal_x=a, marginal_y=b)` |

  They stay documented as shortcuts for one or two releases.
- The module names `viz.regression`, `viz.density2d` and `viz.relationships` keep
  working. `viz.regression` opens scatter with the Fit layer on.
- Code export shows the `eda.viz.scatter(...)` call. Plain Plotly code is offered when
  Plotly Express can draw it in one call (points, trendline and marginals). It is left
  out for contours and LOWESS with a CI, as today.
- Saved sessions that name "density 2" or "regression" open scatter with those layers.

## 5. The app

Plot dropdown: **scatter** replaces scatter, density 2 and regression. Its
configuration groups the layers, collapsed when off:

```
Plot: 🌌 scatter
X  [bill_length_mm ▾]   Y  [bill_depth_mm ▾]   Color [species ▾]   Size [body_mass_g ▾]
Facet col [None ▾]      Facet row [None ▾]     Z (3D) [None ▾]

▸ Points     ☑ show · opacity 0.8 · style [None ▾] · ☐ fade where sparse
▸ Density    ( ) none  (•) contours  ( ) filled  ( ) 2D histogram   ☐ counts
▸ Fit        ☑ polynomial  order [2]  CI [95%]   ☐ LOWESS  span [0.66]   ☑ per colour
▸ Margins    X [histogram ▾]   Y [same ▾]        (facets: ☐ rug in each panel)
```

Shortcuts above the groups, one click each, set the layers to today's plots:
**Points** (scatter) · **Density** (density 2) · **Trend** (regression).

## 6. Steps

1. **Library: layers in `viz.scatter`.** Move density 2's and regression's drawing code
   into layer functions that add traces to one figure. Scatter composes them in a fixed
   order: density, then points, then fits, then margins. Then make `density2d` and
   `regression` wrappers. Register the new options in `tools.py`, with `when=` so
   `interact` shows only relevant controls.
2. **Tests first for parity.** For a fixed seed, each old call gives the same trace types,
   counts and fit table as 0.4.3. Add new combinations (sized points with a fit;
   contours with a fit; margins with colour; facets with rug) and the rules in section 3.
3. **App.** Merge the three controls into the layer groups. Keep the widget keys of
   today's scatter so saved sessions and the AppTest sweep keep working. Map
   "density 2" and "regression" to the presets.
4. **Code export, docs and EXAMPLES.md.** Update the Relationships family, README and
   module table. Add a "combine layers" example.
5. **Check in the browser** (server and browser mode) with Penguins and the Quito
   stations. Release 0.5.0.

Rough size: like the Visualization move to `eda.viz` (0.4.0), about a third of it.
Most of the code exists; the work is composing it and the parity tests.

## 7. Decisions needed

1. **Name.** Keep `scatter` (recommended: the name people look for), or a new
   `relationship` / `xy` name with `scatter` as an alias?
2. **Dropdown.** Remove density 2 and regression and keep them as presets inside scatter
   (recommended), or keep all three entries opening the same merged plot?
3. **Sampling.** Fits and densities on every row, with only points sampled
   (recommended, more accurate), or keep sampling everything as today (faster on huge
   data)?
4. **Wrappers.** Keep `density2d()` and `regression()` permanently (recommended: they
   cost little), or deprecate them with a warning and remove them in 0.6?

## 8. The API

### 8.1 `eda.viz.scatter`

Flat keyword arguments, grouped by layer, like every other `eda.viz` function. Flat
options are what `eda.tools` registers and what `eda.interact` turns into widgets
(see 8.5 for the alternative).

```python
def scatter(
    data, x, y, *,
    # Roles (as today)
    color=None, facet_col=None, facet_row=None,
    size=None,          # numeric column: marker size
    style=None,         # categorical column: marker symbol
    z=None,             # numeric column: 3D (Points layer only)

    # Points layer
    points=True,        # False: no markers (a pure density or fit plot)
    opacity=0.8,
    size_max=10, size_scale="none",   # "none" | "minmax" (sizes 10-50)
    fade=False,         # fade points where they are sparse (today's density2d(scatter=True))
    projections=False,  # 3D only: each point's shadow on the walls

    # Density layer
    density=None,       # None | "hist" | "contours" | "filled"
    counts=False,       # "hist": counts instead of density

    # Fit layer
    fit=None,           # None | "polynomial" | "lowess" | ("polynomial", "lowess")
    order=1,            # polynomial degree, 1-3
    ci=0.95,            # polynomial band: None | 0.68 | 0.95 | 0.99
    lowess_frac=0.66,   # LOWESS span
    per_color=True,     # a fit per colour, or one for all rows

    # Margins layer
    marginal_x=None,    # None | "rug" | "histogram" | "box" | "violin"
    marginal_y="same",  # "same" copies marginal_x
    rug=False,          # rug ticks inside each panel (the margins option with facets)

    # As today
    orders=None, palette=None,
    max_rows=50_000,    # points drawn; fits and densities use every row
    seed=0, strict=True,
) -> Result
```

Accepted spellings follow the rest of the library: identifiers or the app's labels
(`fit="Polynomial"`, `density="2D histogram"`), and `"none"`/`"None"` for None.

### 8.2 What the Result holds

| Part | Content |
|---|---|
| `figures["chart"]` | The figure, all layers in one |
| `tables["summary"]` | Only with a polynomial fit: a row per panel and colour (n, coefficients, R², adjusted R², p-value), as `regression` gives today |
| `values["code"]` | The `eda.viz.scatter(...)` call that redraws it |
| `values["layers"]` | What was drawn, for example `{"points": True, "density": "contours", "fit": ("polynomial",), "margins": ("histogram", "histogram")}` |
| `values["points_drawn"]` | Rows shown as points after sampling |
| `values["px_kwargs"]` | Only when Plotly Express can draw the whole figure in one call: its arguments, for the plain Plotly code export |
| `values["category_orders"]` | As today |
| `notes` | `sampled` (points only), `hist_ignores_color`, `margins_need_no_facets` (switched to rug), `layers_off_in_3d`, `fit_failed` (with its reason, the rest still drawn) |

### 8.3 Examples

```python
import pandas as pd
import edalens as eda

df = pd.read_csv(
    "https://raw.githubusercontent.com/marsgr6/r-scripts/refs/heads/master/data/viz_data/Penguins.csv"
)
xy = dict(x="bill_length_mm", y="bill_depth_mm")

# Today's scatter: no change
eda.viz.scatter(df, **xy, color="species", size="body_mass_g")

# Sized, coloured points with a quadratic trend per species, and its fit table
r = eda.viz.scatter(df, **xy, color="species", size="body_mass_g", fit="polynomial", order=2)
r.table("summary")

# Contours per species with the points faded, plus one overall LOWESS line
eda.viz.scatter(df, **xy, color="species", density="contours", fade=True,
                fit="lowess", per_color=False)

# A pure 2D histogram (today's density 2) with marginal histograms
eda.viz.scatter(df, **xy, points=False, density="hist", marginal_x="histogram")

# Linear fit with box plots in the margins (today's regression)
eda.viz.scatter(df, **xy, color="sex", fit="polynomial", marginal_x="box")

# Facets: margins become rug ticks in each panel
eda.viz.scatter(df, **xy, facet_col="island", fit="polynomial", rug=True)

# 3D: points only
eda.viz.scatter(df, **xy, z="flipper_length_mm", color="species", projections=True)
```

Errors stay plain `EDALensError` messages:

| Call | Message |
|---|---|
| `points=False` with no density or fit | "Nothing to draw: turn on points, a density or a fit." |
| `z=` with `fit=` or `density=` | Not an error: a `layers_off_in_3d` note, and the points are drawn |
| `order=4` | "order must be 1, 2 or 3." |
| `marginal_x="histogram"` with facets | Not an error: a `margins_need_no_facets` note, and rug ticks are drawn instead |

### 8.4 The old functions stay

Same signatures as 0.4.x, each one line that calls `scatter`:

```python
def density2d(data, x, y, *, color=None, facet_col=None, facet_row=None, kind="hist",
              counts=False, rug=False, scatter=False, gradient=False, **common) -> Result:
    density = "hist" if kind == "hist" else ("filled" if gradient else "contours")
    return scatter(data, x, y, color=color, facet_col=facet_col, facet_row=facet_row,
                   points=scatter, fade=scatter, density=density, counts=counts, rug=rug, **common)


def regression(data, x, y, *, methods=("polynomial",), order=1, ci=0.95, lowess_frac=0.66,
               rug=False, marginal_x=None, marginal_y="same", per_color=True, **common) -> Result:
    return scatter(data, x, y, fit=tuple(methods), order=order, ci=ci, lowess_frac=lowess_frac,
                   rug=rug, marginal_x=marginal_x, marginal_y=marginal_y, per_color=per_color,
                   **common)
```

Each wrapper returns the same `figures` and `tables` names as today. Their
`values["code"]` shows the `eda.viz.scatter(...)` call, which teaches the new form.

### 8.5 Registry and widgets

`eda.tools` registers one `viz.scatter` tool. Each option carries `when=`, so
`eda.interact("viz.scatter", df)` only shows controls that apply:

| Option | Shown when |
|---|---|
| `opacity`, `size_max`, `size_scale`, `fade` | `points` is on |
| `counts` | `density == "hist"` |
| `order`, `ci` | `fit` includes polynomial |
| `lowess_frac` | `fit` includes LOWESS |
| `per_color` | a fit is on and `color` is set |
| `marginal_y` | `marginal_x` is set |
| `projections` | `z` is set |

`viz.density2d` and `viz.regression` stay registered as presets of `viz.scatter`,
so `eda.interact("viz.regression", df)` opens scatter with the Fit layer on.

**Alternative considered: layer objects.**

```python
eda.viz.scatter(df, x=..., y=..., layers=[
    eda.viz.Points(size="body_mass_g"),
    eda.viz.Density("contours"),
    eda.viz.Fit("polynomial", order=2),
    eda.viz.Margins("histogram"),
])
```

It reads well and scales if more layers come later. But it breaks the pattern of the
other 16 plots, and the registry and `interact` would need nested options. Flat
keywords cover the four layers with one level of options, so they are recommended.
