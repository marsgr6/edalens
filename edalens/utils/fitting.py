"""Distribution fitting for one numeric column, and probabilities from the fitted model.

Continuous data: scipy's maximum-likelihood ``fit`` for each chosen distribution;
discrete counts: closed-form maximum-likelihood (or method-of-moments) estimates.
Each fit is scored by goodness of fit (Kolmogorov-Smirnov, MSE against the
histogram or the observed frequencies, chi-square for counts) and by AIC/BIC, so the
user can rank candidates without the ``fitter`` package. Figures are Plotly.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

PALETTE = ("#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#66c2a5", "#b3b3b3")
DATA_COLOR = "#66c2a5"

# Name shown -> scipy distribution. Positive: support starts at 0, so location can be fixed there.
CONTINUOUS = {
    "Normal": stats.norm,
    "Log-normal": stats.lognorm,
    "Gamma": stats.gamma,
    "Weibull": stats.weibull_min,
    "Exponential": stats.expon,
    "Exponentially modified normal": stats.exponnorm,
    "Skew-normal": stats.skewnorm,
    "Logistic": stats.logistic,
    "Student's t": stats.t,
    "Laplace": stats.laplace,
    "Gumbel (max)": stats.gumbel_r,
    "Log-logistic": stats.fisk,
    "Inverse Gaussian": stats.invgauss,
    "Rayleigh": stats.rayleigh,
    "Pareto": stats.pareto,
    "Beta": stats.beta,
    "Uniform": stats.uniform,
}
POSITIVE = {"Log-normal", "Gamma", "Weibull", "Exponential", "Log-logistic", "Inverse Gaussian", "Rayleigh"}
DEFAULT_CONTINUOUS = ("Normal", "Log-normal", "Gamma", "Weibull", "Exponential")
DISCRETE = ("Poisson", "Binomial", "Negative binomial", "Geometric", "Discrete uniform", "Bernoulli")
DEFAULT_DISCRETE = ("Poisson", "Binomial", "Negative binomial", "Geometric")
METRICS = {  # Shown name -> (column, lower is better)
    "KS statistic": ("KS D", True),
    "KS p-value": ("KS p-value", False),
    "MSE": ("MSE", True),
    "AIC": ("AIC", True),
    "BIC": ("BIC", True),
    "Chi-square p-value": ("χ² p-value", False),
}
SPIKE = 100  # Times the whole probability: see _spike.
MIN_EXPECTED = 5  # Chi-square bins are merged until each expects at least this many values.


@dataclass
class Fit:
    name: str
    dist: object  # A frozen scipy distribution.
    params: dict
    discrete: bool
    metrics: dict = field(default_factory=dict)
    spike: Optional[float] = None  # The value the fit's density has a spike on, if any (see _spike).

    def describe(self) -> str:
        return ", ".join(f"{k} = {v:.4g}" for k, v in self.params.items())


def is_discrete(values: pd.Series) -> bool:
    """Whole numbers 0 or above, with few distinct values: counts, best fitted as discrete."""
    values = pd.to_numeric(values, errors="coerce").dropna()
    return bool(len(values)) and bool((values >= 0).all()) and bool(np.allclose(values, np.round(values))) \
        and values.nunique() <= max(30, int(np.sqrt(len(values))))


def _param_names(dist) -> list:
    names = [n.strip() for n in (dist.shapes or "").split(",") if n.strip()]
    return names + ["loc", "scale"]


def _histogram(x: np.ndarray, bins="auto") -> tuple[np.ndarray, np.ndarray]:
    density, edges = np.histogram(x, bins=bins, density=True)
    return density, edges


def _spike(x: np.ndarray, frozen) -> Optional[float]:
    """The value a fit has a spike on, or None.

    Some shifted distributions (log-normal, gamma, Weibull...) can reach any likelihood by piling
    an ever taller, narrower peak on a value repeated in the data, often 0. AIC and BIC then
    rank that fit first, however badly it follows the rest of the data. A peak is a spike when
    its density, kept up only as far as the nearest other value, would already hold many times
    the whole probability.
    """
    distinct = np.unique(x)
    if len(distinct) < 2:
        return None
    gaps = np.diff(distinct)
    nearest = np.minimum(np.append(gaps, np.inf), np.insert(gaps, 0, np.inf))
    held = frozen.logpdf(distinct) + np.log(nearest)
    worst = int(np.argmax(held))
    return float(distinct[worst]) if held[worst] > np.log(SPIKE) else None


# -- Continuous ------------------------------------------------------------------------
def fit_continuous(values, names: Sequence[str], fix_loc_at_zero: bool = False) -> tuple[list, list]:
    """Fit each named distribution by maximum likelihood; returns ``(fits, problems)``.

    ``fix_loc_at_zero`` keeps the positive distributions (log-normal, gamma...)
    starting at 0, the textbook two-parameter forms, instead of a fitted shift.
    """
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if len(x) < 5:
        raise ValueError("Fitting needs at least 5 numeric values.")
    density, edges = _histogram(x)
    centers = (edges[:-1] + edges[1:]) / 2
    fits, problems = [], []
    for name in names:
        dist = CONTINUOUS[name]
        kwargs = {"floc": 0} if fix_loc_at_zero and name in POSITIVE else {}
        try:
            if kwargs and x.min() <= 0:
                raise ValueError("needs values above 0 with location fixed at 0")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params = dist.fit(x, **kwargs)
            frozen = dist(*params)
            logpdf = frozen.logpdf(x)
            if not np.all(np.isfinite(logpdf)):
                raise ValueError("some values fall outside the fitted support")
        except Exception as exc:  # scipy raises many kinds of errors on unsuitable data.
            problems.append(f"{name}: {exc}")
            continue
        k = len(params) - len(kwargs)
        spike = _spike(x, frozen)
        loglik = float(logpdf.sum()) if spike is None else np.nan  # So AIC and BIC are empty too.
        ks = stats.kstest(x, frozen.cdf)
        fits.append(Fit(name, frozen, dict(zip(_param_names(dist), params)), False, {
            "KS D": float(ks.statistic), "KS p-value": float(ks.pvalue),
            "MSE": float(np.mean((frozen.pdf(centers) - density) ** 2)),
            "Log-likelihood": loglik, "AIC": 2 * k - 2 * loglik, "BIC": k * np.log(len(x)) - 2 * loglik,
            "Parameters": k,
        }, spike))
    return fits, problems


# -- Discrete --------------------------------------------------------------------------
def _discrete_candidate(name: str, x: np.ndarray, binomial_n: Optional[int]):
    """(frozen distribution, parameters, number estimated) or a reason it does not apply."""
    mean, var = x.mean(), x.var(ddof=1) if len(x) > 1 else 0.0
    if name == "Poisson":
        return stats.poisson(mean), {"λ": mean}, 1
    if name == "Binomial":
        n = int(binomial_n or x.max())
        if n < x.max():
            raise ValueError(f"n = {n} is below the largest value ({x.max():.0f})")
        p = mean / n
        return stats.binom(n, p), {"n": n, "p": p}, 1
    if name == "Negative binomial":  # Method of moments: needs more spread than a Poisson.
        if var <= mean:
            raise ValueError("needs a variance above the mean (overdispersion); try Poisson or Binomial")
        p = mean / var
        r = mean**2 / (var - mean)
        return stats.nbinom(r, p), {"r": r, "p": p}, 2
    if name == "Geometric":  # Failures before the first success: support 0, 1, 2, ...
        p = 1 / (1 + mean)
        return stats.geom(p, loc=-1), {"p": p}, 1
    if name == "Discrete uniform":
        low, high = int(x.min()), int(x.max())
        return stats.randint(low, high + 1), {"low": low, "high": high}, 2
    if name == "Bernoulli":
        if not np.isin(x, (0, 1)).all():
            raise ValueError("only for 0/1 values")
        return stats.bernoulli(mean), {"p": mean}, 1
    raise ValueError(f"unknown distribution {name!r}")


def chi_square_gof(x: np.ndarray, dist, estimated: int) -> tuple[float, float, int]:
    """Pearson's chi-square goodness of fit for counts, merging bins (and both tails)
    until each expects at least ``MIN_EXPECTED`` values. Returns (χ², p-value, df)."""
    n = len(x)
    support = np.arange(int(x.min()), int(x.max()) + 1)
    observed = np.array([(x == v).sum() for v in support], float)
    expected = dist.pmf(support) * n
    expected[0] += dist.cdf(support[0] - 1) * n  # Everything below the smallest value.
    expected[-1] += dist.sf(support[-1]) * n  # Everything above the largest.
    merged_obs, merged_exp, acc_o, acc_e = [], [], 0.0, 0.0
    for o, e in zip(observed, expected):
        acc_o, acc_e = acc_o + o, acc_e + e
        if acc_e >= MIN_EXPECTED:
            merged_obs.append(acc_o), merged_exp.append(acc_e)
            acc_o = acc_e = 0.0
    if acc_e > 0 and merged_exp:  # A small last bin joins the one before.
        merged_obs[-1] += acc_o
        merged_exp[-1] += acc_e
    df = len(merged_exp) - 1 - estimated
    if df < 1:
        return np.nan, np.nan, df
    o, e = np.array(merged_obs), np.array(merged_exp)
    chi2 = float(((o - e) ** 2 / e).sum())
    return chi2, float(stats.chi2.sf(chi2, df)), df


def fit_discrete(values, names: Sequence[str], binomial_n: Optional[int] = None) -> tuple[list, list]:
    """Fit each named count distribution; returns ``(fits, problems)``."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if len(x) < 5:
        raise ValueError("Fitting needs at least 5 numeric values.")
    if not np.allclose(x, np.round(x)) or x.min() < 0:
        raise ValueError("Discrete distributions need whole numbers 0 or above (counts).")
    x = np.round(x)
    support = np.arange(int(x.min()), int(x.max()) + 1)
    observed = np.array([(x == v).mean() for v in support])
    ecdf = np.cumsum(observed)
    fits, problems = [], []
    for name in names:
        try:
            dist, params, k = _discrete_candidate(name, x, binomial_n)
            logpmf = dist.logpmf(x)
            if not np.all(np.isfinite(logpmf)):
                raise ValueError("some values are impossible under the fit")
        except Exception as exc:
            problems.append(f"{name}: {exc}")
            continue
        loglik = float(logpmf.sum())
        chi2, chi_p, df = chi_square_gof(x, dist, k)
        fits.append(Fit(name, dist, params, True, {
            "KS D": float(np.max(np.abs(ecdf - dist.cdf(support)))), "KS p-value": np.nan,
            "MSE": float(np.mean((dist.pmf(support) - observed) ** 2)),
            "χ²": chi2, "χ² df": df, "χ² p-value": chi_p,
            "Log-likelihood": loglik, "AIC": 2 * k - 2 * loglik, "BIC": k * np.log(len(x)) - 2 * loglik,
            "Parameters": k,
        }))
    return fits, problems


def ranking(fits: Sequence[Fit], metric: str = "AIC") -> pd.DataFrame:
    """One row per fit, best first by ``metric`` (a key of METRICS)."""
    if not fits:
        return pd.DataFrame()
    column, ascending = METRICS[metric]
    rows = [{"Distribution": f.name, "Parameters": f.describe(), **{k: v for k, v in f.metrics.items()
                                                                     if k != "Parameters"}} for f in fits]
    table = pd.DataFrame(rows)
    if column not in table or table[column].isna().all():
        column, ascending = "AIC", True
    return table.sort_values(column, ascending=ascending, na_position="last").reset_index(drop=True)


# -- Probabilities ----------------------------------------------------------------------
PROB_KINDS = ("P(X ≤ a)", "P(X ≥ a)", "P(a ≤ X ≤ b)", "Value with P(X ≤ x) = q")


def probability(dist, kind: str, a: float, b: Optional[float] = None, discrete: bool = False) -> float:
    """Model probability for ``kind``; boundaries are included (for counts, X = a counts)."""
    below = (lambda v: dist.cdf(v - 1)) if discrete else dist.cdf  # P(X < v)
    if kind == PROB_KINDS[0]:
        return float(dist.cdf(a))
    if kind == PROB_KINDS[1]:
        return float(1 - below(a))
    if kind == PROB_KINDS[2]:
        lo, hi = min(a, b), max(a, b)
        return float(dist.cdf(hi) - below(lo))
    raise ValueError(f"Unknown probability kind {kind!r}.")


def empirical_probability(values, kind: str, a: float, b: Optional[float] = None) -> float:
    """The same probability as the share of the data."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if kind == PROB_KINDS[0]:
        return float((x <= a).mean())
    if kind == PROB_KINDS[1]:
        return float((x >= a).mean())
    lo, hi = min(a, b), max(a, b)
    return float(((x >= lo) & (x <= hi)).mean())


# -- Figures ----------------------------------------------------------------------------
def _grid(x: np.ndarray, fits: Sequence[Fit], points: int = 400) -> np.ndarray:
    span = x.max() - x.min() or 1.0
    return np.linspace(x.min() - 0.05 * span, x.max() + 0.05 * span, points)


def density_figure(values, fits: Sequence[Fit], label: str) -> go.Figure:
    """Histogram (density) with each fitted PDF, or observed frequencies with each PMF."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    fig = go.Figure()
    if fits and fits[0].discrete:
        support = np.arange(int(x.min()), int(x.max()) + 1)
        fig.add_trace(go.Bar(x=support, y=[(x == v).mean() for v in support], name="Observed",
                             marker_color=DATA_COLOR, opacity=0.6))
        for i, f in enumerate(fits):
            fig.add_trace(go.Scatter(x=support, y=f.dist.pmf(support), mode="lines+markers", name=f.name,
                                     line=dict(color=PALETTE[i % len(PALETTE)], dash="dot")))
        fig.update_layout(yaxis_title="Probability", bargap=0.2)
    else:
        density, edges = _histogram(x)
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=density, width=np.diff(edges), name="Data",
                             marker_color=DATA_COLOR, opacity=0.5))
        grid = _grid(x, fits)
        for i, f in enumerate(fits):
            fig.add_trace(go.Scatter(x=grid, y=f.dist.pdf(grid), mode="lines", name=f.name,
                                     line=dict(color=PALETTE[i % len(PALETTE)], width=2)))
        fig.update_layout(yaxis_title="Density", bargap=0)
    fig.update_layout(title=f"{label}: data and fitted {'PMF' if fits and fits[0].discrete else 'PDF'}",
                      xaxis_title=label, height=420)
    return fig


def cdf_figure(values, fits: Sequence[Fit], label: str) -> go.Figure:
    """Empirical CDF (steps) against each fitted CDF."""
    x = np.sort(pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float))
    fig = go.Figure()
    discrete = bool(fits) and fits[0].discrete
    if discrete:
        support = np.arange(int(x.min()), int(x.max()) + 1)
        fig.add_trace(go.Scatter(x=support, y=[(x <= v).mean() for v in support], mode="lines+markers",
                                 line_shape="hv", name="Empirical CDF", line=dict(color=DATA_COLOR, width=3)))
    else:
        fig.add_trace(go.Scatter(x=x, y=np.arange(1, len(x) + 1) / len(x), mode="lines", line_shape="hv",
                                 name="Empirical CDF", line=dict(color=DATA_COLOR, width=3)))
    grid = np.arange(int(x.min()), int(x.max()) + 1) if discrete else _grid(x, fits)
    for i, f in enumerate(fits):
        fig.add_trace(go.Scatter(x=grid, y=f.dist.cdf(grid), mode="lines+markers" if discrete else "lines",
                                 line_shape="hv" if discrete else "linear", name=f.name,
                                 line=dict(color=PALETTE[i % len(PALETTE)], dash="dot" if discrete else "solid")))
    fig.update_layout(title=f"{label}: empirical vs fitted CDF", xaxis_title=label, yaxis_title="P(X ≤ x)",
                      height=420, yaxis_range=[0, 1.02])
    return fig


def qq_figure(values, fit: Fit, label: str) -> go.Figure:
    """Data quantiles against the fitted distribution's: points on the line mean a good fit."""
    x = np.sort(pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float))
    theoretical = fit.dist.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
    lo, hi = float(np.nanmin([x.min(), np.nanmin(theoretical)])), float(np.nanmax([x.max(), np.nanmax(theoretical)]))
    fig = go.Figure([
        go.Scatter(x=theoretical, y=x, mode="markers", name="Quantiles", marker=dict(color=PALETTE[0], size=6, opacity=0.7)),
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x", line=dict(color="#666", dash="dash")),
    ])
    fig.update_layout(title=f"QQ plot: {label} vs {fit.name}", xaxis_title=f"{fit.name} quantiles",
                      yaxis_title=f"{label} quantiles", height=420)
    return fig


def probability_figure(fit: Fit, kind: str, a: float, b: Optional[float], label: str,
                       values=None) -> go.Figure:
    """The fitted PDF/PMF with the area (or bars) of the asked probability highlighted."""
    dist, discrete = fit.dist, fit.discrete
    lo_q, hi_q = dist.ppf(0.001), dist.ppf(0.999)
    if values is not None:
        x = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
        if len(x):
            lo_q, hi_q = min(lo_q, x.min()), max(hi_q, x.max())
    if kind == PROB_KINDS[0]:
        inside = lambda v: v <= a  # noqa: E731
    elif kind == PROB_KINDS[1]:
        inside = lambda v: v >= a  # noqa: E731
    else:
        lo, hi = min(a, b), max(a, b)
        inside = lambda v: (v >= lo) & (v <= hi)  # noqa: E731
    fig = go.Figure()
    if discrete:
        support = np.arange(int(np.floor(lo_q)), int(np.ceil(hi_q)) + 1)
        colors = [PALETTE[0] if inside(v) else "#d9d9d9" for v in support]
        fig.add_trace(go.Bar(x=support, y=dist.pmf(support), marker_color=colors, name=fit.name))
        fig.update_layout(yaxis_title="P(X = x)")
    else:
        grid = np.linspace(lo_q, hi_q, 500)
        pdf = dist.pdf(grid)
        fig.add_trace(go.Scatter(x=grid, y=pdf, mode="lines", name=fit.name, line=dict(color="#444")))
        shade = np.where(inside(grid), pdf, np.nan)
        fig.add_trace(go.Scatter(x=grid, y=shade, mode="lines", fill="tozeroy", name="Area",
                                 line=dict(color=PALETTE[0]), fillcolor="rgba(252,141,98,0.45)"))
        fig.update_layout(yaxis_title="Density")
    fig.update_layout(title=f"{kind} under {fit.name} ({fit.describe()})", xaxis_title=label, height=380,
                      showlegend=False)
    return fig


def custom_fit(name: str, params: dict, discrete: bool) -> Fit:
    """A Fit from parameters typed by the user (for the probability calculator)."""
    if discrete:
        if name == "Poisson":
            dist = stats.poisson(params["λ"])
        elif name == "Binomial":
            dist = stats.binom(int(params["n"]), params["p"])
        elif name == "Negative binomial":
            dist = stats.nbinom(params["r"], params["p"])
        elif name == "Geometric":
            dist = stats.geom(params["p"], loc=-1)
        elif name == "Discrete uniform":
            dist = stats.randint(int(params["low"]), int(params["high"]) + 1)
        elif name == "Bernoulli":
            dist = stats.bernoulli(params["p"])
        else:
            raise ValueError(f"Unknown distribution {name!r}.")
    else:
        dist = CONTINUOUS[name](*params.values())
    return Fit(name, dist, dict(params), discrete)
