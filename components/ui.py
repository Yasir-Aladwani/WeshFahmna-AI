"""Reusable presentation helpers.

Every value inserted into HTML is passed through ``html.escape`` first;
markup in this module is static and controlled by the app.
"""
from __future__ import annotations

import base64
import html
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.data_loader import format_timestamp

ROOT = Path(__file__).resolve().parent.parent
STYLES = ROOT / "styles" / "app.css"
LOGO = ROOT / "assets" / "logo.svg"
E = html.escape

SENTIMENT_ICON = {"positive": "▲", "neutral": "●", "negative": "▼"}
WORDMARK = 'وش فهمنا<span class="wf-q">؟</span>'


def inject_css() -> None:
    if STYLES.exists():
        st.html(f"<style>{STYLES.read_text(encoding='utf-8')}</style>")


def _logo_img(cls: str) -> str:
    """The unchanged logo.svg as an <img>, so its gradient ids never collide when it appears twice."""
    if not LOGO.exists():
        return ""
    data = base64.b64encode(LOGO.read_bytes()).decode("ascii")
    return f'<img class="{E(cls)}" src="data:image/svg+xml;base64,{data}" alt="WeshFahmna AI">'


_NAV_SCROLL = """<script>
(() => {
  const centre = () => {
    const link = document.querySelector('[class*="st-key-nav_"][class*="_on"]');
    const row = link && link.closest('[data-testid="stLayoutWrapper"]:has(> .st-key-wf_nav)');
    if (!row || row.scrollWidth <= row.clientWidth) return;
    const a = link.getBoundingClientRect(), r = row.getBoundingClientRect();
    row.scrollLeft += (a.left + a.width / 2) - (r.left + r.width / 2);
  };
  [60, 400, 1200].forEach((ms) => setTimeout(centre, ms));
})();
</script>"""


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def topbar(active_title: str, pages: Mapping[str, Sequence] | Sequence, render_filters: Callable[[], None],
           n_active: int = 0) -> None:
    """Sticky app bar: brand, a page_link per page (active one marked with ؟), and the Filters popover."""
    flat = [p for group in pages.values() for p in group] if isinstance(pages, Mapping) else list(pages)
    with st.container(key="wf_topbar", horizontal=True, vertical_alignment="center", gap="medium"):
        # The script only scrolls the active link into view inside the phone-width link row; the bar works
        # without it. The active title is part of the markup so the script reruns on every page switch.
        st.html(f'<div class="wf-brand" data-active="{E(active_title)}">{_logo_img("wf-brand-logo")}'
                f'<span class="wf-brand-ar" lang="ar" dir="rtl">{WORDMARK}</span></div>' + _NAV_SCROLL,
                width="content", unsafe_allow_javascript=True)
        with st.container(key="wf_nav", horizontal=True, vertical_alignment="center", gap=None):
            for p in flat:
                state = "on" if p.title == active_title else "off"
                with st.container(key=f"nav_{_slug(p.title)}_{state}", width="content"):
                    st.page_link(p, label=p.title)
        label = f"Filters · {n_active}" if n_active else "Filters"
        with st.popover(label, key="wf_filters"):
            render_filters()


def footer(n_calls: int, provenance_page) -> None:
    """Closing band on every page: badge, note, provenance link, and the audio note."""
    with st.container(key="wf_footer"):
        st.html(f'<div class="wf-footer-brand">{_logo_img("wf-footer-logo")}'
                f'<span class="wf-side-badge">Precomputed demo · {E(str(n_calls))} calls</span></div>'
                '<p class="wf-side-note">Voice Intelligence • Call Analytics. Results were computed offline; '
                'no live inference runs in this app.</p>')
        st.page_link(provenance_page, label="Provenance & limitations")
        st.caption("Audio recordings are not included in this demo package.")


def plural(n: int, singular: str, plural_form: str | None = None) -> str:
    """``plural(1, "call") -> "1 call"``, ``plural(4, "call") -> "4 calls"``."""
    word = singular if n == 1 else (plural_form or singular + "s")
    return f"{n} {word}"


def card(key: str, **kwargs):
    """Bordered container that picks up the shared card styling via its key class."""
    return st.container(border=True, key=f"card_{key}", **kwargs)


def hero(eyebrow: str, title: str, body: str, chips: list[str] | None = None, accent: str = "") -> None:
    """Landing hero. ``accent`` is a trailing part of ``title`` drawn with the cyan→violet gradient."""
    if accent and title.endswith(accent):
        head = title[: -len(accent)]
        title_html = f'{E(head)}<span class="wf-grad">{E(accent)}</span>'
    else:
        title_html = E(title)
    stack = " / ".join(E(c) for c in chips or [])
    st.html(f"""
    <section class="wf-hero">
      <p class="wf-hero-kicker">{E(eyebrow)}</p>
      <p class="wf-hero-ar" lang="ar" dir="rtl">{WORDMARK}</p>
      <h1 class="wf-hero-title">{title_html}</h1>
      <p class="wf-hero-body">{E(body)}</p>
      <p class="wf-hero-stack">{stack}</p>
    </section>
    """)


def page_header(eyebrow: str, title: str, body: str) -> None:
    st.html(f"""
    <header class="wf-page-header">
      <p class="wf-eyebrow">{E(eyebrow)}</p>
      <h1 class="wf-page-title">{E(title)}</h1>
      <p class="wf-page-body">{E(body)}</p>
    </header>
    """)


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    """items: (label, value, footnote)."""
    cells = "".join(
        f'<div class="wf-kpi"><p class="wf-kpi-label">{E(label)}</p>'
        f'<p class="wf-kpi-value">{E(value)}</p><p class="wf-kpi-foot">{E(foot)}</p></div>'
        for label, value, foot in items
    )
    st.html(f'<div class="wf-kpis wf-kpis-{len(items)}">{cells}</div>')


def scope_banner(n_shown: int, n_total: int, filters_active: bool, extra: str = "") -> None:
    if filters_active:
        state, text = "filtered", f"Filtered view · {n_shown} of {n_total} calls match the filters"
    else:
        state, text = "all", f"All {n_total} calls · no filters applied"
    extra_html = f'<span class="wf-scope-extra">{E(extra)}</span>' if extra else ""
    st.html(f'<div class="wf-scope wf-scope-{state}"><span class="wf-scope-dot"></span>'
            f'<span>{E(text)}</span>{extra_html}</div>')


def section_title(title: str, caption: str = "") -> None:
    cap = f'<p class="wf-section-caption">{E(caption)}</p>' if caption else ""
    st.html(f'<div class="wf-section"><h3 class="wf-section-title">{E(title)}</h3>{cap}</div>')


def sentiment_pill(label: str) -> str:
    label = str(label).lower()
    icon = SENTIMENT_ICON.get(label, "○")
    return f'<span class="wf-pill wf-pill-{E(label)}">{icon} {E(label.title())}</span>'


def empty_state(title: str, body: str) -> None:
    st.html(f'<div class="wf-empty"><p class="wf-empty-title">{E(title)}</p>'
            f'<p class="wf-empty-body">{E(body)}</p></div>')


def text_block(label: str, text: str, tone: str = "default") -> None:
    body = E(text.strip()) if text and text.strip() else '<em class="wf-muted">Not provided in source data.</em>'
    st.html(f'<div class="wf-text-block wf-tone-{E(tone)}"><p class="wf-text-label">{E(label)}</p>'
            f'<p class="wf-text-body">{body}</p></div>')


def html_table(df: pd.DataFrame, formats: Mapping[str, str] | None = None, label: str = "") -> None:
    """Display-only table. Columns listed in ``formats`` are numeric and drawn in the mono face."""
    formats = formats or {}
    head = "".join(f'<th scope="col" class="{"wf-num" if c in formats else ""}">{E(str(c))}</th>'
                   for c in df.columns)
    rows = []
    for rec in df.itertuples(index=False):
        cells = []
        for col, val in zip(df.columns, rec):
            if col in formats and pd.notna(val):
                cells.append(f'<td class="wf-num">{E(format(val, formats[col]))}</td>')
            else:
                cells.append(f"<td>{E(str(val))}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    aria = f' aria-label="{E(label)}"' if label else ""
    st.html(f'<div class="wf-table-wrap"><table class="wf-table"{aria}><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def partial_coverage_caption(calls: pd.DataFrame) -> None:
    """Name calls whose closing label is not backed by scored turns near the end of the call."""
    if "closing_sentiment_coverage" not in calls:
        return
    partial = calls[calls["closing_sentiment_coverage"] == "partial"]
    if not partial.empty:
        st.caption("Partial closing coverage: " + "; ".join(
            f"{r.call_id} (scored customer turns end at {format_timestamp(r.last_scored_turn_end_sec)} of "
            f"{format_timestamp(r.duration_sec)})" for r in partial.itertuples())
            + ". Closing labels for these calls may not reflect how the call ended.")


def highlight(text: str, query: str) -> str:
    """Escape ``text`` and wrap case-insensitive matches of ``query`` in <mark>."""
    if not query:
        return E(text)
    parts = re.split(f"({re.escape(query)})", text, flags=re.IGNORECASE)
    return "".join(f"<mark>{E(p)}</mark>" if i % 2 else E(p) for i, p in enumerate(parts))


def transcript_html(turns: pd.DataFrame, sentiment: pd.DataFrame, query: str = "") -> str:
    """Editorial transcript: a mono time column, then speaker, flags, and text.

    Customer turns that were scored show their model label.
    """
    scored = {}
    if not sentiment.empty:
        for row in sentiment.itertuples(index=False):
            scored[round(float(row.start), 2)] = row
    rows = []
    for t in turns.itertuples(index=False):
        role = t.role if t.role in ("agent", "customer") else "unknown"
        meta = f'<span class="wf-turn-role">{E(role.title())}</span>'
        if not t.valid_time_span:
            meta += '<span class="wf-turn-flag" title="Start and end timestamps are equal; ' \
                    'excluded from speech-duration estimates.">zero-length timestamp</span>'
        share = getattr(t, "reference_share", float("nan"))
        if getattr(t, "role_corrected", False):
            meta += f'<span class="wf-turn-flag" title="Automated diarization labelled this segment ' \
                    f'{E(str(t.diarization_role))}; the AppTek reference alignment attributes {share:.0%} of it ' \
                    f'to the {E(role)} (threshold 70%).">role corrected · reference-assisted</span>'
        if getattr(t, "mixed_speaker_segment", False):
            label = f"mixed speakers · {share:.0%} {role}" if getattr(t, "role_source", "") == "reference" \
                else "mixed speakers · role uncertain"
            meta += f'<span class="wf-turn-flag" title="This transcript segment contains speech from both ' \
                    f'parties; only {share:.0%} of it aligns to its main reference speaker.">{E(label)}</span>'
        s = scored.get(round(float(t.start), 2))
        if s is not None and role != "customer":
            meta += '<span class="wf-turn-flag" title="This turn is labelled agent in the transcript, but the ' \
                    'reference-assisted alignment used for sentiment attributes it to the customer.">' \
                    'role conflict · scored as customer</span>'
        if s is not None:
            meta += f'<span class="wf-turn-sent" title="Model probabilities: positive {s.positive:.2f}, ' \
                    f'neutral {s.neutral:.2f}, negative {s.negative:.2f}">' \
                    f'{sentiment_pill(s.sentiment_label)} <span class="wf-muted">' \
                    f'polarity {s.sentiment_polarity:+.2f}</span></span>'
        hit = " wf-turn-hit" if query and query.lower() in t.text.lower() else ""
        rows.append(f'<div class="wf-turn wf-turn-{role}{hit}">'
                    f'<div class="wf-turn-time">{format_timestamp(t.start)}'
                    f'<span>–{format_timestamp(t.end)}</span></div>'
                    f'<div class="wf-turn-main"><div class="wf-turn-meta">{meta}</div>'
                    f'<p class="wf-turn-text">{highlight(t.text, query)}</p></div></div>')
    return f'<div class="wf-chat" role="log" aria-label="Call transcript">{"".join(rows)}</div>'


def sync_call_picker(label: str, options: list[str], key: str, help: str | None = None) -> str | None:
    """Selectbox bound to the shared ``selected_call`` state, robust to changing option lists."""
    if not options:
        return None
    current = st.session_state.get("selected_call")
    if current not in options:
        current = options[0]
    st.session_state[key] = current

    def _on_change():
        st.session_state["selected_call"] = st.session_state[key]

    choice = st.selectbox(label, options, key=key, on_change=_on_change, help=help)
    st.session_state["selected_call"] = choice
    return choice
