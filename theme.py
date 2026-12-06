"""Reusable Visuvate-inspired styling for the Streamlit app."""

from __future__ import annotations

import streamlit as st


def apply_visuvate_theme() -> None:
    """Apply the design tokens and stable-key component styles to the current page."""
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@400;500;600;700&display=swap');

        :root {
            --st-primary-color: #0099FF;
            --st-border-color: #292929;
            --visuvate-canvas-bg: #000000;
            --visuvate-card-surface: #0A0A0A;
            --visuvate-subtle-surface: #1F1F1F;
            --visuvate-text-primary: #FFFFFF;
            --visuvate-text-muted: #9A9A9A;
            --visuvate-accent-primary: var(--st-primary-color);
            --visuvate-font-sans: "Geist", Inter, ui-sans-serif, system-ui, sans-serif;
            --visuvate-font-mono: "Geist Mono", "SFMono-Regular", Consolas, monospace;
        }

        html,
        body,
        [data-testid="stAppViewContainer"] {
            background: var(--visuvate-canvas-bg);
            color: var(--visuvate-text-primary);
            font-family: var(--visuvate-font-sans);
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1360px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stDecoration"] {
            display: none !important;
        }

        #MainMenu,
        [data-testid="stMainMenu"],
        footer {
            display: none !important;
        }

        [data-testid="stSidebar"] {
            background: var(--visuvate-canvas-bg);
            border-right: 1px solid var(--st-border-color);
        }

        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding: 0.75rem 0.65rem 1rem;
        }

        .workspace-sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-height: 2rem;
            margin: 0.2rem 0 1rem;
            color: var(--visuvate-text-primary);
            font-family: var(--visuvate-font-mono);
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.06em;
        }

        .workspace-sidebar-brand-mark {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.8rem;
            height: 1.8rem;
            border: 1px solid var(--st-border-color);
            border-radius: 6px;
            background: var(--visuvate-subtle-surface);
            color: var(--visuvate-text-primary);
            letter-spacing: -0.05em;
        }

        .st-key-sidebar_nav_section [role="radiogroup"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 2px;
            padding: 3px;
            border: 1px solid var(--st-border-color);
            border-radius: 12px;
            background: #141414;
        }

        .st-key-sidebar_nav_section [role="radio"] {
            min-height: 2.15rem;
            border: 0 !important;
            border-radius: 8px !important;
            background: transparent !important;
            color: var(--visuvate-text-muted) !important;
            font-family: var(--visuvate-font-sans);
            font-size: 0.78rem;
            font-weight: 500;
            transition: background-color 140ms ease, color 140ms ease;
        }

        .st-key-sidebar_nav_section [role="radio"][aria-checked="true"] {
            background: #303030 !important;
            color: var(--visuvate-text-primary) !important;
        }

        .st-key-sidebar_nav_section [role="radio"]:hover {
            color: var(--visuvate-text-primary) !important;
        }

        .st-key-workflow_tab_switcher [role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            padding: 4px;
            border: 1px solid var(--st-border-color);
            border-radius: 12px;
            background: #141414;
        }

        .st-key-workflow_tab_switcher [role="radio"] {
            flex: 1 1 auto;
            min-width: max-content;
            min-height: 2.3rem;
            padding-inline: 0.75rem;
            border: 0 !important;
            border-radius: 8px !important;
            background: transparent !important;
            color: var(--visuvate-text-muted) !important;
            font-family: var(--visuvate-font-sans);
            font-size: 0.8rem;
            font-weight: 500;
            transition: background-color 140ms ease, color 140ms ease;
        }

        .st-key-workflow_tab_switcher [role="radio"][aria-checked="true"] {
            background: #303030 !important;
            color: var(--visuvate-text-primary) !important;
        }

        .st-key-workflow_tab_switcher [role="radio"]:hover {
            color: var(--visuvate-text-primary) !important;
        }

        .workspace-sidebar-heading {
            margin: 0.35rem 0 0.55rem;
            color: var(--visuvate-text-muted);
            font-family: var(--visuvate-font-mono);
            font-size: 0.66rem;
            font-weight: 500;
            letter-spacing: 0.09em;
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
            min-height: 2.8rem;
            justify-content: flex-start;
            padding-inline: 0.7rem;
            border-radius: 8px;
            font-family: var(--visuvate-font-sans);
            font-weight: 500;
            text-align: left;
            transition:
                background-color 140ms ease,
                border-color 140ms ease,
                color 140ms ease;
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
            border: 1px solid #292929;
            background: #242424;
            color: var(--visuvate-text-primary);
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:disabled {
            opacity: 1;
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
            border: 1px solid transparent;
            background: transparent;
            color: var(--visuvate-text-muted);
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
            border-color: var(--st-border-color);
            background: var(--visuvate-subtle-surface);
            color: var(--visuvate-text-primary);
        }

        .workspace-asset-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            min-height: 2.55rem;
            border-bottom: 1px solid var(--st-border-color);
            color: var(--visuvate-text-primary);
            font-size: 0.82rem;
        }

        .workspace-asset-ready,
        .workspace-asset-missing {
            font-family: var(--visuvate-font-mono);
            font-size: 0.63rem;
            letter-spacing: 0.05em;
        }

        .workspace-asset-ready {
            color: var(--visuvate-accent-primary);
        }

        .workspace-asset-missing {
            color: var(--visuvate-text-muted);
        }

        .st-key-kpi_card [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--visuvate-card-surface);
            border: 1px solid var(--st-border-color);
            border-radius: 12px;
            padding: 1rem 1.25rem;
        }

        .st-key-kpi_card [data-testid="stMetricValue"] {
            color: var(--visuvate-text-primary);
            font-size: clamp(2rem, 3.2vw, 3rem);
            font-weight: 600;
            letter-spacing: -0.065em;
            line-height: 1;
        }

        .st-key-kpi_card [data-testid="stMetricLabel"] {
            color: var(--visuvate-text-muted);
            font-family: var(--visuvate-font-mono);
            font-size: 0.68rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .st-key-inspector_panel {
            background: var(--visuvate-card-surface);
            border: 1px solid var(--st-border-color);
            border-radius: 8px;
            padding: 1rem;
        }

        .studio-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1.5rem;
            min-height: 7rem;
            padding: 0.75rem 0 1.5rem;
            border-bottom: 1px solid var(--st-border-color);
        }

        .studio-eyebrow,
        .studio-inspector-heading,
        .studio-canvas-kicker {
            color: var(--visuvate-text-muted);
            font-family: var(--visuvate-font-mono);
            font-size: 0.68rem;
            font-weight: 500;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .studio-title {
            margin: 0.45rem 0 0;
            color: var(--visuvate-text-primary);
            font-family: var(--visuvate-font-sans);
            font-size: clamp(1.7rem, 3vw, 2.45rem);
            font-weight: 600;
            letter-spacing: -0.055em;
            line-height: 1.05;
        }

        .studio-description {
            margin: 0.55rem 0 0;
            color: var(--visuvate-text-muted);
            font-size: 0.9rem;
        }

        .studio-status {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding-bottom: 0.25rem;
            color: var(--visuvate-text-muted);
            font-family: var(--visuvate-font-mono);
            font-size: 0.68rem;
            letter-spacing: 0.06em;
            white-space: nowrap;
        }

        .studio-status-dot {
            width: 0.5rem;
            height: 0.5rem;
            border-radius: 999px;
            background: var(--visuvate-accent-primary);
        }

        .studio-canvas-kicker {
            margin-bottom: 0.4rem;
        }

        .studio-inspector-heading {
            margin: 0.75rem 0 0.25rem;
        }

        .st-key-pill_cta {
            padding-block: 0.25rem;
        }

        .st-key-pill_cta button {
            min-height: 2.5rem;
            padding-inline: 1.25rem;
            border: 1px solid var(--visuvate-text-primary);
            border-radius: 999px;
            background: var(--visuvate-text-primary);
            color: var(--visuvate-canvas-bg);
            font-family: var(--visuvate-font-sans);
            font-weight: 600;
            transition:
                background-color 140ms ease,
                border-color 140ms ease,
                color 140ms ease,
                transform 140ms ease;
        }

        .st-key-pill_cta button:hover {
            border-color: var(--visuvate-accent-primary);
            background: var(--visuvate-accent-primary);
            color: var(--visuvate-canvas-bg);
            transform: translateY(-1px);
        }

        .st-key-pill_cta button:focus-visible {
            outline: 2px solid var(--visuvate-accent-primary);
            outline-offset: 3px;
        }

        .st-key-pill_cta [data-testid="stBaseButton-secondary"] {
            border: 1px solid var(--st-border-color);
            border-radius: 999px;
            background: transparent;
            color: var(--visuvate-text-primary);
        }

        .st-key-pill_cta [data-testid="stBaseButton-secondary"]:hover {
            border-color: var(--visuvate-text-muted);
            background: transparent;
            color: var(--visuvate-text-primary);
        }

        .st-key-secondary_action button {
            border: 1px solid var(--st-border-color);
            border-radius: 8px;
            background: transparent;
            color: var(--visuvate-text-primary);
            transition:
                background-color 140ms ease,
                border-color 140ms ease,
                color 140ms ease;
        }

        .st-key-secondary_action button:hover {
            border-color: var(--visuvate-text-muted);
            background: var(--visuvate-subtle-surface);
            color: var(--visuvate-text-primary);
        }

        [data-testid="stExpander"] {
            border: 0;
            border-bottom: 1px solid var(--st-border-color);
            border-radius: 0;
            background: transparent;
        }

        [data-testid="stExpander"] summary {
            padding-block: 0.9rem;
            color: var(--visuvate-text-primary);
            font-family: var(--visuvate-font-sans);
            font-weight: 500;
        }

        [data-testid="stExpander"] summary:hover {
            color: var(--visuvate-accent-primary);
        }

        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            border: 0;
            background: transparent;
            color: var(--visuvate-text-muted);
        }

        input,
        textarea,
        select {
            font-family: var(--visuvate-font-sans);
        }

        code,
        pre,
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
        }

        @media (max-width: 760px) {
            [data-testid="stMainBlockContainer"] {
                padding: 1.25rem 1rem 2rem;
            }

            .st-key-kpi_card,
            .st-key-inspector_panel {
                padding: 0.875rem;
            }

            .st-key-pill_cta button {
                min-height: 2.75rem;
            }

            [data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
            [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
                min-height: 2.75rem;
            }

            .studio-header {
                align-items: flex-start;
                flex-direction: column;
                gap: 0.75rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .st-key-pill_cta button,
            .st-key-secondary_action button,
            .st-key-sidebar_nav_section [role="radio"],
            .st-key-workflow_tab_switcher [role="radio"],
            [data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
            [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
                transition: none;
            }

            .st-key-pill_cta button:hover {
                transform: none;
            }
        }
        </style>
        """
    )
