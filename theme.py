"""Reusable Visuvate-inspired styling for the Streamlit app."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.elements.lib.image_utils import image_to_url
from streamlit.elements.lib.layout_utils import LayoutConfig

LOGO_PATH = Path(__file__).resolve().parent / "cm-logo.png"


def apply_visuvate_theme() -> None:
    """Apply the design tokens and stable-key component styles to the current page."""
    logo_url = ""
    if LOGO_PATH.is_file():
        logo_url = image_to_url(
            str(LOGO_PATH),
            layout_config=LayoutConfig(width="content"),
            clamp=False,
            channels="RGB",
            output_format="auto",
            image_id="classroom-monitor-header-logo",
        )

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
            --visuvate-ambient-pink: rgba(255, 61, 154, 0.2);
            --visuvate-font-sans: "Geist", Inter, ui-sans-serif, system-ui, sans-serif;
            --visuvate-font-mono: "Geist Mono", "SFMono-Regular", Consolas, monospace;
        }

        html,
        body {
            background: var(--visuvate-canvas-bg);
            color: var(--visuvate-text-primary);
            font-family: var(--visuvate-font-sans);
        }

        [data-testid="stApp"] {
            isolation: isolate;
            background: transparent;
        }

        [data-testid="stAppViewContainer"] {
            background: transparent;
            color: var(--visuvate-text-primary);
            font-family: var(--visuvate-font-sans);
        }

        [data-testid="stApp"]::before {
            position: fixed;
            z-index: -1;
            inset: -18%;
            background:
                radial-gradient(
                    50% 48% at 50% 50%,
                    rgba(0, 153, 255, 0.32),
                    transparent 72%
                ),
                radial-gradient(
                    38% 44% at 54% 46%,
                    rgba(0, 104, 173, 0.24),
                    transparent 78%
                ),
                radial-gradient(
                    56% 42% at 50% 50%,
                    rgba(255, 255, 255, 0.025),
                    transparent 74%
                );
            content: "";
            filter: blur(56px);
            pointer-events: none;
            transform: translate3d(0, 0, 0);
            animation: studio-gradient-drift 18s ease-in-out infinite;
            will-change: transform;
        }

        [data-testid="stApp"]::after {
            position: fixed;
            z-index: -1;
            inset: -18%;
            background: radial-gradient(
                34% 36% at 50% 50%,
                var(--visuvate-ambient-pink),
                transparent 74%
            );
            content: "";
            filter: blur(48px);
            pointer-events: none;
            transform: translate3d(0, 0, 0);
            animation: studio-pink-drift 23s ease-in-out infinite;
            will-change: transform;
        }

        @keyframes studio-gradient-drift {
            0% {
                transform: translate3d(-28%, -24%, 0) scale(1.05) rotate(-1deg);
            }

            14% {
                transform: translate3d(0%, -32%, 0) scale(1.1) rotate(0.7deg);
            }

            29% {
                transform: translate3d(28%, -14%, 0) scale(1.13) rotate(1.4deg);
            }

            43% {
                transform: translate3d(32%, 12%, 0) scale(1.08) rotate(-0.6deg);
            }

            58% {
                transform: translate3d(10%, 30%, 0) scale(1.15) rotate(-1.5deg);
            }

            72% {
                transform: translate3d(-24%, 28%, 0) scale(1.07) rotate(0.6deg);
            }

            86% {
                transform: translate3d(-32%, 0%, 0) scale(1.12) rotate(1.1deg);
            }

            100% {
                transform: translate3d(-28%, -24%, 0) scale(1.05) rotate(-1deg);
            }
        }

        @keyframes studio-pink-drift {
            0% {
                transform: translate3d(24%, 22%, 0) scale(1.06);
            }

            23% {
                transform: translate3d(-14%, 30%, 0) scale(1.14);
            }

            48% {
                transform: translate3d(-32%, -4%, 0) scale(1.08);
            }

            72% {
                transform: translate3d(-5%, -30%, 0) scale(1.16);
            }

            86% {
                transform: translate3d(32%, -10%, 0) scale(1.1);
            }

            100% {
                transform: translate3d(24%, 22%, 0) scale(1.06);
            }
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1360px;
            padding-top: 2rem;
            padding-bottom: 3rem;
            margin-bottom: 10rem;
        }

        [data-testid="stDecoration"] {
            display: none !important;
        }

        [data-testid="stHeader"] {
            position: relative;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            background: rgba(0, 0, 0, 0.28) !important;
            backdrop-filter: blur(22px) saturate(1.2);
            -webkit-backdrop-filter: blur(22px) saturate(1.2);
        }

        [data-testid="stHeader"]::before {
            position: absolute;
            z-index: 1;
            top: 50%;
            left: 50%;
            padding: 0.385rem 0 0.385rem 2.2rem;
            background-image: url("__CLASSROOM_MONITOR_LOGO_URL__");
            background-repeat: no-repeat;
            background-position: left center;
            background-size: 1.55rem 1.55rem;
            color: var(--visuvate-text-primary);
            content: "Classroom Monitor AI";
            font-family: var(--visuvate-font-mono);
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            line-height: 1;
            pointer-events: none;
            transform: translate(-50%, -50%);
            text-transform: uppercase;
            white-space: nowrap;
        }

        [data-testid="stHeaderLogo"],
        [data-testid="stSidebarLogo"] {
            display: none !important;
        }

        [data-testid="stToolbar"] {
            background: transparent !important;
        }

        #MainMenu,
        [data-testid="stMainMenu"],
        footer {
            display: none !important;
        }

        [data-testid="stSidebar"] {
            background: rgba(0, 0, 0, 0.34);
            border-right: 1px solid var(--st-border-color);
            backdrop-filter: blur(22px) saturate(1.18);
            -webkit-backdrop-filter: blur(22px) saturate(1.18);
        }

        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding: 0.75rem 0.65rem 1rem;
        }

        .st-key-sidebar_navigation_section [role="radiogroup"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 2px;
            padding: 3px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            background: rgba(31, 31, 31, 0.48);
            backdrop-filter: blur(18px) saturate(1.15);
            -webkit-backdrop-filter: blur(18px) saturate(1.15);
        }

        .st-key-sidebar_navigation_section [role="radio"] {
            min-height: 2.15rem;
            border: 0 !important;
            border-radius: 8px !important;
            background: transparent !important;
            color: var(--visuvate-text-muted) !important;
            font-family: var(--visuvate-font-sans);
            font-size: 0.78rem;
            font-weight: 500;
            transition:
                background-color 220ms cubic-bezier(0.2, 0.75, 0.25, 1),
                color 180ms ease,
                transform 220ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-sidebar_navigation_section [role="radio"][aria-checked="true"] {
            background: rgba(255, 255, 255, 0.14) !important;
            color: var(--visuvate-text-primary) !important;
            animation: studio-radio-select 280ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-sidebar_navigation_section [role="radio"]:hover {
            color: var(--visuvate-text-primary) !important;
        }

        .st-key-workflow_switcher_v2 [role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            padding: 4px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            background: rgba(31, 31, 31, 0.48);
            backdrop-filter: blur(18px) saturate(1.15);
            -webkit-backdrop-filter: blur(18px) saturate(1.15);
        }

        .st-key-workflow_switcher_v2 [role="radio"] {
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
            transition:
                background-color 220ms cubic-bezier(0.2, 0.75, 0.25, 1),
                color 180ms ease,
                transform 220ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-workflow_switcher_v2 [role="radio"][aria-checked="true"] {
            background: rgba(255, 255, 255, 0.14) !important;
            color: var(--visuvate-text-primary) !important;
            animation: studio-radio-select 280ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-workflow_switcher_v2 [role="radio"]:hover {
            color: var(--visuvate-text-primary) !important;
        }

        .st-key-studio_workspace_view [role="radio"],
        .st-key-studio_prediction_filter [role="radio"] {
            transition:
                background-color 220ms cubic-bezier(0.2, 0.75, 0.25, 1),
                color 180ms ease,
                transform 220ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-studio_prediction_filter [role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            align-items: flex-start;
            justify-content: flex-start;
            gap: 0.375rem;
        }

        .st-key-studio_prediction_filter [role="radio"] {
            flex: 0 0 auto !important;
            width: max-content !important;
            max-width: 100%;
        }

        .st-key-studio_workspace_view [role="radio"][aria-checked="true"],
        .st-key-studio_prediction_filter [role="radio"][aria-checked="true"] {
            animation: studio-radio-select 280ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        [data-testid="stAppViewContainer"] [role="radiogroup"] [role="radio"]:active {
            transform: scale(0.97);
        }

        @keyframes studio-radio-select {
            0% {
                transform: scale(0.97);
                filter: brightness(0.86);
            }

            68% {
                transform: scale(1.015);
            }

            100% {
                transform: scale(1);
                filter: brightness(1);
            }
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
            border: 1px solid rgba(255, 255, 255, 0.15);
            background: rgba(255, 255, 255, 0.12);
            color: var(--visuvate-text-primary);
            backdrop-filter: blur(14px) saturate(1.15);
            -webkit-backdrop-filter: blur(14px) saturate(1.15);
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:disabled {
            opacity: 1;
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
            border: 1px solid rgba(255, 255, 255, 0.06);
            background: rgba(255, 255, 255, 0.025);
            color: var(--visuvate-text-muted);
            backdrop-filter: blur(14px) saturate(1.15);
            -webkit-backdrop-filter: blur(14px) saturate(1.15);
        }

        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
            border-color: rgba(255, 255, 255, 0.14);
            background: rgba(255, 255, 255, 0.08);
            color: var(--visuvate-text-primary);
        }

        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"],
        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"] {
            transition:
                background-color 180ms ease,
                border-color 180ms ease,
                color 180ms ease,
                transform 180ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"]:hover {
            transform: translateY(-1px);
        }

        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"] {
            border: 1px solid rgba(255, 255, 255, 0.13);
            background: rgba(255, 255, 255, 0.045);
            backdrop-filter: blur(14px) saturate(1.15);
            -webkit-backdrop-filter: blur(14px) saturate(1.15);
        }

        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"]:hover {
            border-color: rgba(255, 255, 255, 0.24);
            background: rgba(255, 255, 255, 0.1);
        }

        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"] {
            border: 1px solid rgba(0, 153, 255, 0.34);
            background: rgba(0, 153, 255, 0.18);
            backdrop-filter: blur(14px) saturate(1.15);
            -webkit-backdrop-filter: blur(14px) saturate(1.15);
        }

        [data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"]:hover {
            border-color: rgba(0, 153, 255, 0.58);
            background: rgba(0, 153, 255, 0.28);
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
            border: 1px solid rgba(255, 255, 255, 0.88);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.86);
            color: var(--visuvate-canvas-bg);
            font-family: var(--visuvate-font-sans);
            font-weight: 600;
            backdrop-filter: blur(14px) saturate(1.2);
            -webkit-backdrop-filter: blur(14px) saturate(1.2);
            transition:
                background-color 180ms ease,
                border-color 180ms ease,
                color 180ms ease,
                transform 180ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-pill_cta button:hover {
            border-color: rgba(0, 153, 255, 0.8);
            background: rgba(0, 153, 255, 0.82);
            color: var(--visuvate-canvas-bg);
            transform: translateY(-1px);
        }

        .st-key-pill_cta button:focus-visible {
            outline: 2px solid var(--visuvate-accent-primary);
            outline-offset: 3px;
        }

        .st-key-pill_cta [data-testid="stBaseButton-secondary"] {
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.06);
            color: var(--visuvate-text-primary);
            backdrop-filter: blur(14px) saturate(1.15);
            -webkit-backdrop-filter: blur(14px) saturate(1.15);
        }

        .st-key-pill_cta [data-testid="stBaseButton-secondary"]:hover {
            border-color: rgba(255, 255, 255, 0.34);
            background: rgba(255, 255, 255, 0.12);
            color: var(--visuvate-text-primary);
        }

        .st-key-secondary_action button {
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.045);
            color: var(--visuvate-text-primary);
            backdrop-filter: blur(14px) saturate(1.15);
            -webkit-backdrop-filter: blur(14px) saturate(1.15);
            transition:
                background-color 180ms ease,
                border-color 180ms ease,
                color 180ms ease,
                transform 180ms cubic-bezier(0.2, 0.75, 0.25, 1);
        }

        .st-key-secondary_action button:hover {
            border-color: rgba(255, 255, 255, 0.26);
            background: rgba(255, 255, 255, 0.1);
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
            [data-testid="stApp"]::before,
            [data-testid="stApp"]::after {
                animation: none;
                will-change: auto;
            }

            .st-key-pill_cta button,
            .st-key-secondary_action button,
            [data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"],
            [data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"],
            [data-testid="stAppViewContainer"] [role="radiogroup"] [role="radio"],
            [data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
            [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
                transition: none !important;
            }

            [data-testid="stAppViewContainer"]
            [role="radiogroup"]
            [role="radio"][aria-checked="true"] {
                animation: none !important;
            }

            [data-testid="stAppViewContainer"] [data-testid^="stBaseButton-"]:hover,
            [data-testid="stAppViewContainer"] [role="radiogroup"] [role="radio"]:active {
                transform: none;
            }
        }
        </style>
        """.replace("__CLASSROOM_MONITOR_LOGO_URL__", logo_url)
    )
