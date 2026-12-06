"""Shared custom sidebar navigation for the Streamlit workspace."""

from __future__ import annotations

import streamlit as st

WORKFLOWS = (
    "Analyze Video",
    "Results",
    "Timeline",
    "Teacher Report",
    "Compare Lessons",
    "Model Evaluation",
    "Limitations",
)

_PAGES = (
    ("Home", "app.py", ":material/home:"),
    ("Live Camera", "pages/2_Live_Camera.py", ":material/videocam:"),
)


def render_workspace_sidebar(
    *,
    current_page: str,
    asset_status: dict[str, bool],
) -> str:
    """Render the Pages/Assets sidebar and return the selected workflow."""
    st.session_state.setdefault("selected_workflow", "Analyze Video")
    if st.session_state["selected_workflow"] not in WORKFLOWS:
        st.session_state["selected_workflow"] = "Analyze Video"

    st.html(
        """
        <div class="workspace-topbar">
            <div class="workspace-topbar-brand">
                <span class="workspace-topbar-brand-mark">CM</span>
                <span>CLASSROOM MONITOR AI</span>
            </div>
        </div>
        """
    )

    with st.sidebar:
        section = st.segmented_control(
            "Navigation section",
            ["Pages", "Assets"],
            default="Pages",
            key="sidebar_navigation_section",
            label_visibility="collapsed",
            width="stretch",
        )
        st.divider()

        if section == "Pages":
            st.html('<div class="workspace-sidebar-heading">PAGES</div>')
            for label, page, icon in _PAGES:
                active = label == current_page
                if st.button(
                    label,
                    key=f"sidebar_page_{label.lower().replace(' ', '_')}",
                    icon=icon,
                    type="primary" if active else "secondary",
                    disabled=active,
                    width="stretch",
                ):
                    st.switch_page(page)
        else:
            st.html('<div class="workspace-sidebar-heading">RUNTIME ASSETS</div>')
            for label, available in asset_status.items():
                status = "READY" if available else "MISSING"
                state_class = "workspace-asset-ready" if available else "workspace-asset-missing"
                st.html(
                    f"""
                    <div class="workspace-asset-row">
                        <span class="workspace-asset-name">{label}</span>
                        <span class="{state_class}">{status}</span>
                    </div>
                    """
                )

        st.divider()
        st.caption("Anonymous visual-behavior analysis · MVP")

    return st.session_state["selected_workflow"]
