"""Shared formatting and utility functions for the Streamlit app."""

from typing import Union


def format_number(value: Union[float, int], decimals: int = 2) -> str:
    """Format a 0-1 ratio as a percentage string (e.g., 0.9952 -> '99.52%')."""
    return f"{value * 100:.{decimals}f}%"


def format_count(value: int) -> str:
    """Format an integer with comma thousands separators (e.g., 152687 -> '152,687')."""
    return f"{int(value):,}"


def styled_metric_card(label: str, value: str, color: str = "#3498db") -> str:
    """Return HTML for a colored metric card with label and value."""
    return f"""
    <div style="
        background: linear-gradient(135deg, {color}22 0%, {color}11 100%);
        border-left: 4px solid {color};
        border-radius: 8px;
        padding: 18px 20px;
        margin: 6px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    ">
        <div style="color: #6c757d; font-size: 13px; text-transform: uppercase;
                    letter-spacing: 0.5px; font-weight: 600;">{label}</div>
        <div style="color: {color}; font-size: 28px; font-weight: 700;
                    margin-top: 6px;">{value}</div>
    </div>
    """
