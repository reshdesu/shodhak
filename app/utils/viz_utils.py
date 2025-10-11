"""Visualization utilities for Streamlit app"""

import matplotlib.pyplot as plt
import streamlit as st


def plot_wafer(wafer_map, size=(4, 4)):
    """Plot a wafer map"""
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(wafer_map, cmap='hot', interpolation='nearest')
    ax.axis('off')
    return fig


def show_wafer_grid(wafers, titles=None, cols=4, caption_prefix="Sample"):
    """Display a grid of wafer maps"""
    num_wafers = len(wafers)
    
    cols_list = st.columns(cols)
    for idx, wafer in enumerate(wafers):
        with cols_list[idx % cols]:
            fig = plot_wafer(wafer)
            st.pyplot(fig)
            
            if titles and idx < len(titles):
                st.caption(titles[idx])
            else:
                st.caption(f"{caption_prefix} {idx+1}")
            
            plt.close(fig)

