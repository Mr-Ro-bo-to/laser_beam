"""
Plotting backends for laser_beam.

Two modules sit side by side and do not share code:

    visualize_mpl     matplotlib, static figures, the publication backend.
                      Owns plot_1D, plot_2D, plot_1D_obs.

    visualize_plotly  plotly, interactive HTML, meant for browsing data and
                      for the planned streamlit UI.
                      Owns plot_1D_plotly, plot_2D_plotly.

The matplotlib names stay unprefixed, so every existing call keeps working.
The plotly names carry a '_plotly' suffix, so the two never shadow each other
in the flat 'laser_beam' namespace.

The preparation logic (complex reduction, unit negotiation, label building) is
deliberately written out twice, once per backend. Each module then reads
top to bottom on its own, and a change to one backend cannot break the other.
"""

from .visualize_mpl import *
from .visualize_plotly import *
