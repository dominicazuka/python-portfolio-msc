"""
Python Portfolio

High-quality algorithmic implementations showcasing professional Python code.
"""

from .graph_algorithms import Graph, dijkstra_shortest_path, breadth_first_search, detect_cycle
from .image_processing import GaussianBlur, SobelEdgeDetector, CannyEdgeDetector

__version__ = "1.0.0"
__author__ = "Precious Ikemefuna Azuka"

__all__ = [
    "Graph",
    "dijkstra_shortest_path",
    "breadth_first_search",
    "detect_cycle",
    "GaussianBlur",
    "SobelEdgeDetector",
    "CannyEdgeDetector",
]
