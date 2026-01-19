# Python Portfolio

This repository contains professional Python code samples demonstrating algorithmic thinking, clean code practices, and software engineering principles.

## Project Overview

This portfolio showcases two main algorithmic implementations:

1. **Graph Algorithms & Data Structures** - Efficient implementations of common graph algorithms
2. **Image Processing Utilities** - Core algorithms for image manipulation and analysis

## Code Quality Standards

- ✅ **PEP 8 Compliant** - Follows Python style guide
- ✅ **Type Hints** - Full type annotations for clarity
- ✅ **Comprehensive Docstrings** - Clear documentation following Google style
- ✅ **Modular & Reusable** - Functions designed for composition
- ✅ **Efficient Algorithms** - Optimized time and space complexity
- ✅ **Unit Tested** - Test coverage for critical functions

## Project Structure

```
python-portfolio-msc/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── graph_algorithms.py
│   └── image_processing.py
└── tests/
    ├── __init__.py
    ├── test_graph_algorithms.py
    └── test_image_processing.py
```

## Installation

```bash
# Clone repository
git clone hhttps://github.com/dominicazuka/python-portfolio-msc.git
cd python-portfolio-msc

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage Examples

### Graph Algorithms

```python
from src.graph_algorithms import Graph, dijkstra_shortest_path

# Create graph
graph = Graph()
graph.add_edge('A', 'B', 4)
graph.add_edge('A', 'C', 2)
graph.add_edge('B', 'C', 1)

# Find shortest path
distance, path = dijkstra_shortest_path(graph, 'A', 'B')
print(f"Distance: {distance}, Path: {path}")
```

### Image Processing

```python
from src.image_processing import GaussianBlur, EdgeDetector

# Apply Gaussian blur
blur = GaussianBlur(kernel_size=5, sigma=1.0)
blurred = blur.apply(image_array)

# Detect edges
edge_detector = EdgeDetector(method='sobel')
edges = edge_detector.detect(image_array)
```

## Performance Notes

- Graph algorithms use adjacency lists for O(V+E) efficiency
- Image processing uses NumPy vectorization for optimal performance
- All algorithms handle edge cases and input validation

## Author

Precious Ikemefuna Azuka
- Email: precious.ikemefuna.azuka@student.nhlstenden.com
- GitHub: https://github.com/dominicazuka

---

This code demonstrates proficiency in Python programming, algorithmic design, and professional software development practices.
