"""
Comprehensive unit tests for graph algorithms.

Demonstrates test-driven development and edge case handling.
"""

import unittest
from src.graph_algorithms import Graph, dijkstra_shortest_path, breadth_first_search, detect_cycle


class TestGraph(unittest.TestCase):
    """Test cases for Graph class."""
    
    def setUp(self) -> None:
        """Create a fresh graph for each test."""
        self.graph = Graph()
    
    def test_add_vertex(self) -> None:
        """Test adding vertices to graph."""
        self.graph.add_vertex('A')
        self.assertIn('A', self.graph.vertices)
    
    def test_add_duplicate_vertex(self) -> None:
        """Test that adding duplicate vertex doesn't cause issues."""
        self.graph.add_vertex('A')
        self.graph.add_vertex('A')
        self.assertEqual(len(self.graph.vertices), 1)
    
    def test_add_vertex_empty_string(self) -> None:
        """Test that empty string vertex raises error."""
        with self.assertRaises(ValueError):
            self.graph.add_vertex('')
    
    def test_add_edge(self) -> None:
        """Test adding edges."""
        self.graph.add_edge('A', 'B', 5)
        self.assertIn('A', self.graph.vertices)
        self.assertIn('B', self.graph.vertices)
    
    def test_add_edge_negative_weight(self) -> None:
        """Test that negative weights are rejected."""
        with self.assertRaises(ValueError):
            self.graph.add_edge('A', 'B', -1)
    
    def test_neighbors(self) -> None:
        """Test getting neighbors."""
        self.graph.add_edge('A', 'B', 5)
        neighbors = self.graph.neighbors('A')
        self.assertEqual(len(neighbors), 1)
        self.assertEqual(neighbors[0], ('B', 5))


class TestDijkstra(unittest.TestCase):
    """Test cases for Dijkstra's shortest path algorithm."""
    
    def setUp(self) -> None:
        """Create test graph."""
        self.graph = Graph()
        self.graph.add_edge('A', 'B', 4)
        self.graph.add_edge('A', 'C', 2)
        self.graph.add_edge('B', 'C', 1)
        self.graph.add_edge('B', 'D', 5)
        self.graph.add_edge('C', 'D', 8)
        self.graph.add_edge('C', 'E', 10)
        self.graph.add_edge('D', 'E', 2)
    
    def test_direct_path(self) -> None:
        """Test finding direct path."""
        distance, path = dijkstra_shortest_path(self.graph, 'A', 'B')
        self.assertEqual(distance, 4)
        self.assertEqual(path, ['A', 'B'])
    
    def test_shortest_path_through_intermediate(self) -> None:
        """Test shortest path is optimal."""
        distance, path = dijkstra_shortest_path(self.graph, 'A', 'D')
        self.assertEqual(distance, 7)  # A -> C -> B -> D
    
    def test_single_vertex(self) -> None:
        """Test path from vertex to itself."""
        distance, path = dijkstra_shortest_path(self.graph, 'A', 'A')
        self.assertEqual(distance, 0)
        self.assertEqual(path, ['A'])
    
    def test_invalid_vertices(self) -> None:
        """Test that invalid vertices raise error."""
        with self.assertRaises(ValueError):
            dijkstra_shortest_path(self.graph, 'X', 'A')


class TestBreadthFirstSearch(unittest.TestCase):
    """Test cases for BFS algorithm."""
    
    def setUp(self) -> None:
        """Create test graph."""
        self.graph = Graph()
        self.graph.add_edge('A', 'B', 1)
        self.graph.add_edge('A', 'C', 1)
        self.graph.add_edge('B', 'D', 1)
        self.graph.add_edge('C', 'D', 1)
    
    def test_bfs_distances(self) -> None:
        """Test BFS computes correct distances."""
        distances = breadth_first_search(self.graph, 'A')
        self.assertEqual(distances['A'], 0)
        self.assertEqual(distances['B'], 1)
        self.assertEqual(distances['C'], 1)
        self.assertEqual(distances['D'], 2)


class TestCycleDetection(unittest.TestCase):
    """Test cases for cycle detection."""
    
    def test_acyclic_graph(self) -> None:
        """Test detection in acyclic graph."""
        graph = Graph()
        graph.add_edge('A', 'B', 1)
        graph.add_edge('B', 'C', 1)
        self.assertFalse(detect_cycle(graph))
    
    def test_cyclic_graph(self) -> None:
        """Test detection in cyclic graph."""
        graph = Graph()
        graph.add_edge('A', 'B', 1)
        graph.add_edge('B', 'C', 1)
        graph.add_edge('C', 'A', 1)
        self.assertTrue(detect_cycle(graph))


if __name__ == '__main__':
    unittest.main()
