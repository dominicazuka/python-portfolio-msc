"""
Graph Algorithms Module

This module implements fundamental graph algorithms with efficient data structures
and comprehensive functionality for network analysis and pathfinding.

Author: Precious Ikemefuna Azuka
"""

from collections import defaultdict, deque
from typing import Dict, List, Tuple, Set, Optional
import heapq


class Graph:
    """
    Undirected weighted graph implemented using adjacency list representation.
    
    Attributes:
        vertices (set): Set of all vertices in the graph
        edges (dict): Adjacency list mapping vertices to neighbors with weights
    
    Time Complexity:
        - add_vertex: O(1)
        - add_edge: O(1)
        - neighbors: O(degree of vertex)
    """
    
    def __init__(self) -> None:
        """Initialize an empty graph."""
        self.vertices: Set[str] = set()
        self.edges: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    
    def add_vertex(self, vertex: str) -> None:
        """
        Add a vertex to the graph.
        
        Args:
            vertex: Label of the vertex to add
        
        Raises:
            ValueError: If vertex is None or empty
        """
        if not vertex:
            raise ValueError("Vertex cannot be None or empty")
        self.vertices.add(vertex)
    
    def add_edge(self, u: str, v: str, weight: float = 1.0) -> None:
        """
        Add an undirected edge between vertices u and v.
        
        Args:
            u: First vertex
            v: Second vertex
            weight: Edge weight (default: 1.0)
        
        Raises:
            ValueError: If weight is negative
        """
        if weight < 0:
            raise ValueError("Edge weight cannot be negative")
        
        self.add_vertex(u)
        self.add_vertex(v)
        
        # Add both directions for undirected graph
        self.edges[u].append((v, weight))
        self.edges[v].append((u, weight))
    
    def neighbors(self, vertex: str) -> List[Tuple[str, float]]:
        """
        Get all neighbors of a vertex with their edge weights.
        
        Args:
            vertex: The vertex to query
        
        Returns:
            List of (neighbor, weight) tuples
        
        Raises:
            ValueError: If vertex doesn't exist in graph
        """
        if vertex not in self.vertices:
            raise ValueError(f"Vertex '{vertex}' not in graph")
        return self.edges[vertex]
    
    def __repr__(self) -> str:
        """Return string representation of the graph."""
        return f"Graph(vertices={self.vertices}, edges={dict(self.edges)})"


def dijkstra_shortest_path(
    graph: Graph, 
    start: str, 
    end: str
) -> Tuple[float, List[str]]:
    """
    Find shortest path between two vertices using Dijkstra's algorithm.
    
    Uses a min-heap for efficient vertex selection. Handles disconnected graphs
    by returning infinite distance if no path exists.
    
    Args:
        graph: The graph to search
        start: Starting vertex
        end: Ending vertex
    
    Returns:
        Tuple of (distance, path) where:
        - distance: Total path weight (float('inf') if no path exists)
        - path: List of vertices from start to end (empty if no path)
    
    Raises:
        ValueError: If start or end vertices don't exist in graph
    
    Time Complexity: O((V + E) log V) where V = vertices, E = edges
    Space Complexity: O(V)
    
    Example:
        >>> graph = Graph()
        >>> graph.add_edge('A', 'B', 4)
        >>> graph.add_edge('A', 'C', 2)
        >>> distance, path = dijkstra_shortest_path(graph, 'A', 'B')
        >>> print(distance, path)
        4 ['A', 'B']
    """
    if start not in graph.vertices or end not in graph.vertices:
        raise ValueError("Start or end vertex not in graph")
    
    # Initialize distances and previous vertices
    distances: Dict[str, float] = {vertex: float('inf') for vertex in graph.vertices}
    distances[start] = 0
    previous: Dict[str, Optional[str]] = {vertex: None for vertex in graph.vertices}
    
    # Min-heap: (distance, vertex)
    heap: List[Tuple[float, str]] = [(0, start)]
    visited: Set[str] = set()
    
    while heap:
        current_distance, current_vertex = heapq.heappop(heap)
        
        # Skip if already visited
        if current_vertex in visited:
            continue
        
        visited.add(current_vertex)
        
        # Early termination if we reached the end
        if current_vertex == end:
            break
        
        # Skip if we found a better path already
        if current_distance > distances[current_vertex]:
            continue
        
        # Check all neighbors
        for neighbor, weight in graph.neighbors(current_vertex):
            if neighbor in visited:
                continue
            
            new_distance = current_distance + weight
            
            # Update if we found a shorter path
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_vertex
                heapq.heappush(heap, (new_distance, neighbor))
    
    # Reconstruct path
    path: List[str] = []
    if distances[end] != float('inf'):
        current = end
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()
    
    return distances[end], path


def breadth_first_search(graph: Graph, start: str) -> Dict[str, int]:
    """
    Perform breadth-first search to find distances from start vertex.
    
    BFS is optimal for unweighted graphs and explores vertices level by level.
    
    Args:
        graph: The graph to search
        start: Starting vertex
    
    Returns:
        Dictionary mapping each vertex to its distance from start
    
    Raises:
        ValueError: If start vertex doesn't exist
    
    Time Complexity: O(V + E)
    Space Complexity: O(V)
    """
    if start not in graph.vertices:
        raise ValueError(f"Start vertex '{start}' not in graph")
    
    distances: Dict[str, int] = {vertex: -1 for vertex in graph.vertices}
    distances[start] = 0
    
    queue: deque = deque([start])
    
    while queue:
        current = queue.popleft()
        
        for neighbor, _ in graph.neighbors(current):
            if distances[neighbor] == -1:  # Not visited
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    
    return distances


def detect_cycle(graph: Graph) -> bool:
    """
    Detect if the graph contains a cycle using DFS.
    
    Args:
        graph: The graph to check
    
    Returns:
        True if graph contains a cycle, False otherwise
    
    Time Complexity: O(V + E)
    Space Complexity: O(V)
    """
    visited: Set[str] = set()
    rec_stack: Set[str] = set()
    
    def _dfs(vertex: str, parent: Optional[str] = None) -> bool:
        """Helper function for DFS-based cycle detection."""
        visited.add(vertex)
        rec_stack.add(vertex)
        
        for neighbor, _ in graph.neighbors(vertex):
            if neighbor not in visited:
                if _dfs(neighbor, vertex):
                    return True
            elif neighbor in rec_stack and neighbor != parent:
                return True
        
        rec_stack.remove(vertex)
        return False
    
    for vertex in graph.vertices:
        if vertex not in visited:
            if _dfs(vertex):
                return True
    
    return False
