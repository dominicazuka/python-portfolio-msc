"""
Comprehensive unit tests for image processing algorithms.

Tests edge cases and validates algorithm implementations.
"""

import unittest
import numpy as np
from src.image_processing import GaussianBlur, SobelEdgeDetector, CannyEdgeDetector


class TestGaussianBlur(unittest.TestCase):
    """Test cases for Gaussian blur filter."""
    
    def test_blur_initialization(self) -> None:
        """Test proper initialization."""
        blur = GaussianBlur(kernel_size=5, sigma=1.0)
        self.assertEqual(blur.kernel_size, 5)
        self.assertEqual(blur.sigma, 1.0)
    
    def test_invalid_kernel_size(self) -> None:
        """Test that even kernel sizes are rejected."""
        with self.assertRaises(ValueError):
            GaussianBlur(kernel_size=4)
    
    def test_kernel_normalization(self) -> None:
        """Test that kernel sums to 1."""
        blur = GaussianBlur(kernel_size=5, sigma=1.0)
        self.assertAlmostEqual(blur.kernel.sum(), 1.0, places=5)
    
    def test_blur_grayscale_image(self) -> None:
        """Test blurring a grayscale image."""
        image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        blur = GaussianBlur(kernel_size=5, sigma=1.0)
        blurred = blur.apply(image)
        
        self.assertEqual(blurred.shape, image.shape)
        self.assertEqual(blurred.dtype, image.dtype)
    
    def test_blur_color_image(self) -> None:
        """Test blurring a color image."""
        image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        blur = GaussianBlur(kernel_size=5, sigma=1.0)
        blurred = blur.apply(image)
        
        self.assertEqual(blurred.shape, image.shape)
        self.assertEqual(blurred.dtype, image.dtype)
    
    def test_blur_invalid_input(self) -> None:
        """Test that invalid inputs raise errors."""
        blur = GaussianBlur()
        
        with self.assertRaises(ValueError):
            blur.apply([1, 2, 3])  # Not numpy array
        
        with self.assertRaises(ValueError):
            blur.apply(np.array([]))  # Empty array


class TestSobelEdgeDetector(unittest.TestCase):
    """Test cases for Sobel edge detector."""
    
    def test_sobel_initialization(self) -> None:
        """Test proper initialization."""
        detector = SobelEdgeDetector(use_magnitude=True)
        self.assertTrue(detector.use_magnitude)
    
    def test_sobel_on_grayscale(self) -> None:
        """Test Sobel on grayscale image."""
        # Create simple test image
        image = np.zeros((10, 10), dtype=np.uint8)
        image[2:8, 2:8] = 255  # White square
        
        detector = SobelEdgeDetector(use_magnitude=True)
        edges = detector.apply(image)
        
        self.assertEqual(edges.shape, image.shape)
    
    def test_sobel_on_color(self) -> None:
        """Test Sobel on color image."""
        image = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)
        detector = SobelEdgeDetector(use_magnitude=True)
        edges = detector.apply(image)
        
        self.assertEqual(edges.ndim, 2)  # Returns 2D edge map
    
    def test_angle_detection(self) -> None:
        """Test gradient angle computation."""
        image = np.zeros((10, 10), dtype=np.uint8)
        image[2:8, 2:8] = 255
        
        detector = SobelEdgeDetector(use_magnitude=False)
        angles = detector.apply(image)
        
        # Angles should be in valid range
        self.assertTrue(np.all(angles >= -np.pi))
        self.assertTrue(np.all(angles <= np.pi))


class TestCannyEdgeDetector(unittest.TestCase):
    """Test cases for Canny edge detector."""
    
    def test_canny_initialization(self) -> None:
        """Test proper initialization."""
        detector = CannyEdgeDetector(sigma=1.4, low_threshold=0.1, high_threshold=0.3)
        self.assertEqual(detector.sigma, 1.4)
    
    def test_invalid_thresholds(self) -> None:
        """Test that invalid thresholds raise error."""
        with self.assertRaises(ValueError):
            CannyEdgeDetector(low_threshold=0.5, high_threshold=0.2)
    
    def test_canny_on_image(self) -> None:
        """Test Canny edge detection."""
        # Create test image with edges
        image = np.zeros((30, 30), dtype=np.uint8)
        image[10:20, 10:20] = 255
        
        detector = CannyEdgeDetector()
        edges = detector.apply(image)
        
        self.assertEqual(edges.shape, image.shape)
        self.assertEqual(edges.dtype, image.dtype)
        
        # Should detect some edges
        self.assertGreater(np.sum(edges > 0), 0)
    
    def test_canny_binary_output(self) -> None:
        """Test that Canny output is binary or mostly binary."""
        image = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        detector = CannyEdgeDetector()
        edges = detector.apply(image)
        
        # Output should be mostly 0 and 255
        unique_vals = np.unique(edges)
        self.assertLessEqual(len(unique_vals), 3)  # 0, 255, and maybe some intermediate


if __name__ == '__main__':
    unittest.main()
