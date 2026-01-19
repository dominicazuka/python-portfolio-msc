"""
Image Processing Module

This module implements fundamental image processing algorithms including filtering,
edge detection, and transformations using NumPy for efficient computation.

Author: Precious Ikemefuna Azuka
"""

from typing import Tuple, Optional
import numpy as np
from abc import ABC, abstractmethod


class ImageFilter(ABC):
    """
    Abstract base class for image filters.
    
    Defines the interface for applying filters to images with standard
    configuration and application methods.
    """
    
    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Apply the filter to an image.
        
        Args:
            image: Input image as numpy array
        
        Returns:
            Filtered image as numpy array
        """
        pass
    
    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        """
        Validate that input is a valid image array.
        
        Args:
            image: Image array to validate
        
        Raises:
            ValueError: If image is invalid
        """
        if not isinstance(image, np.ndarray):
            raise ValueError("Image must be a numpy array")
        if image.size == 0:
            raise ValueError("Image cannot be empty")
        if image.ndim not in (2, 3):
            raise ValueError("Image must be 2D (grayscale) or 3D (color)")


class GaussianBlur(ImageFilter):
    """
    Gaussian blur filter using convolution.
    
    Applies a Gaussian blur to smooth images and reduce noise. Uses 2D convolution
    with a precomputed Gaussian kernel for efficiency.
    
    Attributes:
        kernel_size: Size of the Gaussian kernel (must be odd)
        sigma: Standard deviation of the Gaussian distribution
    
    Time Complexity: O(W * H * K^2) where W=width, H=height, K=kernel_size
    """
    
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0) -> None:
        """
        Initialize Gaussian blur filter.
        
        Args:
            kernel_size: Size of the kernel (default: 5, must be odd)
            sigma: Standard deviation (default: 1.0)
        
        Raises:
            ValueError: If kernel_size is not odd or <= 0
        """
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")
        
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.kernel = self._create_gaussian_kernel()
    
    def _create_gaussian_kernel(self) -> np.ndarray:
        """
        Create a 2D Gaussian kernel.
        
        Returns:
            Normalized 2D Gaussian kernel
        """
        # Create 1D Gaussian kernel
        x = np.arange(self.kernel_size) - self.kernel_size // 2
        gauss_1d = np.exp(-x**2 / (2 * self.sigma**2))
        gauss_1d /= gauss_1d.sum()
        
        # Create 2D kernel as outer product
        kernel_2d = np.outer(gauss_1d, gauss_1d)
        return kernel_2d / kernel_2d.sum()
    
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian blur to image.
        
        Args:
            image: Input image (grayscale or color)
        
        Returns:
            Blurred image with same shape and dtype
        """
        self._validate_image(image)
        
        if image.ndim == 2:
            return self._apply_convolution(image)
        else:
            # Apply to each channel separately
            blurred = np.zeros_like(image, dtype=float)
            for i in range(image.shape[2]):
                blurred[:, :, i] = self._apply_convolution(image[:, :, i])
            return np.clip(blurred, 0, 255).astype(image.dtype)
    
    def _apply_convolution(self, image: np.ndarray) -> np.ndarray:
        """
        Apply 2D convolution with Gaussian kernel.
        
        Args:
            image: 2D grayscale image
        
        Returns:
            Convolved image
        """
        height, width = image.shape
        pad = self.kernel_size // 2
        
        # Pad image with reflection
        padded = np.pad(image, pad, mode='reflect')
        output = np.zeros_like(image, dtype=float)
        
        # Apply convolution using vectorized operations
        for i in range(height):
            for j in range(width):
                region = padded[i:i + self.kernel_size, j:j + self.kernel_size]
                output[i, j] = np.sum(region * self.kernel)
        
        return output


class SobelEdgeDetector(ImageFilter):
    """
    Sobel edge detection filter.
    
    Detects edges in images using Sobel operators for X and Y gradients.
    Provides both magnitude and direction information.
    
    Attributes:
        use_magnitude: If True, returns gradient magnitude; if False, returns gradient angle
    
    Time Complexity: O(W * H) after kernel creation
    """
    
    # Sobel kernels
    KERNEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    KERNEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)
    
    def __init__(self, use_magnitude: bool = True) -> None:
        """
        Initialize Sobel edge detector.
        
        Args:
            use_magnitude: Return magnitude (True) or angle (False)
        """
        self.use_magnitude = use_magnitude
    
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Detect edges using Sobel operator.
        
        Args:
            image: Input image (converted to grayscale if needed)
        
        Returns:
            Edge map with same spatial dimensions
        """
        self._validate_image(image)
        
        # Convert to grayscale if needed
        if image.ndim == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image.astype(float)
        
        # Apply Sobel kernels
        gx = self._convolve(gray, self.KERNEL_X)
        gy = self._convolve(gray, self.KERNEL_Y)
        
        if self.use_magnitude:
            # Compute gradient magnitude
            magnitude = np.sqrt(gx**2 + gy**2)
            return np.clip(magnitude, 0, 255).astype(image.dtype)
        else:
            # Compute gradient angle
            angle = np.arctan2(gy, gx)
            return angle
    
    @staticmethod
    def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """
        Apply convolution with given kernel.
        
        Args:
            image: 2D image array
            kernel: 3x3 convolution kernel
        
        Returns:
            Convolved image
        """
        height, width = image.shape
        output = np.zeros_like(image, dtype=float)
        
        # Convolve with padding
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                region = image[i-1:i+2, j-1:j+2]
                output[i, j] = np.sum(region * kernel)
        
        return output


class CannyEdgeDetector(ImageFilter):
    """
    Canny edge detection algorithm.
    
    Implements the multi-stage Canny edge detection algorithm:
    1. Gaussian smoothing
    2. Gradient computation
    3. Non-maximum suppression
    4. Double thresholding
    5. Edge tracking by hysteresis
    
    This is more sophisticated than Sobel and produces cleaner edge maps.
    
    Time Complexity: O(W * H * K^2) for Gaussian blur + O(W * H) for edge detection
    """
    
    def __init__(
        self,
        sigma: float = 1.4,
        low_threshold: float = 0.1,
        high_threshold: float = 0.3
    ) -> None:
        """
        Initialize Canny edge detector.
        
        Args:
            sigma: Standard deviation for Gaussian smoothing
            low_threshold: Low threshold for hysteresis (0-1)
            high_threshold: High threshold for hysteresis (0-1)
        
        Raises:
            ValueError: If thresholds are invalid
        """
        if not (0 <= low_threshold <= high_threshold <= 1):
            raise ValueError("0 <= low_threshold <= high_threshold <= 1")
        
        self.sigma = sigma
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.blur = GaussianBlur(kernel_size=5, sigma=sigma)
    
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Canny edge detection.
        
        Args:
            image: Input image
        
        Returns:
            Binary edge map
        """
        self._validate_image(image)
        
        # Convert to grayscale
        if image.ndim == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image.astype(float)
        
        # Step 1: Gaussian smoothing
        smoothed = self.blur.apply(gray.astype(image.dtype))
        
        # Step 2: Compute gradients
        gx = self._convolve(smoothed, SobelEdgeDetector.KERNEL_X)
        gy = self._convolve(smoothed, SobelEdgeDetector.KERNEL_Y)
        magnitude = np.sqrt(gx**2 + gy**2)
        angle = np.arctan2(gy, gx)
        
        # Step 3: Non-maximum suppression
        suppressed = self._non_maximum_suppression(magnitude, angle)
        
        # Step 4 & 5: Double thresholding and hysteresis
        low_val = self.low_threshold * 255
        high_val = self.high_threshold * 255
        edges = self._hysteresis(suppressed, low_val, high_val)
        
        return (edges * 255).astype(image.dtype)
    
    @staticmethod
    def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Apply convolution."""
        height, width = image.shape
        output = np.zeros_like(image, dtype=float)
        
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                region = image[i-1:i+2, j-1:j+2]
                output[i, j] = np.sum(region * kernel)
        
        return output
    
    @staticmethod
    def _non_maximum_suppression(
        magnitude: np.ndarray,
        angle: np.ndarray
    ) -> np.ndarray:
        """
        Suppress non-maximum values in gradient direction.
        
        Args:
            magnitude: Gradient magnitude
            angle: Gradient angle
        
        Returns:
            Suppressed magnitude map
        """
        height, width = magnitude.shape
        suppressed = np.zeros_like(magnitude)
        angle = np.degrees(angle) % 180
        
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                angle_val = angle[i, j]
                mag = magnitude[i, j]
                
                # Determine neighbors based on angle
                if (angle_val >= 0 and angle_val < 45) or (angle_val >= 135 and angle_val < 180):
                    n1, n2 = magnitude[i, j+1], magnitude[i, j-1]
                else:
                    n1, n2 = magnitude[i+1, j], magnitude[i-1, j]
                
                # Suppress if not local maximum
                if mag >= n1 and mag >= n2:
                    suppressed[i, j] = mag
        
        return suppressed
    
    @staticmethod
    def _hysteresis(
        image: np.ndarray,
        low: float,
        high: float
    ) -> np.ndarray:
        """
        Apply hysteresis thresholding for edge tracking.
        
        Args:
            image: Input magnitude map
            low: Low threshold
            high: High threshold
        
        Returns:
            Binary edge map
        """
        height, width = image.shape
        edges = np.zeros_like(image)
        
        # Initialize strong edges
        edges[image >= high] = 1
        
        # Propagate weak edges connected to strong edges
        changed = True
        while changed:
            changed = False
            for i in range(1, height - 1):
                for j in range(1, width - 1):
                    if edges[i, j] == 0 and image[i, j] >= low:
                        # Check 8-neighborhood for strong edges
                        if np.any(edges[i-1:i+2, j-1:j+2] == 1):
                            edges[i, j] = 1
                            changed = True
        
        return edges
