"""
Confidence scoring system for generated 3D models.

Implements heuristics to detect potential issues with generated models
that might result in category penalties.
"""
import io
from typing import Optional
import numpy as np
from logger_config import logger


class ConfidenceScorer:
    """
    Scores confidence in generated 3D model quality.
    Used to determine if fallback model should be tried.
    """
    
    def __init__(self, threshold: float = 0.75):
        """
        Args:
            threshold: Confidence threshold for accepting results (0-1)
        """
        self.threshold = threshold
        logger.info(f"ConfidenceScorer initialized with threshold {threshold}")
    
    def score_ply(self, ply_bytes: bytes) -> float:
        """
        Score PLY file quality based on geometric heuristics.
        
        Args:
            ply_bytes: Binary PLY file data
            
        Returns:
            Confidence score (0-1), higher is better
        """
        try:
            # Parse PLY header to get vertex count
            ply_str = ply_bytes.decode('ascii', errors='ignore')
            
            # Extract vertex count
            vertex_count = 0
            for line in ply_str.split('\n')[:50]:  # Check first 50 lines
                if 'element vertex' in line:
                    parts = line.split()
                    if len(parts) >= 3:
                        vertex_count = int(parts[2])
                        break
            
            if vertex_count == 0:
                logger.warning("Could not parse vertex count from PLY")
                return 0.5  # Neutral score
            
            # Scoring heuristics
            score = 1.0
            
            # Penalize extreme vertex counts
            if vertex_count < 1000:
                # Too few vertices - might be incomplete
                score *= 0.6
                logger.debug(f"Low vertex count penalty: {vertex_count}")
            elif vertex_count > 1000000:
                # Too many vertices - might be noisy
                score *= 0.7
                logger.debug(f"High vertex count penalty: {vertex_count}")
            else:
                # Optimal range
                score *= 0.95
            
            # Check file size as quality indicator
            file_size_mb = len(ply_bytes) / (1024 * 1024)
            
            if file_size_mb < 0.5:
                # Very small file might indicate issues
                score *= 0.7
                logger.debug(f"Small file size penalty: {file_size_mb:.2f}MB")
            elif file_size_mb > 100:
                # Very large file might indicate over-complexity
                score *= 0.8
                logger.debug(f"Large file size penalty: {file_size_mb:.2f}MB")
            
            # Ensure score is in valid range
            score = max(0.0, min(1.0, score))
            
            logger.info(f"Confidence score: {score:.3f} (vertices: {vertex_count}, size: {file_size_mb:.2f}MB)")
            return score
            
        except Exception as e:
            logger.error(f"Error scoring PLY: {e}")
            return 0.5  # Neutral score on error
    
    def should_retry_with_fallback(self, confidence: float) -> bool:
        """
        Determine if fallback model should be tried.
        
        Args:
            confidence: Confidence score from score_ply()
            
        Returns:
            True if fallback should be tried
        """
        should_retry = confidence < self.threshold
        if should_retry:
            logger.info(f"Low confidence ({confidence:.3f} < {self.threshold}), suggesting fallback")
        return should_retry
    
    def compare_results(self, score1: float, score2: float, result1: bytes, result2: bytes) -> int:
        """
        Compare two results and select the better one.
        
        Args:
            score1: Confidence score of first result
            score2: Confidence score of second result
            result1: First PLY result
            result2: Second PLY result
            
        Returns:
            0 for first result, 1 for second result
        """
        # Simple comparison - higher score wins
        if score2 > score1:
            logger.info(f"Selecting fallback result (score: {score2:.3f} vs {score1:.3f})")
            return 1
        else:
            logger.info(f"Keeping primary result (score: {score1:.3f} vs {score2:.3f})")
            return 0

