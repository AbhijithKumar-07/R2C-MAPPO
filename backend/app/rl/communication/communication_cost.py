"""
Communication Cost Evaluator and Regularizer.
Computes explicit penalty for message count and payload byte overhead.
"""

from typing import Dict, Any, Tuple


class CommunicationCostEvaluator:
    """
    Computes communication penalty terms integrated into training objectives.
    Penalty: C = λ_msg * num_deliveries + λ_byte * total_bytes
    """

    def __init__(
        self,
        lambda_msg: float = 0.01,
        lambda_byte: float = 0.0005,
        adaptive_scaling: bool = False
    ):
        self.lambda_msg = lambda_msg
        self.lambda_byte = lambda_byte
        self.adaptive_scaling = adaptive_scaling

    def compute_cost(
        self,
        num_deliveries: int,
        total_bytes: int
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculates penalty value and individual cost components.
        Returns:
            total_penalty: float
            breakdown: Dict of individual penalty values
        """
        msg_penalty = self.lambda_msg * float(num_deliveries)
        byte_penalty = self.lambda_byte * float(total_bytes)
        total_penalty = msg_penalty + byte_penalty

        return total_penalty, {
            "msg_penalty": float(msg_penalty),
            "byte_penalty": float(byte_penalty),
            "total_comm_penalty": float(total_penalty)
        }

    def update_coefficients(self, lambda_msg: float, lambda_byte: float) -> None:
        """Dynamically updates cost weights for curriculum training."""
        self.lambda_msg = lambda_msg
        self.lambda_byte = lambda_byte
