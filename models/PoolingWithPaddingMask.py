# PoolingWithPaddingMask.py
import torch
import torch.nn as nn


class PoolingWithPaddingMask(nn.Module):
    """
    A component that performs average pooling over sequence dimension
    respecting a padding mask, and then concatenates the original
    hidden states with the broadcasted pooled hidden state.

    Input h_j (dim n) -> Output (h_j || Pooled(h)) (dim 2n)
    """

    def __init__(self, d_model: int):
        """
        Args:
            d_model (int): The feature dimension of the input hidden states h (n).
                           The output feature dimension will be 2*d_model.
        """
        super().__init__()
        self.d_model = d_model  # Stored for clarity, not strictly used in computations

    def forward(self, h: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            h (torch.Tensor): The input hidden states.
                              Shape: (batch_size, seq_len, d_model)
            padding_mask (torch.Tensor, optional): Mask indicating non-padded elements.
                                                   True for non-pad, False for pad.
                                                   Shape: (batch_size, seq_len)
                                                   If None, assumes no padding.
        Returns:
            torch.Tensor: The concatenated hidden states.
                          Shape: (batch_size, seq_len, 2 * d_model)
        """
        batch_size, seq_len, _ = h.shape

        # Calculate Pooling(h) = average pooling over sequence length
        # padding_mask (B,S), True for pad. Converted to non-padded-mask and sum over S to get the actual lengths
        non_padded_mask = ~padding_mask
        # Ensure non_padded_mask is float for multiplication and sum
        mask_float = non_padded_mask.unsqueeze(-1).float()  # (B, S, 1)
        actual_lengths = mask_float.sum(dim=1)  # (B, 1)

        # Mask h before summing
        masked_h = h * mask_float  # (B, S, D)
        summed_h = masked_h.sum(dim=1)  # (B, D)

        # Avoid division by zero if all elements in a sequence are masked
        # (though this shouldn't happen with valid inputs where at least one token is non-padded)
        pooled_h = summed_h / torch.clamp(actual_lengths, min=1.0)  # (B, D)

        # Expand pooled_h to match h's sequence dimension for concatenation
        pooled_h_expanded = pooled_h.unsqueeze(1).expand(-1, seq_len, -1)  # (B, S, D)

        # Concatenate original h_j with its corresponding pooled_h
        combined_h = torch.cat([h, pooled_h_expanded], dim=-1)  # (B, S, 2*D)

        return combined_h


if __name__ == '__main__':
    # Example Usage
    d_model_test = 128
    batch_sz = 4
    seq_len_test = 20

    pooling_component = PoolingWithPaddingMask(d_model=d_model_test)

    # Dummy hidden states
    dummy_h = torch.randn(batch_sz, seq_len_test, d_model_test)

    # Dummy padding mask (True for non-pad tokens)
    dummy_padding_mask = torch.ones(batch_sz, seq_len_test, dtype=torch.bool)
    if seq_len_test > 5:
        dummy_padding_mask[0, -5:] = False  # First sample has last 5 padded
        dummy_padding_mask[2, -2:] = False  # Third sample has last 2 padded

    # Test with padding mask
    combined_output_with_mask = pooling_component(dummy_h, dummy_padding_mask)
    print("Shape of combined output (with mask):", combined_output_with_mask.shape)
    assert combined_output_with_mask.shape == (batch_sz, seq_len_test, 2 * d_model_test)

    # Verify pooling for the first sample (which has padding)
    h_sample0 = dummy_h[0]  # (S, D)
    mask_sample0 = dummy_padding_mask[0]  # (S,)

    true_pooled_sample0 = (h_sample0[mask_sample0]).mean(dim=0)  # (D,)
    component_pooled_sample0 = combined_output_with_mask[0, 0, d_model_test:]  # Pooled part from component

    # Check if the pooled part is consistent across the sequence for that sample
    for t in range(seq_len_test):
        assert torch.allclose(combined_output_with_mask[0, t, d_model_test:], component_pooled_sample0, atol=1e-6), \
            f"Pooled part inconsistent at t={t} for sample 0"

    assert torch.allclose(component_pooled_sample0, true_pooled_sample0, atol=1e-6), \
        "Component pooled output does not match manual calculation for sample 0"
    print("Manual pooling check for sample 0 passed.")

    # Test without padding mask
    combined_output_no_mask = pooling_component(dummy_h, padding_mask=None)
    print("Shape of combined output (no mask):", combined_output_no_mask.shape)
    assert combined_output_no_mask.shape == (batch_sz, seq_len_test, 2 * d_model_test)

    # Verify pooling for the first sample (without mask)
    true_pooled_sample0_no_mask = dummy_h[0].mean(dim=0)
    component_pooled_sample0_no_mask = combined_output_no_mask[0, 0, d_model_test:]
    assert torch.allclose(component_pooled_sample0_no_mask, true_pooled_sample0_no_mask, atol=1e-6), \
        "Component pooled output (no mask) does not match manual calculation for sample 0"
    print("Manual pooling check for sample 0 (no mask) passed.")

    print("\nAll checks passed!")