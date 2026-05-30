"""Tensor basics: the core data structure used by PyTorch."""

import torch


def main() -> None:
    """Create a tensor and inspect its shape."""

    token_features = torch.tensor(
        [
            [1, 2, 3],
            [4, 5, 6],
        ]
    )

    print("Tensor:")
    print(token_features)
    print("\nShape:")
    print(token_features.shape)
    print("\nFirst row:")
    print(token_features[0])


if __name__ == "__main__":
    main()

