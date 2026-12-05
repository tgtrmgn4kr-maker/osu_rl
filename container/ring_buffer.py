import torch

from config import DEVICE


class TorchRingQueue:
    def __init__(self, unit_size: int = 4, dtype=torch.float32) -> None:
        """A ring buffer"""
        if unit_size <= 0:
            raise ValueError("unit_size must be positive")
        self.unit_size = unit_size
        self.size = unit_size * 5
        self.queue = torch.zeros(
            (self.size * 2), dtype=dtype, device=DEVICE, requires_grad=False
        )
        self.head = 0

    def __getitem__(self, key):
        return self.queue[key + self.head]

    def enqueue(self, action: torch.Tensor, /) -> None:
        action = action.reshape(-1)
        if action.numel() != self.unit_size:
            raise ValueError(
                f"expected an action with {self.unit_size} values, got {action.numel()}"
            )
        self.queue[self.head : self.head + self.unit_size] = action
        self.queue[
            self.head + self.size : self.head + self.size + self.unit_size
        ] = action

        # Each action occupies four consecutive values (x, y, two buttons).
        # Advancing by two eventually makes the mirrored slice run past the
        # backing tensor, leaving a two-value target for a four-value action.
        self.head = (self.head + self.unit_size) % self.size

    @property
    def value(self) -> torch.Tensor:
        """Return the current state of the queue as a tensor. """
        return self.queue[self.head : self.head + self.size]  # type: ignore

    def clear(self) -> None:
        self.queue.zero_()
        self.head = 0

    @classmethod
    def __torch_function__(cls, func, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        # 遞迴解包：將所有 TorchRingQueue 轉換為真正的 torch.Tensor
        # 這能同時處理個別參數、tuple 或是 torch.cat 傳入的 list 結構
        def unwrap(x):
            if isinstance(x, cls):
                return x.value
            if isinstance(x, (list, tuple)):
                return type(x)(unwrap(i) for i in x)
            return x

        new_args = unwrap(args)
        new_kwargs = unwrap(kwargs)

        # 呼叫原始的 PyTorch 函數（例如 torch.cat），並回傳真正的 torch.Tensor
        return func(*new_args, **new_kwargs) # type: ignore

if __name__ == "__main__":
    # 初始化一個 queue 并填入一些測試數據
    q = TorchRingQueue()
    test_data = torch.tensor([1.0, 2.0, 3.0, 4.0], device = DEVICE)
    q.enqueue(test_data)

    # 建立一個一般的張量
    other_tensor = torch.tensor([99.0, 99.0], device=DEVICE)

    print("Queue 目前的內容 (Shape: 20):", q.value)
    print("Other Tensor 的內容 (Shape: 2):", other_tensor)

    # 2. 測試 torch.cat 混合串接
    # 順序 1: Queue 在前，Tensor 在後
    result1 = torch.cat((q, other_tensor), dim=0)  # type: ignore
    print("\n[成功] torch.cat([q, other_tensor]) 結果 (Shape: 22):")
    print(result1)

    # 順序 2: Tensor 在前，Queue 在後
    result2 = torch.cat([other_tensor, q], dim=0) # type: ignore
    print("\n[成功] torch.cat([other_tensor, q]) 結果 (Shape: 22):")
    print(result2)
