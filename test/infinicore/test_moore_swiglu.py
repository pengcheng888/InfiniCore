"""Check the Moore BF16 fused projection layout against ordinary SwiGLU."""

import torch
import infinicore
import infinicore.nn.functional as F


def run_case(shape, *, input_offset=0, output_offset=0, padding=0, out_pad=0):
    device = infinicore.device("musa", 0)
    width = shape[-1]

    def view(t):
        return infinicore.strided_from_blob(
            t.data_ptr(), list(t.shape), list(t.stride()),
            dtype=infinicore.bfloat16, device=device,
        )

    # Slice in one dimension first so an unaligned base still has a valid row stride.
    rows = 1
    for n in shape[:-1]:
        rows *= n
    stride = 2 * width + padding
    data = torch.randn(rows * stride + input_offset, dtype=torch.bfloat16, device="musa")
    projection = data[input_offset:].view(*shape[:-1], stride)
    gate, up = projection[..., :width], projection[..., width : 2 * width]
    saved = data.clone()
    storage = torch.full(
        (rows * (width + out_pad) + output_offset + 8,), -13.0,
        dtype=torch.bfloat16, device="musa",
    )
    out = storage[output_offset:-8].view(*shape[:-1], width + out_pad)[..., :width]
    expected = torch.empty(shape, dtype=torch.bfloat16, device="musa")
    # Separate dense copies deliberately use the generic kernel.
    a = up.clone(memory_format=torch.contiguous_format)
    b = gate.clone(memory_format=torch.contiguous_format)
    torch.musa.synchronize()
    F.swiglu(view(a), view(b), out=view(expected))
    F.swiglu(view(up), view(gate), out=view(out))
    torch.musa.synchronize()
    assert torch.equal(out, expected)
    assert torch.equal(data, saved)
    if output_offset:
        assert (storage[:output_offset] == -13).all().item()
    assert (storage[-8:] == -13).all().item()
    if out_pad:
        tail = storage[output_offset:-8].view(rows, width + out_pad)[:, width:]
        assert (tail == -13).all().item()


if __name__ == "__main__":
    import torch_musa  # noqa: F401

    torch.manual_seed(1702)
    for shape in ((1, 12288), (7, 12288), (1, 513, 12288), (1, 3584, 12288),
                  (2, 7, 12288), (1, 31, 12287), (1, 31, 12289)):
        run_case(shape)
    for shape in ((17, 12288), (1, 33, 12288)):
        run_case(shape, input_offset=1)
        run_case(shape, output_offset=1)
        run_case(shape, padding=8)
        run_case(shape, out_pad=16)
    print("15 Moore SwiGLU cases passed")
