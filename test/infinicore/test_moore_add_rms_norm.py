"""Moore AddRMSNorm: compare in-place results with the out-of-place kernel."""

import torch
import infinicore


def run_case(shape, epsilon, padding=0, cancel=False):
    device = infinicore.device("musa", 0)
    dim = shape[-1]

    def rand(*dims):
        return torch.randn(dims, dtype=torch.bfloat16, device="musa")

    def view(tensor):
        return infinicore.strided_from_blob(
            tensor.data_ptr(), list(tensor.shape), list(tensor.stride()),
            dtype=infinicore.bfloat16, device=device,
        )

    xbuf = rand(*shape[:-1], dim + padding)
    rbuf = rand(*shape[:-1], dim + padding)
    x = xbuf[..., :dim]
    r = rbuf[..., :dim]
    if cancel:
        r.copy_(-x)
    weight = rand(dim)
    x0, r0 = xbuf.clone(), rbuf.clone()
    expected_residual = (x.float() + r.float()).bfloat16()
    yref, rref = torch.empty_like(x), torch.empty_like(r)
    torch.musa.synchronize()
    a, b, w = view(x), view(r), view(weight)
    infinicore.add_rms_norm(a, b, w, epsilon, out=view(yref), residual=view(rref))
    infinicore.add_rms_norm(a, b, w, epsilon, out=a, residual=b)
    torch.musa.synchronize()
    assert torch.equal(r, expected_residual) and torch.equal(r, rref)
    assert torch.equal(x, yref)
    if cancel:
        assert torch.count_nonzero(x).item() == 0
    assert torch.equal(xbuf[..., dim:], x0[..., dim:])
    assert torch.equal(rbuf[..., dim:], r0[..., dim:])


if __name__ == "__main__":
    import torch_musa  # noqa: F401

    torch.manual_seed(1701)
    for eps in (1e-6, 1e-5):
        for shape in ((1, 4096), (17, 4096), (1, 513, 4096), (3, 5, 4096)):
            run_case(shape, eps)
        run_case((1, 31, 4096), eps, cancel=True)
        run_case((2, 7, 4096), eps, padding=16)
        run_case((17, 3584), eps)
    print("14 Moore AddRMSNorm cases passed")
