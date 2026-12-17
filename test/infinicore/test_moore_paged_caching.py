"""Moore regression for paged BF16 writes from a split QKV projection.

Run this script on a single visible MUSA device. Compare the entire cache,
including inactive slots, padded V channels and pages not touched by the call.
"""
import torch
import infinicore


def run_case(n, page, transpose_cache, *, offset=0, padding=0):
    blocks = (n + page - 1) // page + 2
    heads, dim = 8, 128

    def cache(width):
        out = torch.full(
            (blocks, page, heads, width) if transpose_cache
            else (blocks, heads, page, width),
            -99, dtype=torch.bfloat16, device="musa",
        )
        return out.transpose(1, 2) if transpose_cache else out

    # V remains a strided view into [tokens, Q+K+V, dim].
    qkv = torch.randn(n, 48, dim, dtype=torch.bfloat16, device="musa")
    v = qkv[:, 40:]
    k = torch.randn(n * heads * dim + offset, dtype=torch.bfloat16, device="musa")
    k = k[offset:].view(n, heads, dim)
    kc, vc = cache(dim), cache(dim + padding)
    slots = torch.randperm(blocks * page)[:n].clone()
    slots[1::7] = -1
    valid = slots >= 0
    indices = slots[valid]
    kc_ref, vc_ref = kc.cpu(), vc.cpu()
    kc_ref[indices // page, :, indices % page, :] = k.cpu()[valid]
    vc_ref[indices // page, :, indices % page, :dim] = v.cpu()[valid]

    device = infinicore.device("musa", 0)

    def view(t):
        return infinicore.strided_from_blob(
            t.data_ptr(), list(t.shape), list(t.stride()),
            dtype=infinicore.bfloat16, device=device,
        )

    slot_ids = slots.to("musa")
    torch.musa.synchronize()
    infinicore.paged_caching(
        view(kc), view(vc), view(k), view(v), infinicore.from_torch(slot_ids)
    )
    torch.musa.synchronize()
    assert torch.equal(kc.cpu(), kc_ref)
    assert torch.equal(vc.cpu(), vc_ref)


if __name__ == "__main__":
    import torch_musa  # noqa: F401

    torch.manual_seed(2026)
    for transposed in (False, True):
        for tokens, block_size in ((1, 256), (17, 16), (257, 256), (513, 256)):
            run_case(tokens, block_size, transposed)
        run_case(257, 256, transposed, padding=16)
        run_case(257, 256, transposed, offset=1)
        run_case(257, 96, transposed)
    print("14 Moore PagedCaching cases passed")
