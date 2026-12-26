# Findings: fix-1220-34-flow-tests-can-fail

Findings made while making the optical flow tests able to fail, on branch
`fix-1220-34-flow-tests-can-fail`, outside that change.

## Spec

**The spec says a GPU flow without variational refinement is bit-identical to the CPU's**

- **Location:** the first table of
  [`specs/core/features/gpu-optical-flow.md`](../specs/core/features/gpu-optical-flow.md)
  § "GPU vs CPU Similarity", row "fast (DIS only)", and the paragraph below
  it, which puts the differences down to the variational refinement.
- **Problem:** The row gives an endpoint error of 0.000 px, "bit-identical",
  for all frame gaps. Run on the GPU, the patch search and densification alone
  (`default_quality` with `variational_refinement: false` and
  `gpu_min_pixels: 0`) differ from the CPU by up to 2.9 to 6.5 px on Seoul
  Bull 08 to 09, with a median of 0.00001 px and 0.2% of the pixels over
  0.1 px, on an NVIDIA GPU on Vulkan and on DirectX 12, an Intel one on
  Vulkan and Microsoft's software driver. The spec does not say which images
  the row was measured on. The finest level of `fast` is 3, which is under
  `gpu_min_pixels` for an image up to about 3.2 million pixels, so the figure
  may compare the CPU with itself; not confirmed.
- **Proposed fix:** Measure the table again with `gpu_min_pixels: 0`, name its
  images, and say that the patch search also differs, by rounding that sends a
  few patches to another minimum.
- **Effort:** Low.
- **Risk:** Low; a spec edit.
