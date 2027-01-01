# metal

Compile numerical Blood functions directly to Metal Shading Language. The compiler is a Blood library without host capabilities or FFI. Its output includes the generated source and a buffer layout for every entry point. The Temper executable links Metal on macOS and builds compute pipelines with `MTLDevice` at runtime.

![Temper compiles Blood kernels to Metal source and bindings, then builds GPU pipelines from source or an embedded library](../../docs/assets/pipeline.svg)

```sh
temper metal compile examples/metal/kernels.blood -o .build/demo.metal
temper metal check examples/metal/kernels.blood --json
temper metal run examples/metal/kernels.blood --kernel map_axpy --size 3 \
  --input '{"x":[1,2,3],"y":[4,5,6],"scale":[2]}'
# [6,9,12]

temper metal run examples/metal/kernels.blood --kernel reduce_product --size 2x1 \
  --input '{"x":[2,3,4],"w":[1,0,1,0,2,0],"dims":[3]}'
# [6,6]

temper metal run examples/metal/kernels.blood --kernel matmul_dense --size 2x2 \
  --input '{"lhs":[1,2,3,4,5,6],"w":[1,0,1,0,1,0],"dims":[3,2]}'
# [4,2,10,5]
```

To use the compiler separately, add `Dep { name: "metal", source: .Path { path: "pkg/metal" } }` to a Blood package. Call `metal.compile(source)?`, get the generated code with `library.msl()` and inspect `library.kernels`. A `metal.Error` carries the source line, column and diagnostic.

## Reuse helpers across files

Pass every source file explicitly, in any order. Functions can call helpers defined later. The compiler collects all signatures, checks each body, rejects recursive cycles and emits Metal functions in dependency order. Binding metadata retains source order. The files must share a namespace. No imports trigger filesystem access.

```sh
temper metal run examples/metal/filters.blood examples/metal/statistics.blood \
  --kernel map_normalize --size 3 \
  --input '{"x":[-3,1,9],"mean":[1],"variance":[4]}'
# [-2,0,4]
```

In Blood, call `metal.compile_sources(sources,metal.Options {})?` with a slice of source strings. Errors carry the zero-based file index (`unit`) and one-based line and column. The combined input limit is 512 KiB, at most 64 files, 2,048 functions and 64 calls deep.

## Numeric helpers

Helpers can have a single type parameter. The compiler specializes it for `u8`, `u16`, `u32`, `i32`, `u64`, `f16` or `f32` and emits only the instances reached by callers. Kernels need concrete parameter and return types so the host can allocate buffers. Use `Copy`, `Clone`, `Eq` and `Ord` bounds as needed. For example, [the clipping kernel](../../examples/metal/filters.blood) uses one helper for sample values and signed offsets.

```blood
pub fn bounded<T: std.Ord + std.Copy + std.Clone>(v: T, low: T, high: T) -> T {
    std.num.clamp<T>(v.clone(),low.clone(),high.clone())
}
```

The helper can be called with inferred types or an explicit argument such as `bounded<i32>(offset,0i32,last)`. Every specialization must type-check. The Metal compiler implements a numeric subset. Run `blood check` on the host package for the full trait and ownership rules.

## Build a Metal library ahead of time

With Xcode's optional Metal component installed, the same source can be compiled to an [Apple Metal IR library](https://developer.apple.com/documentation/metal/metal-libraries). Runtime compilation remains the default. A prebuilt library lets a consumer skip parsing MSL at launch. Metal still builds pipelines for the GPU.

```sh
xcodebuild -showComponent MetalToolchain
# If missing, run xcodebuild -downloadComponent MetalToolchain
src=examples/metal/kernels.blood
lib=.build/demo.metallib
temper metal compile "$src" --emit metallib -o "$lib"
temper metal check "$src" --metallib "$lib"
temper metal run "$src" --metallib "$lib" --kernel map_axpy --size 3 \
  --input '{"x":[1,2,3],"y":[4,5,6],"scale":[2]}'
make verify-metallib
```

The offline compiler uses `xcrun metal` with Metal 3.2 and safe floating point math. It writes the binary and a `.metallib.json` manifest containing SHA-256 digests and binding layouts. Keep these files together. When loading a library, Temper rechecks the supplied Blood source and derives its bindings independently. It refuses to dispatch when the binary, emitted MSL or layout disagrees with the manifest. Recompile after a compiler change that affects generated code or the layout. Only load trusted code. Someone able to replace a library can also replace its manifest.

### Compile the trainer ahead of time

`make aot` builds `.build/temper-aot`. It compiles the trainer’s [Blood functions](../../src/apple/lanes.blood) to MSL, checks that the result matches the built-in source, runs Apple's compiler in fast math mode and embeds the resulting library in an isolated Blood build. The generated IR stays under `.build/`. At runtime the binary loads the embedded bytes from memory and creates the device pipelines. An incompatible library produces an error. Rebuild on the target Mac or use the standard executable.

```sh
make verify-aot
.build/temper metal info --json
.build/temper-aot metal info --json
make bundle PROGRAM=.build/temper-aot
# To install the precompiled variant locally
make install PROGRAM=.build/temper-aot
```

The worker needs the same macOS and MLX support as the ordinary build. The optional Xcode Metal component is needed only on the build machine. The interactive `metal check` and `metal run` commands continue to use checked kernels and their own bindings.

## Entry points

Entry points take one or more input slices followed by the exact index parameters below. Inputs are read-only except for mutable slices of `update_` kernels. Most entries return `f32`. Prefixes determine dispatch. The same file can be compiled with the ordinary Blood compiler.

| Prefix | Last parameters, all `u32` | Dispatch and result |
| --- | --- | --- |
| `map_` | `index` | One thread per element |
| `grid_` | `col, row` | One thread per element of a row-major matrix |
| `update_` | `index` | One thread updates its element in each mutable `f32` slice |
| `pack_` | `index` | One thread returns 2, 3, 4, 8 or 16 adjacent floats |
| `pack_grid_` | `col, row` | One tightly packed vector per cell, in row-major order |
| `reduce_` | `row, sample, lane` | One 32-thread SIMD group per output. Lane contributions are summed into `result[sample * width + row]` |
| `reduce_4x1_` | `row, sample, lane` | Return `[f32;4]` to reduce four adjacent columns of one sample. |
| `reduce_4x4_` | `row, sample, lane` | Return `[f32;16]` to reduce a four-column by four-sample block. |
| `simd_` | `row, sample, lane` | Each lane returns `[f32;4]`. A group writes 128 contiguous `f32` values in lane order. |
| `matmul_epilogue_` | `index, value` | Apply a scalar function to each FP32 accumulator before storing the dense result. |
| `matmul_` | `k, row` | Decode a right-hand coefficient. The compiler multiplies by `lhs[sample * depth + k]` and sums over k. |

```blood
namespace kernels

pub fn square(x: f32) -> f32 { x*x }

pub fn map_distance(a: [f32], b: [f32], index: u32) -> f32 {
    square(a[index]-b[index])
}
```

Use `Kernel.symbol` as the pipeline name and `Kernel.inputs[*].slot` and `Kernel.output` as Metal buffer indices. Bind 31 `u32` element counts at slot 30, indexed by input buffer slot. Allocate `width × height × Kernel.output_width` floats for the output and dispatch the exact grid size. An in-place kernel reuses input slot 0 for output. Checked kernels report an out-of-range access, integer overflow, excessive shift, zero integer divisor or exhausted loop budget as NaN. `temper metal run` rejects non-finite results and accepts JSON arrays inline or in a file.

## In-place updates

An `update_` kernel takes a mutable `[f32]` first and has no return value. Each thread can read and write its own `y[index]`. Other slices remain read-only. The compiler rejects cross-thread indexing, forwarding the mutable slice to a helper, or adding a second mutable parameter. It passes a thread-local float to the body and writes it back to the original Metal buffer. Bind disjoint ranges for all inputs. The first entry in `Kernel.inputs` has `writable: true` and `Kernel.output` equals its slot. Dispatch exactly as many threads as there are floats in that buffer.

Use the `update_multi_` prefix to opt into additional mutable `[f32]` slices. Each writable slice must have the same element count and each thread still owns only `[index]`. Checked kernels guard all writable extents before loading any values. The first buffer remains the result returned by `metal run`. The training runtime also retains changes to the other buffers, such as optimizer moments.

```blood
pub fn update_axpy(mut y: [f32], x: [f32], scale: [f32], index: u32) {
    y[index] += x[index]*scale[0]
}
```

```sh
temper metal run examples/metal/filters.blood examples/metal/statistics.blood \
  --kernel update_axpy --size 3 --input '{"x":[1,2,3],"y":[4,5,6],"scale":[2]}'
# [6,9,12]
```

## Local arrays and packed results

A thread can declare a fixed array from an explicit list or a repeated value, update individual elements and pass it to a read-only helper taking `[T;N]`. A fixed array lives in the thread address space. A device slice still refers to an external buffer. Each local array holds 1–256 scalars. The compiler budgets 4 KiB of explicitly declared arrays along any call chain, rounding each allocation to 16 bytes. It rejects constant out-of-range indices and guards dynamic reads and writes in checked kernels.

```blood
pub fn pack_moments(x: [f32], index: u32) -> [f32;2] {
    let v: [f32;2] = [0.0;2]
    for i in 0u32..4u32 {
        let a = x[4u32*index+i]
        v[0] += a
        v[1] += a*a
    }
    v
}
```

For a width of 2, the output contains `[sum0, squares0, sum1, squares1, …]`. The output width is measured in floats, even for an RGB triple. The generated kernel writes three adjacent floats without Metal's `float3` padding.

```sh
temper metal run examples/metal/filters.blood examples/metal/statistics.blood \
  --kernel pack_moments --size 2 --input '{"x":[1,2,3,4,0,-1,-1,0]}'
# [10,30,-2,2]
```

## Grouped matrix products

Use `matmul_grouped_` or `matmul_transposed_grouped_` with a third slice `groups: [u32]` and trailing coordinates `group: u32, k: u32, row: u32`. The `groups` slice contains cumulative sample offsets, starting at zero and ending at the row count of `lhs`. Equal consecutive offsets describe an empty group. Every sample uses the weights chosen by the decoder for its own group. In this example the first sample reads the first input channel and the next two read the second.

```sh
temper metal run examples/metal/kernels.blood --kernel matmul_grouped_dense --size 1x3 \
  --input '{"lhs":[1,2,3,4,5,6],"w":[1,0,0,1],"dims":[2,1],"groups":[0,1,3]}'
# [1,4,6]
```

For `Kernel.grouped`, validate the nondecreasing offsets on the host. Dispatch one group on the grid's Y axis for each interval, including empty ones. The X axis uses the ordinary output tile count. Each threadgroup normally loops over its interval in tiles of 32 samples and checks the partial tile at the end. The interactive runner validates offsets for 1 to 65,535 groups.

For many small groups, `matmul_grouped_compact_` and `matmul_transposed_grouped_compact_` use 16 samples, 32 output channels and a contraction depth of 64. The decoder returns `[f32;4]` and the launch grid stays the same. `examples/metal/kernels.blood` shows both layouts. The Neutrino decoder counts how often the two layouts would have to read each expert's weights and chooses the compact tile when it needs at most one third more reads.

## Half-precision and bfloat data

Blood `[f16]` inputs become Metal `half` buffers. The runner rounds JSON numbers directly to binary16, rejects out-of-range values and binds the true element count. A helper can compute in `f16`, use `to_bits()` and `std.f16.from_bits` to preserve the bit pattern, or widen to `f32`. Use `0.5f32.to_f16()` to make a half constant. Output buffers, matrix accumulators and reductions use `f32`.

For BF16 inputs use `[u16]` containing the raw upper 16 bits of each binary32 value. The [example matrix decoder](../../examples/metal/filters.blood) reconstructs the values with a shift and `std.f32.from_bits`. The example below multiplies a 2×3 activation matrix by two rows of weights. The value 16256 is the BF16 representation of 1.

```sh
temper metal run examples/metal/filters.blood examples/metal/statistics.blood \
  --kernel matmul_bfloat --size 2x2 \
  --input '{"lhs":[1,2,3,4,5,6],"w":[16256,0,16256,0,16256,0],"dims":[3,2]}'
# [4,2,10,5]
```

## Four simultaneous reductions

A `reduce_` kernel returning `[f32;4]` issues a vector SIMD sum. Component `c` lands at `result[(4 * sample + c) * width + row]`. This lets four independent rows share one read of the same matrix coefficients. Temper uses it for four independent policy continuations when the output width is uneven.

A group can also reuse activations across adjacent outputs. In `reduce_4x1_`, component `c` contributes to column `4 * row + c` of sample `sample`. In `reduce_4x4_`, component `4 * c + s` contributes to column `4 * row + c` of sample `4 * sample + s`. The output is stored sample by sample with adjacent columns contiguous. The metadata gives the number of columns in `tile`, the number of samples in `tile_samples` and their product in `output_width`. Pass the number of groups to `--size`. For example, `reduce_4x4_dot` in [the example kernels](../../examples/metal/kernels.blood) takes eight rows with 32 coefficients in each input to produce an 8×8 output at `--size 2x2`.

```sh
temper metal run examples/metal/kernels.blood --kernel reduce_four --size 2x1 \
  --input '{"x":[1,2,3,4,5,6,7,8],"w":[2,1,1,3],"dims":[2]}'
# [4,7,10,15,16,23,22,31]
```

## Walsh-Hadamard transform

`simd_hadamard(x, offset, lane)` reads one 128-element block of `f32` and returns four elements of the unnormalized transform per lane. All 32 lanes must enter with the same offset. A second transform followed by scaling by 1/128 recovers the input. [The FV51 rotation](../../src/apple/rotation.blood) combines blocks with additional butterflies before mixing groups.

## Cooperative argmax

In a `simd_` or `reduce_` kernel, `simd_argmax(x, offset, count, lane)` returns a `u32` index relative to the start of the selected slice. All 32 lanes receive the first index with the maximum value. They must call the intrinsic with the same range. Checked kernels reject empty ranges, divergent offsets, out-of-bounds intervals and work beyond the loop budget. Temper uses this operation twice to reduce large vocabulary projections.

```sh
temper metal run examples/metal/kernels.blood --kernel reduce_argmax --size 2x1 \
  --input '{"x":[1,2,2,8,2,3],"dims":[3,2]}'
# [1,0]
```

## Cooperative dot products

In a `simd_` or `reduce_` kernel, `simd_dot(x, y, a, b, count, lane)` computes the dot product of two `f32` slices starting at offsets `a` and `b`. All 32 lanes must reach the same call with the same offsets and length. Every lane receives the full sum. See [the CPU implementation](../../src/apple/intrinsics.blood) for the corresponding Blood definition. The checked compiler guards the range and the work budget.

For example, this kernel scales each consecutive group of 128 features by a common dot product.

```blood
pub fn simd_weighted(x: [f32], y: [f32], row: u32, sample: u32, lane: u32) -> [f32;4] {
    let a = row*128
    let weight = simd_dot(x,y,a,sample*128,128,lane)
    let i = a+lane*4
    return [weight*x[i],weight*x[i+1],weight*x[i+2],weight*x[i+3]]
}
```

Temper's causal attention uses this dispatch shape for the online softmax and all three activation gradients. The backward pass reconstructs the causal window for each key, which lets it accumulate gradients without atomics or a quadratic attention buffer.

## Tiled products

Use `dims: [u32]` as the second slice in a matrix decoder. Its first two values are the input depth and projected width. The compiler adds an `lhs` input at slot 0. Bind the weight slice at 1, the result at 2, the dimensions at 3 and any remaining inputs in order. Bind `[width, samples, depth]` as three unsigned 32-bit integers at slot 29. Dispatch `ceil(width / Kernel.tile) × ceil(samples / Kernel.tile_samples)` groups of 128 threads. The default tile side is 32. The wrapper pads partial tiles and accumulates in FP32 with SIMD-group matrix operations.

Use `matmul_epilogue_` for a dense FP32 multiply with a final elementwise operation. The compiler supplies `lhs` and `w` as FP32 inputs. Start the function with `dims: [u32]` containing depth and output width, follow it with any extra read-only slices, and finish with the linear output index and accumulator. The 8×32 tile supports partial rows, columns and contraction steps. Weights have shape [width, depth] for `matmul_epilogue_` and [depth, width] for `matmul_transposed_epilogue_`.

```blood
fn matmul_epilogue_bias(dims: [u32], bias: [f32], index: u32, value: f32) -> f32 {
    value+bias[index%dims[1]]
}
```

The prefix `matmul_transposed_` visits consecutive output rows together for a transposed right-hand operand. `matmul_outer_` additionally reads the left operand in transposed order for per-parameter gradients. The scalar Blood function still defines the right-hand coefficient in both layouts.

A `matmul_` decoder can also return `[f32;4]`. The compiler asks for four consecutive coefficients at a time along `k` for standard products or `row` for transposed and outer products. The corresponding dimension must be a multiple of four. It records `coefficient_width: 4` in the binding metadata and still produces one scalar per output element. The Q4 kernels share a single scale and bias across the four decoded nibbles.

```sh
temper metal run examples/metal/kernels.blood --kernel matmul_quad --size 2x2 \
  --input '{"lhs":[1,2,3,4,0,1,2,3],"w":[2,0,1,1,3,2,4,1],"dims":[4,2]}'
```

Use `matmul_wide_` or `matmul_transposed_wide_` with a four- or eight-coefficient decoder to select 64×64 tiles. The compiler shares decoded weights and activations across four SIMD groups, reuses each matrix fragment in four products and emits a bounds-checked store for partial output tiles. The host can inspect `tile: 64` and `tile_samples: 64` in the kernel metadata.

Use `matmul_wide_stream_` or `matmul_transposed_wide_stream_` for 64×64 tiles with activation pairs loaded directly into registers. The right panel is 16 coefficients deep. The `stream_f16_` and `stream_bf16_` forms take four-value decoders over native half values and BF16 words respectively. They convert the decoded values back to their storage type for the matrix multiply. Use these forms when the decoder returns the original 16-bit values. The general stream keeps both operands in FP32, including all decoded Q4 values.

For guarded two-operand matrix instructions use `f16mma_` or `bf16mma_` after the layout, for example `matmul_wide_f16mma_q4` or `matmul_transposed_grouped_compact_bf16mma_expert`. All four SIMD groups must agree that every input and decoded weight in a panel is exactly representable as a normal value or zero. The first failing panel and the rest of the contraction use the original FP32 values. Accumulation stays in FP32 throughout. Arbitrary full-precision activations commonly select that fallback. Both paths reuse the same threadgroup storage. Native 16-bit streams can also narrow an exact activation panel.

`matmul_128x64_` and `matmul_transposed_128x64_` accept an eight-coefficient decoder. Four SIMD groups share a 16-element contraction slice. Each group accumulates 32 columns across 64 samples. Dispatch with `tile: 128` and `tile_samples: 64` in either direction. The [example kernels](../../examples/metal/kernels.blood) exercise both layouts.

Returning `[f32;8]` sets `coefficient_width: 8` and expands each call into two consecutive groups of four coefficients. That axis must be a multiple of eight. For affine Q4 this shares one packed word, scale and offset across all eight outputs. The input values and accumulators stay in FP32.

```sh
temper metal run examples/metal/kernels.blood --kernel matmul_wide_eight --size 1x1 \
  --input '{"lhs":[1,2,3,4,0,1,2,3],"w":[2,0,1,1,3,2,4,1],"dims":[8,1]}'
# [22]
```

```sh
temper metal run examples/metal/kernels.blood --kernel matmul_wide_quad --size 2x2 \
  --input '{"lhs":[1,2,3,4,0,1,2,3],"w":[2,0,1,1,3,2,4,1],"dims":[4,2]}'
```

## Tiled attention

A function named `flash_128_NAME` or `flash_256_NAME` supplies the predicate shared by forward, query-gradient and key/value-gradient kernels. A training pass holds one tile of scores at a time. Rows use absolute positions, including any query prefix. The scheduler skips whole blocks outside the causal window. The predicate applies the exact row boundaries and can also keep different segments separate.

```blood
fn flash_128_causal(dims: [u32], query: u32, key: u32) -> bool {
    key <= query && (dims[3] == 0 || query-key < dims[3])
}
```

Use token-major FP32 buffers with adjacent head channels. Bind `dims` as `[query_heads, kv_heads, width, window, scale_bits, key_count, query_count]`. A zero window means full causal attention. Launch one 32-lane SIMD group per head and eight rows. For `metal run` pass the logical size `heads×query_count` with a lowercase ASCII x. Backward requires equal lengths.

| Entry | Inputs in addition to q, k, v, dims | Output planes |
| --- | --- | --- |
| `flash_128_causal` | None | Context, base-2 maximum and inverse mass per row |
| `dq_flash_128_causal` | dy, stats, context | dQ, then one dot product per row |
| `dkv_flash_128_causal` | dy, stats, delta | dK, then dV, using the KV head count |

Supply the final two planes of the forward result together as `stats` and the trailing plane of the query derivative as `delta`. The 256-wide family has the same layout. Every query head sharing a key contributes to a single deterministic dK/dV accumulator.

## Language and limits

The interactive runner accepts one JSON object with nonempty arrays named after the input buffers. It rejects duplicate bindings, trailing documents and invalid numeric values. You can reuse a file across kernels. Unused fields are ignored. The input file and the combined decoded buffers each have a 256 MiB limit. One buffer can contain at most 64 MiB. Output is limited to 16,777,216 floats.

- Use `i32` for signed arithmetic, offsets and ranges. `u32` and `u64` support arithmetic and bitwise operators. Slices also accept `u8`, `u16` and `f16`. Widen unsigned bytes and words to `u32` for arithmetic. Scalar helpers can use booleans, `f32` math, comparisons, explicit conversions, `std.num.min`, `std.num.max` and `std.num.clamp`. Use `0.0` for float literals, `0i32` for signed literals and `0` for unsigned indices. Convert signed indices to `u32` after checking or clamping them. See [the stencil and gather examples](../../examples/metal/filters.blood).
- Checked kernels report integer overflow and invalid shifts. Annotate a function with `@overflow(wrap)` to wrap addition, subtraction, multiplication and negation and mask shift counts. Integer division by zero and `i32.MIN / -1` or its remainder still fail. Float conversions to `i32` and `u32` saturate and map NaN to zero. Floating point contraction and reduction order can change low bits.
- A top-level `const` can hold a typed scalar literal. The compiler resolves these across the supplied files. Use `let`, assignments, `if`/`else if`/`else`, `while`, `for i in lo..hi`, `break`, `continue`, explicit returns and final expressions. Single-expression conditional branches evaluate only the chosen arm. The compiler checks types, name resolution and return paths. Pure helpers can be defined anywhere in the supplied files. Heap objects, services, arbitrary trait implementations, recursion, implicit imports, scattered writes and general Blood programs are outside this subset.
- The [trainer kernels](../../src/apple/lanes.blood) use target-specific scalar conversions defined for CPU use in [intrinsics.blood](../../src/apple/intrinsics.blood). `make kernels` regenerates their embedded MSL. `make check-kernels` detects a stale bundle. Bundle generation uses `metal.compile_with` with checks disabled for trusted kernels whose inputs are sized by the host. Normal compilation, checking and execution always enable the guards.
- This package is a source compiler. Apple's Metal runtime finishes compilation on the target device. The standalone Xcode Metal toolchain is optional. Only run trusted local code. Kernel execution is absent from both HTTP servers.
