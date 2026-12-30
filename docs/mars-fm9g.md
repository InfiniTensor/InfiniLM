# FM9G 70B on Mars X203

Use the original BF16 checkpoint for InfiniLM. The qwen2 conversion is for
vLLM. Compare the tensor names, shapes, dtypes and values before timing a
new conversion. Run one engine at a time with eight free devices on one
host. Keep the BF16 and W8A8 results separate.

## Build and runtime

Follow the [Mars build](mars-qwen235.md#runtime) with the pinned submodules.
Use `scripts/configs/infiniops_ops_mars_fm9g.json` in InfiniOps for
`INFINI_OPS_OPS`. Rebuild InfiniLM against the installed headers.
With a Mars HPCC toolchain and the InfiniLM Python package on the path,
use the following settings before engine construction.

```bash
unset INFINILM_MARS_NGRAM INFINILM_MARS_QK_CACHE INFINIOPS_MARS_GROUPED_DECODE
unset HCCL_FC_MAX_BLOCKS
export INFINIOPS_MARS_SPLIT_KV=1
export INFINILM_GRAPH_BATCH_SIZES=1,4,8,16
export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=32
export INFINILM_MAX_NUM_BATCHED_TOKENS=3840
export INFINILM_WEIGHT_READ_MODE=buffered INFINILM_PREFILL_BURST_LIMIT=64
export INFINILM_MARS_BATCH_UPLOAD=1
export INFINILM_MARS_TP_EMBEDDING=1
export INFINILM_MARS_TP_HEAD=1 INFINILM_MARS_BIAS_ROPE_CACHE=1
export INFINILM_MARS_HEAD_MAJOR_KV=1 INFINILM_MARS_ALIGN_MLP=1
export INFINILM_MARS_BLOCKED_LINEAR=1
export INFINILM_MARS_COMPACT_BF16=1
```

Use TP8, BF16, paged FlashAttention, graph mode, pre-transposed dense
weights, 512 pages of 256 positions, max batch 16, max cache length 8192,
max output 4096, chunked prefill 3840 and disabled prefix caching.
The prefill budget packs three 1024-token slices or a full 3840-token
chunk. Keep each request within its own context limit.

The head-major switch stores each 256-token page in head order while
keeping the logical shape and slot IDs unchanged. Prepare backs up and
restores the same logical slots. Fused decode rounds the bias addition
before rotation. For TP8 BF16 without MLP bias, the alignment switch
pads each 3696-channel gate and up shard with 16 zero channels. The
down projection receives the same padding on its input axis and keeps
its row-major weights. Disable each switch by unsetting it before model
construction.

## Lossless decode cache

Set `INFINILM_MARS_COMPACT_KV=1` together with the head-major switch to use
the compact cache. Use exclusive pages, a graph table width of 32, no KV
transfer, single-token decode and up to 8192 prompt plus completion tokens.
Unset the compact cache switch to return to the standard paged kernels.
This setting is independent of the compact BF16 weight switch.

Each completed 64-token tile stores packets of 32 BF16 values using a
shared exponent base when the exponent range is at most 15. Wider packets
keep all 16 bits in four stripes. The fourth stripe stays allocated in
both cases. The extra tag storage for 512 pages is 640 MiB per rank across
80 layers. The layout saves read bandwidth for compressible packets.
The final incomplete tile stays row-major. Decode merges its scores with
the completed tiles using FP32 softmax statistics. The cache restores
bitwise, while attention reduction order and BF16 softmax rounding can
change logits. Before varlen prefill, restore any completed tiles in the
previous prefix. Repack the completed tiles after attention. Capture
backs up the first tile and its tags for each affected page.

## Blocked BF16 projections

With pre-transposition and aligned MLP enabled, the blocked linear switch
packs the dense TP8 QKV, gate/up and down projection shards during load.
The five axes are K tiles of 32, N tiles of 16, four K groups, 16 output
channels and eight BF16 values. The attention output projection keeps its
original layout. No weight or activation is quantized by this switch.

The small matrix kernel consumes one to 16 rows and accumulates in FP32.
After the first layer the residual add and RMSNorm write tiled activations
for QKV and gate/up. Down projection takes the tiled SwiGLU result.
These operations share the same graph-owned scratch buffer as paged
attention on the serial submission stream. Larger inputs unpack one
projection on the stream before calling hcBLAS. For a dense comparison
without this packing, unset `INFINILM_MARS_BLOCKED_LINEAR` and reload.

### Lossless BF16 storage

The optional compact switch requires blocked weights. For each vector of
eight BF16 numbers, store a base exponent and four bits of exponent offset
per number. All sign and mantissa bits are kept. When the exponent range
exceeds 15 or the base would use bit 7, an exception record holds all 16
original bytes. Each group of 2048 vectors reserves 128 exception records.
On overflow the entire projection shard keeps the original blocked layout.
A device-side round trip checks every encoded vector against the source
before the model can use it. Any mismatch fails the load.

This internal storage reserves 14 bits per weight including exception
capacity. The opaque five-dimensional allocation has last extent seven.
Read the original checkpoint for conversion or export. Both large and
small projections restore the original BF16 operands before multiplication.
To compare the two layouts, unset `INFINILM_MARS_COMPACT_BF16` and reload.

The compact format groups four vectors from corresponding positions
in each quarter of the reduction dimension. A wave reads three payload
stripes and one word of four base exponents per lane. The four vectors
are restored in registers for matrix multiplication. The exception
table and the bitwise check apply to the grouped format as well.

For four or 16 input rows, compact QKV uses 12 waves per 32 output
channels. The gate/up projection partitions the input channels into
two parts and accumulates each part in FP32. In the normalized path
the reduction also runs SwiGLU and emits 3712 channels in tiles of
eight. Down projection consumes those tiles without an extra transpose.
The gate, up and activated values still round to BF16. The order of
FP32 additions can change compared with the single-part kernel.

## W8A8

```bash
python scripts/quantize_fm9g_w8a8.py "$BF16_DIRECTORY" "$NEW_W8A8_DIRECTORY"
```

The converter expects a single PyTorch checkpoint and a new destination.
Use a CPU host with enough memory for all original weights and conversion
buffers. Keep the BF16 KV cache, embedding and output head. For the
initial quantized configuration, unset `INFINILM_MARS_COMPACT_BF16`,
`INFINILM_MARS_BLOCKED_LINEAR`, `INFINILM_MARS_TP_HEAD`,
`INFINILM_MARS_ALIGN_MLP`, `INFINILM_MARS_HEAD_MAJOR_KV` and
`INFINILM_MARS_BIAS_ROPE_CACHE` and disable pre-transposition. Verify
per-channel weight scales, dynamic per-token quantization and graph
replay using the [dense operator checks](../third_party/InfiniCore/submodules/InfiniOps/tests/native/mars_dense/README.md).

## Offline checks

Use the same seed and token IDs for both engines. Warm up with 3840
positions and a 4 × 128 batch before recording 16 × 128, 4 × 1024,
4 × 4096, 16 × 1024 and 16 × 4096. Each length applies independently
to prompt and completion. Use greedy decoding with EOS ignored and
no speculative decoding. Count only delivered output tokens. Validate
each request and include prefill, scheduling, decode and final output
collection. Check normal chat separately with EOS enabled. Keep graph
traces outside the timed region.
