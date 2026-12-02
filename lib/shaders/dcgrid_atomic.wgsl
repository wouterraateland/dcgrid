// DCGrid kernels that need atomics: k_dcgrid_refine_subblocks, k_dcgrid_refill_hash_table,
// k_dcgrid_move_blocks. links and hash are bound as atomic arrays here.

@group(0) @binding(4) var<storage, read_write> links: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> hashTbl: array<atomic<u32>>;

// Claims an empty slot for a key without atomicCompareExchangeWeak, which Safari on iOS 27 cannot
// compile (WebKit emits Metal that the iOS 27 compiler rejects). atomicAnd clears the top bit, which
// keys never use: an empty slot (all ones) becomes HASH_RESERVED and belongs to this thread, which then
// stores its key; a slot holding a key or HASH_RESERVED is unchanged. Returns the previous value
// (HASH_EMPTY when claimed).
//
// Unlike a compare-exchange this does not merge two threads inserting the same key in one dispatch (the
// second sees HASH_RESERVED and probes on). No dispatch does: refine_subblocks inserts distinct child
// positions and refill_hash_table distinct blocks, so a slot can only hold this key from an earlier
// dispatch, by which time its key is stored.
const HASH_RESERVED: u32 = 0x7fffffffu;

fn claimKey(i: u32, key: u32) -> u32 {
  let old = atomicAnd(&hashTbl[i], HASH_RESERVED);
  if (old == HASH_EMPTY) { atomicStore(&hashTbl[i], key); }
  return old;
}

fn insertBlock(position: vec3i, level: u32) -> u32 {
  let key = gridHash(position);
  let o = hashOffset(level);
  let size = hashSize(level);
  var slot = key % size;
  let slot0 = slot;

  loop {
    let prev = claimKey(o + slot, key);
    if (prev == key) {
      return atomicLoad(&hashTbl[params.HASH_VALUES + o + slot]);
    }
    if (prev == HASH_EMPTY) {
      let allocated = atomicAdd(&links[params.LOADS + level], 1u);
      if (allocated >= maxBlocksLevel(level)) {
        atomicSub(&links[params.LOADS + level], 1u);
        return NOT_FOUND;
      }
      let blockIndex = atomicLoad(&links[params.FREE + levelOffset(level) + allocated]);
      atomicStore(&hashTbl[params.HASH_VALUES + o + slot], blockIndex);
      blockPos[blockIndex] = vec4i(position, i32(level));
      return blockIndex;
    }
    slot = (slot + 127u) % size;
    if (slot == slot0) { break; }
  }
  return NOT_FOUND;
}

// args.a = n, args.b = numTouchedBlocks
@compute @workgroup_size(64)
fn refine_subblocks(@builtin(global_invocation_id) gid: vec3u) {
  let rank = gid.x;
  if (rank >= args.a) { return; }
  let touched = params.TOUCHED + args.b + rank;
  work[touched] = NOT_FOUND;

  let subblockIndex = work[params.DEST + rank];
  if (subblockIndex == NOT_FOUND) { return; }

  let parentBlockIndex = subblockIndex / 8u;
  let parent = blockPos[parentBlockIndex];
  let level = u32(parent.w);
  let d = vec3i(i32((subblockIndex / 4u) % 2u), i32((subblockIndex / 2u) % 2u), i32(subblockIndex % 2u));
  let childPosition = parent.xyz * 2 + d * BW;
  let childBlockIndex = insertBlock(childPosition, level - 1u);
  if (childBlockIndex == NOT_FOUND) { return; }

  atomicStore(&links[childBlockIndex], subblockIndex);
  atomicStore(&links[params.CHILD + subblockIndex], childBlockIndex);
  atomicOr(&links[params.FLAGS + parentBlockIndex], BLOCK_REFINED);
  atomicOr(&links[params.FLAGS + childBlockIndex], BLOCK_MOVED);

  work[touched] = childBlockIndex;
}

@compute @workgroup_size(64)
fn refill_hash_table(@builtin(global_invocation_id) gid: vec3u) {
  let blockIndex = gid.x;
  if (blockIndex >= params.M) { return; }
  let bp = blockPos[blockIndex];
  if (bp.w == INACTIVE) { return; }

  let level = u32(bp.w);
  let key = gridHash(bp.xyz);
  let o = hashOffset(level);
  let size = hashSize(level);
  var slot = key % size;
  let slot0 = slot;
  loop {
    let prev = claimKey(o + slot, key);
    if (prev == HASH_EMPTY || prev == key) {
      atomicStore(&hashTbl[params.HASH_VALUES + o + slot], blockIndex);
      return;
    }
    slot = (slot + 127u) % size;
    if (slot == slot0) { break; }
  }
}

// args.a = n
@compute @workgroup_size(64)
fn move_blocks(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= args.a) { return; }
  let blockIndex = work[i];

  // Activate previous parent subblock
  let prevParentSubblockIndex = atomicLoad(&links[blockIndex]);
  atomicStore(&links[params.CHILD + prevParentSubblockIndex], NOT_FOUND);

  // Move block
  let nextParentSubblockIndex = work[params.DEST + i];
  atomicStore(&links[params.CHILD + nextParentSubblockIndex], blockIndex);
  atomicStore(&links[blockIndex], nextParentSubblockIndex);

  let nextParentBlockIndex = nextParentSubblockIndex / 8u;
  let d = vec3i(
    i32((nextParentSubblockIndex / 4u) % 2u),
    i32((nextParentSubblockIndex / 2u) % 2u),
    i32(nextParentSubblockIndex % 2u));
  let level = blockPos[blockIndex].w;
  blockPos[blockIndex] = vec4i(2 * blockPos[nextParentBlockIndex].xyz + BW * d, level);
  atomicOr(&links[params.FLAGS + blockIndex], BLOCK_MOVED);
  atomicOr(&links[params.FLAGS + nextParentBlockIndex], BLOCK_REFINED);
}
