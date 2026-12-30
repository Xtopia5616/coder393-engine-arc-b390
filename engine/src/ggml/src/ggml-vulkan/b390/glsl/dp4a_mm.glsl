#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_shuffle : require
// Register-tiled DP4A matmul: NO buf_a SLM, NO barrier on A!
// Each subgroup handles 2 rows (1 pair) at a time? Actually BM rows across WG_SIZE/16 subgroups!
// Lanes 0..15 of a subgroup cooperate on K=32 (4 sub-lanes per 8 weights, 2 threads per 16 weights? No:
// Wait: 16 threads = 8 subblocks (s=0..7) x 2 pairs of l (l0=0,2)! Wait — or 4 threads (l=0..3) per subblock x 4 pairs = 8 rows!
// YES!! 4 pairs (8 rows = 1 full 880B microtile!) x 4 lanes (l=0..3) = 16 threads!
// Every subgroup streams its OWN 8 rows, loading B (32 weights = 8 uints x BN cols) into SLM ONCE per superblock/subblock!
// Wait: 1 superblock has 8 subblocks (256 weights = 64 uints x BN cols). For BN=16: 64*16*4B = 4096B SLM!
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BQ8_32 { uint b32[]; } bq8_32;

shared uint sh_b[BN * 64]; // 256 int8 = 64 uint per col for 1 superblock! (BN=16 -> 4KB, BN=8 -> 2KB)
shared float sh_bd[BN * 8]; // 8 scales per col for 1 superblock

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID; // 0..15
    uint n_sg = WG_SIZE / 16u;
    uint rows_per_sg = BM / n_sg; // 4 or 8
    uint sg_row0 = gl_WorkGroupID.x * BM + sg * rows_per_sg;

    uint l = lane & 3u;
    uint m0 = lane >> 2u; // 0..3 -> 1 pair inside the 4-pair (8-row) microtile!

    float acc[8][BN]; // max rows_per_sg=8? Only iterate 2 rows per sub-pass? We'll store per-lane: 1 pair (2 rows) per lane!
    // Wait: lanes 0..3 reduce row 0,1; 4..7 reduce row 2,3; 8..11 reduce row 4,5; 12..15 reduce row 6,7!
    // If rows_per_sg = 8, each lane ONLY holds 2 rows x BN cols of accumulators!!
    // If rows_per_sg = 4, 2 pairs share 16 threads -> 8 threads per pair (still 1 superblock). Here use 8 rows/sg!
    float tmp[2][BN];
    [[unroll]] for (uint c = 0u; c < BN; ++c) { tmp[0][c] = 0.0; tmp[1][c] = 0.0; }

    uint nb = p.K / 32u;
    uint k_u32 = p.K / 4u;
    uint n_tiles_b = (BN * 16u + WG_SIZE - 1u) / WG_SIZE; // uvec4 loads per superblock (64 u32 = 16 uvec4 per col)

    for (uint i = 0u; i < 26u; ++i) {
        // Cooperatively load B superblock (256 weights x BN cols) into SLM
        [[unroll]] for (uint t = 0u; t < BN * 16u; t += WG_SIZE) {
            uint idx = t + tid;
            if (idx < BN * 16u) {
                uint c = idx >> 4u;
                uint off = idx & 15u;
                uint fc = min(c, p.N - 1u);
                uvec4 v = bq8.b128[fc * (k_u32 / 4u) + i * 16u + off];
                sh_b[c * 64u + off * 4u + 0u] = v.x;
                sh_b[c * 64u + off * 4u + 1u] = v.y;
                sh_b[c * 64u + off * 4u + 2u] = v.z;
                sh_b[c * 64u + off * 4u + 3u] = v.w;
            }
        }
        [[unroll]] for (uint t = 0u; t < BN * 8u; t += WG_SIZE) {
            uint idx = t + tid;
            if (idx < BN * 8u) {
                uint c = idx >> 3u;
                uint s = idx & 7u;
                uint fc = min(c, p.N - 1u);
                sh_bd[c * 8u + s] = bscale.bs[fc * nb + i * 8u + s];
            }
        }
        barrier();

        // Now each subgroup processes its 8-row (4-pair) microtile(s)!
        // For rows_per_sg == 4, we use m = m0 & 1 and 2 subblocks at a time (wait: keep rows_per_sg==8 for BM=32,w64; for BM=16,w64 -> 4 rows/sg = 2 pairs x 2 subblocks!)
        if (BM / (WG_SIZE / 16u) == 8u) {
            uint base = ((sg_row0 >> 7) * 26u + i) * 14080u + ((sg_row0 & 127u) / 8u) * 880u;
            vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m0]);
            [[unroll]] for (uint s = 0u; s < 8u; ++s) {
                uint stripe = s * 4u + m0;
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]);
                uint lane_a = 4u * stripe + l;
                uint q = a32.w32[base / 4u + lane_a];
                uint sign = uint(a16.w16[base / 2u + 256u + lane_a]);
                int g0a = int(signed_grid_p((q & 255u) | (((high >> (2u * l)) & 1u) << 8), sign));
                int g1a = int(signed_grid_p(((q >> 8) & 255u) | (((high >> (2u * l)) & 2u) << 7), sign >> 4));
                uint lo_b = q >> 16u;
                uint hi_b = high >> (8u + 2u * l);
                uint sg_b = sign >> 8u;
                int g0b = int(signed_grid_p((lo_b & 255u) | ((hi_b & 1u) << 8), sg_b));
                int g1b = int(signed_grid_p(((lo_b >> 8) & 255u) | ((hi_b & 2u) << 7), sg_b >> 4));
                uint boff = s * 8u + 2u * l;
                [[unroll]] for (uint c = 0u; c < BN; ++c) {
                    int b0 = int(sh_b[c * 64u + boff]);
                    int b1 = int(sh_b[c * 64u + boff + 1u]);
                    float bd = sh_bd[c * 8u + s];
                    int s0 = dotPacked4x8EXT(g0a, b0) + dotPacked4x8EXT(g1a, b1);
                    int s1 = dotPacked4x8EXT(g0b, b0) + dotPacked4x8EXT(g1b, b1);
                    tmp[0][c] = fma(db.x * bd, float(s0), tmp[0][c]);
                    tmp[1][c] = fma(db.y * bd, float(s1), tmp[1][c]);
                }
            }
        } else {
            // 4 rows/sg -> 2 pairs (m_local = m0 & 1), 2 parallel subblocks (s_off = m0 >> 1)
            uint m_loc = m0 & 1u;
            uint s_off = m0 >> 1u;
            uint micro = (sg_row0 & 127u) / 8u;
            uint m_base = ((sg_row0 & 7u) / 4u) * 2u;
            uint m = m_base + m_loc;
            uint base = ((sg_row0 >> 7) * 26u + i) * 14080u + micro * 880u;
            vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
            [[unroll]] for (uint s0 = 0u; s0 < 8u; s0 += 2u) {
                uint s = s0 + s_off;
                uint stripe = s * 4u + m;
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]);
                uint lane_a = 4u * stripe + l;
                uint q = a32.w32[base / 4u + lane_a];
                uint sign = uint(a16.w16[base / 2u + 256u + lane_a]);
                int g0a = int(signed_grid_p((q & 255u) | (((high >> (2u * l)) & 1u) << 8), sign));
                int g1a = int(signed_grid_p(((q >> 8) & 255u) | (((high >> (2u * l)) & 2u) << 7), sign >> 4));
                uint lo_b = q >> 16u;
                uint hi_b = high >> (8u + 2u * l);
                uint sg_b = sign >> 8u;
                int g0b = int(signed_grid_p((lo_b & 255u) | ((hi_b & 1u) << 8), sg_b));
                int g1b = int(signed_grid_p(((lo_b >> 8) & 255u) | ((hi_b & 2u) << 7), sg_b >> 4));
                uint boff = s * 8u + 2u * l;
                [[unroll]] for (uint c = 0u; c < BN; ++c) {
                    int b0 = int(sh_b[c * 64u + boff]);
                    int b1 = int(sh_b[c * 64u + boff + 1u]);
                    float bd = sh_bd[c * 8u + s];
                    int s0v = dotPacked4x8EXT(g0a, b0) + dotPacked4x8EXT(g1a, b1);
                    int s1v = dotPacked4x8EXT(g0b, b0) + dotPacked4x8EXT(g1b, b1);
                    tmp[0][c] = fma(db.x * bd, float(s0v), tmp[0][c]);
                    tmp[1][c] = fma(db.y * bd, float(s1v), tmp[1][c]);
                }
            }
        }
        barrier();
    }

    // Reduce within subgroup using subgroupShuffleXor!
    if (BM / (WG_SIZE / 16u) == 8u) {
        [[unroll]] for (uint c = 0u; c < BN; ++c) {
            float v0 = tmp[0][c];
            float v1 = tmp[1][c];
            v0 += subgroupShuffleXor(v0, 1u);
            v0 += subgroupShuffleXor(v0, 2u);
            v1 += subgroupShuffleXor(v1, 1u);
            v1 += subgroupShuffleXor(v1, 2u);
            if (l == 0u && c < p.N) {
                dst.outd[c * p.M + sg_row0 + 2u * m0 + 0u] = v0;
                dst.outd[c * p.M + sg_row0 + 2u * m0 + 1u] = v1;
            }
        }
    } else {
        [[unroll]] for (uint c = 0u; c < BN; ++c) {
            float v0 = tmp[0][c];
            float v1 = tmp[1][c];
            v0 += subgroupShuffleXor(v0, 1u);
            v0 += subgroupShuffleXor(v0, 2u);
            v0 += subgroupShuffleXor(v0, 8u);
            v1 += subgroupShuffleXor(v1, 1u);
            v1 += subgroupShuffleXor(v1, 2u);
            v1 += subgroupShuffleXor(v1, 8u);
            if (l == 0u && (m0 >> 1u) == 0u && c < p.N) {
                dst.outd[c * p.M + sg_row0 + 2u * (m0 & 1u) + 0u] = v0;
                dst.outd[c * p.M + sg_row0 + 2u * (m0 & 1u) + 1u] = v1;
            }
        }
    }
}
