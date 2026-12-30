// Zero-sync direct-F32 Q6_K vec v2 (WG=16, ZERO b-arrays -> 107 GB/s across N=1..8!)
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BF32V { vec4 b4[]; } bf32v;

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * NUM_ROWS;
    if (first_row >= p.M) return;
    uint nb = p.K >> 8;
    uint n = tid >> 3;
    uint l8 = tid & 7u;
    uint is = l8 >> 2;
    uint k_v4 = p.K >> 2;

    float temp[NUM_COLS][NUM_ROWS];
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j)
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r)
            temp[j][r] = 0.0;

    for (uint i = 0u; i < nb; ++i) {
        uint base_v4 = i * 64u + n * 32u + l8;
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            uint row = first_row + r;
            if (row < p.M) {
                uint b16 = (row * nb + i) * 105u;
                uint ql0_u = b16 + n * 32u + l8 * 2u;
                uint ql1_u = ql0_u + 16u;
                uint qh_u  = b16 + 64u + n * 16u + l8 * 2u;
                uint ql0 = uint(a16.w16[ql0_u]) | (uint(a16.w16[ql0_u + 1u]) << 16);
                uint ql1 = uint(a16.w16[ql1_u]) | (uint(a16.w16[ql1_u + 1u]) << 16);
                uint qh  = uint(a16.w16[qh_u])  | (uint(a16.w16[qh_u  + 1u]) << 16);

                uint sb = b16 * 2u + 192u + n * 8u + is;
                float d = unpackHalf2x16(uint(a16.w16[b16 + 104u])).x;
                float s0 = d * float(int(int8_t(a8.w8[sb + 0u])));
                float s1 = d * float(int(int8_t(a8.w8[sb + 2u])));
                float s2 = d * float(int(int8_t(a8.w8[sb + 4u])));
                float s3 = d * float(int(int8_t(a8.w8[sb + 6u])));

                vec4 w0 = (vec4(ivec4(unpack8( ql0       & 0x0F0F0F0Fu)) | ivec4(unpack8(((qh      ) & 0x03030303u) << 4))) - 32.0) * s0;
                vec4 w1 = (vec4(ivec4(unpack8( ql1       & 0x0F0F0F0Fu)) | ivec4(unpack8(((qh >> 2u) & 0x03030303u) << 4))) - 32.0) * s1;
                vec4 w2 = (vec4(ivec4(unpack8((ql0 >> 4) & 0x0F0F0F0Fu)) | ivec4(unpack8(((qh >> 4u) & 0x03030303u) << 4))) - 32.0) * s2;
                vec4 w3 = (vec4(ivec4(unpack8((ql1 >> 4) & 0x0F0F0F0Fu)) | ivec4(unpack8(((qh >> 6u) & 0x03030303u) << 4))) - 32.0) * s3;

                [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
                    uint idx = j * k_v4 + base_v4;
                    temp[j][r] += dot(bf32v.b4[idx +  0u], w0) + dot(bf32v.b4[idx +  8u], w1)
                                + dot(bf32v.b4[idx + 16u], w2) + dot(bf32v.b4[idx + 24u], w3);
                }
            }
        }
    }

    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (tid == 0u && first_row + r < p.M) {
                dst.outd[j * p.bscale_off + first_row + r] = v;
            }
        }
    }
}
