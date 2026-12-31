// Vectorize across (camera, pose) pairs. The joint loop order, the four
// partial sums used by NumPy's contiguous einsum, and the double precision
// intermediate in float32 hypot all matter for ties.
#include <math.h>
#include <stdint.h>

enum { LANES = 128 };

void align_views(int n, int stride, int joints,
                 const int32_t *indices, const float *factors,
                 const float *restrict x, const float *restrict y,
                 float *restrict output) {
    float *mx = output, *my = mx + n, *dot = my + n;
    float *cross = dot + n, *norm = cross + n;
    for (int i = 0; i < n; i += LANES) {
        const int count = n - i < LANES ? n - i : LANES;
        float cx[LANES] = {0}, cy[LANES] = {0};
        float xx[LANES] = {0}, yy[LANES] = {0}, xy[LANES] = {0}, yx[LANES] = {0};
        float sum[4][LANES] = {{0}};
        for (int j = 0; j < joints; ++j) {
            const int k = indices[j] * stride + i;
            const float w = factors[j];
            #pragma omp simd
            for (int l = 0; l < count; ++l) {
                cx[l] += w * x[k+l];
                cy[l] += w * y[k+l];
            }
        }
        for (int j = 0; j < joints; ++j) {
            const int k = indices[j] * stride + i;
            const float w = factors[j], wx = factors[j+joints], wy = factors[j+2*joints];
            #pragma omp simd
            for (int l = 0; l < count; ++l) {
                const float a = x[k+l] - cx[l], b = y[k+l] - cy[l];
                xx[l] += a * wx;
                yy[l] += b * wy;
                xy[l] += a * wy;
                yx[l] += b * wx;
                sum[j%4][l] += (a*a + b*b) * w;
            }
        }
        #pragma omp simd
        for (int l = 0; l < count; ++l) {
            mx[i+l] = cx[l];
            my[i+l] = cy[l];
            dot[i+l] = xx[l] + yy[l];
            cross[i+l] = xy[l] - yx[l];
            norm[i+l] = (sum[0][l] + sum[1][l]) + (sum[2][l] + sum[3][l]);
        }
    }
}

void score_views(int n, int stride, int joints,
                 const int32_t *indices, const float *factors,
                 const float *restrict x, const float *restrict y,
                 const float *restrict alignment, float *restrict costs) {
    const float *cx = alignment, *cy = cx + n, *cs = cy + n;
    const float *sn = cs + n, *scale = sn + n;
    for (int i = 0; i < n; i += LANES) {
        const int count = n - i < LANES ? n - i : LANES;
        float sum[4][LANES] = {{0}};
        for (int j = 0; j < joints; ++j) {
            const int k = indices[j] * stride + i;
            const float w = factors[j], qx = factors[j+3*joints], qy = factors[j+4*joints];
            #pragma omp simd
            for (int l = 0; l < count; ++l) {
                const int t = i + l;
                const float a = x[k+l] - cx[t], b = y[k+l] - cy[t];
                const double dx = (a*cs[t] - b*sn[t]) * scale[t] - qx;
                const double dy = (a*sn[t] + b*cs[t]) * scale[t] - qy;
                const float r = (float)sqrt(dx*dx + dy*dy);
                const float loss = (r > .7f ? .7f : r) + .45f * (r > .7f ? r - .7f : 0.f);
                sum[j%4][l] += loss * w;
            }
        }
        #pragma omp simd
        for (int l = 0; l < count; ++l) {
            costs[i+l] = (sum[0][l] + sum[1][l]) + (sum[2][l] + sum[3][l]);
        }
    }
}

// NumPy matmul uses a different reduction for a contiguous row of 6 or
// 12 joints. Enable this path only after checking the installed BLAS.
static inline float dot_row(int n, const float *a, const float *b) {
    float p0 = a[0]*b[0], p1 = a[1]*b[1], p2 = a[2]*b[2], p3 = a[3]*b[3];
    if (n == 6)
        return ((p0+p1)+(p2+p3)) + (a[4]*b[4] + a[5]*b[5]);
    p0 = fmaf(a[4],b[4],p0) + a[8]*b[8];
    p1 = fmaf(a[5],b[5],p1) + a[9]*b[9];
    p2 = fmaf(a[6],b[6],p2) + a[10]*b[10];
    p3 = fmaf(a[7],b[7],p3) + a[11]*b[11];
    return (p0+p1)+(p2+p3);
}

static inline float positive(float v) { return v > 0 ? v : 0; }
static inline float denom(float v) { return v > 1e-6f ? v : 1e-6f; }

static inline __attribute__((always_inline)) float stretch_one(int joints, int i, int stride,
                                const int32_t *indices, const float *w,
                                const float *x, const float *y,
                                float cx, float cy, float cs, float sn,
                                float *ratio) {
    float a[12], b[12], xx[12], yy[12];
    const float *wx = w+joints, *wy = wx+joints, *qx = wy+joints, *qy = qx+joints;
    for (int j = 0; j < joints; ++j) {
        int k = indices[j]*stride+i;
        float dx = x[k]-cx, dy = y[k]-cy;
        a[j] = dx*cs - dy*sn;
        b[j] = dx*sn + dy*cs;
        xx[j] = a[j]*a[j];
        yy[j] = b[j]*b[j];
    }
    float sx = positive(dot_row(joints,a,wx)) / denom(dot_row(joints,xx,w));
    float sy = positive(dot_row(joints,b,wy)) / denom(dot_row(joints,yy,w));
    float r = sqrtf(sx / denom(sy));
    r = r < .78f ? .78f : (r > 1.28f ? 1.28f : r);
    *ratio = r;
    for (int j = 0; j < joints; ++j) {
        a[j] *= r;
        b[j] /= r;
        xx[j] = a[j]*a[j] + b[j]*b[j];
    }
    float scale = positive(dot_row(joints,a,wx)+dot_row(joints,b,wy)) / denom(dot_row(joints,xx,w));
    for (int j = 0; j < joints; ++j) {
        double dx = a[j]*scale-qx[j], dy = b[j]*scale-qy[j];
        float d = (float)sqrt(dx*dx+dy*dy);
        xx[j] = (d > .5f ? .5f : d) + .45f*(d > .5f ? d-.5f : 0.f);
    }
    return dot_row(joints,xx,w);
}

void stretch_views(int n, int stride, int joints,
                   const int32_t *indices, const float *factors,
                   const float *restrict x, const float *restrict y,
                   float *restrict alignment, float *restrict costs) {
    const float *cx = alignment, *cy = cx + n, *cs = cy + n, *sn = cs + n;
    float *ratio = alignment + 4*n;
    if (joints == 6) {
        #pragma omp simd
        for (int i = 0; i < n; ++i)
            costs[i] = stretch_one(6,i,stride,indices,factors,x,y,cx[i],cy[i],cs[i],sn[i],ratio+i);
    } else if (joints == 12) {
        #pragma omp simd
        for (int i = 0; i < n; ++i)
            costs[i] = stretch_one(12,i,stride,indices,factors,x,y,cx[i],cy[i],cs[i],sn[i],ratio+i);
    }
}
