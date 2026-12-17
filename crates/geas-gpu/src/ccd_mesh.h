// Portions of this file re-implement MuJoCo algorithms (https://github.com/google-deepmind/mujoco),
// Copyright 2024 DeepMind Technologies Limited, Apache License 2.0. See NOTICE.
//
// MuJoCo's native convex collision (engine_collision_gjk.c: GJK, EPA, multi-contact by polygon
// clipping) for mesh-vs-mesh pairs with zero margin, as mjc_Convex runs it with nativeccd and
// multiccd on (MuJoCo 3.17 defaults). One source for two compilers:
//  * Metal (GEAS_MSL defined): R = float, mesh data in device memory, scratch in thread memory.
//  * C (host checks): R = double or float (CCD_SINGLE), checked against MuJoCo's own mj_collision.
// Differences from the C original: no recursion (the EPA horizon search uses an explicit stack),
// face map holds face indices instead of pointers, fixed-size scratch.

#ifdef GEAS_MSL
#define GD device
#define TH thread
#define FN inline
typedef float R;
#define CCD_SINGLE 1
#define RSQRT(x) sqrt(x)
#define RABS(x) fabs(x)
#else
#include <math.h>
#include <float.h>
#define GD
#define TH
#define FN static inline
#ifdef CCD_SINGLE
typedef float R;
#define RSQRT(x) sqrtf(x)
#define RABS(x) fabsf(x)
#else
typedef double R;
#define RSQRT(x) sqrt(x)
#define RABS(x) fabs(x)
#endif
#endif

#ifndef PN_T
#define PN_T float
#endif

#ifdef CCD_SINGLE
#define C_MINVAL 1e-15f
#define C_MAXLIMIT FLT_MAX
#define C_MINDIST2 1e-10f
#define C_MINDIST3 1e-10f
#define C_MINDIST4 1e-17f
#define C_MINEPATOL 1e-7f
#define C_FACE_TOL 0.996f
#define C_EDGE_TOL 0.0888f
#else
#define C_MINVAL 1e-15
#define C_MAXLIMIT DBL_MAX
#define C_MINDIST2 (1e-15 * 1e-15)
#define C_MINDIST3 (1e-15 * 1e-15)
#define C_MINDIST4 (1e-15 * 1e-15)
#define C_MINEPATOL 1e-15
#define C_FACE_TOL 0.996
#define C_EDGE_TOL 0.0888
#endif
#define C_MINVAL2 (C_MINVAL * C_MINVAL)
#define C_MAXVAL2 ((R)1e10 * (R)1e10)

// EPA sizes for ccd_iterations = CCD_ITER (MuJoCo's mjc_ccdSize).
#ifndef CCD_ITER
#define CCD_ITER 35
#endif
#ifndef CCD_TOL
#define CCD_TOL 1e-6
#endif
#define EPA_NV (5 + CCD_ITER)
#define EPA_NF (6 * CCD_ITER)
#define EPA_NE (24 + (CCD_ITER > 35 ? CCD_ITER - 35 : 0))
#define EPA_STACK 48
#ifndef NPOLYMAX
#define NPOLYMAX 16
#endif
#ifndef NDEGMAX
#define NDEGMAX 16
#endif

// Mesh data (MuJoCo's mjCCDObj mesh fields). Vertex, polygon and graph indices are mesh-local.
typedef struct {
    GD const float* vert;
    GD const int* graph;      // convex hull graph, or null (exhaustive support)
    GD const int* extrema;    // 27 hill-climbing seeds
    GD const int* pmadr;      // per vertex: start in pm
    GD const int* pmnum;      // per vertex: polygons using it
    GD const int* pm;         // polygon map
    GD const int* pvadr;      // per polygon: start in pv
    GD const int* pvnum;      // per polygon: vertex count
    GD const int* pv;         // polygon vertices
    GD const PN_T* pn;        // polygon normals (local)
    int nvert, npoly, hasgraph;
} MeshD;

typedef struct {
    MeshD m;
    R pos[3], mat[9];
    int vertindex, meshindex;
    R suppvert[12];
    int suppind[4];
    int nsupp;
} Obj;

typedef struct {
    R vert[3], vert1[3], vert2[3];
    int index1, index2;
} Vtx;

typedef struct {
    int verts;
    int adj[3];
    R v[3];
    R dist2;
    int index;
} Face;

typedef struct {
    Vtx verts[EPA_NV];
    int nverts;
    Face faces[EPA_NF];
    int nfaces;
    R center[3];
    int map[EPA_NF];
    int nmap;
    int hidx[EPA_NE], hedge[EPA_NE];
    int nedges;
    R w[3];
} Polytope;

typedef struct {
    R dist[4];
    R x1[12], x2[12];
    int nx;
    int separated;
    int gjk_iterations;
    int epa_status;
} CStat;

// ------------------------------------------------------------------ vector utils
FN void add3(TH R* r, TH const R* a, TH const R* b) { r[0] = a[0] + b[0]; r[1] = a[1] + b[1]; r[2] = a[2] + b[2]; }
FN void sub3(TH R* r, TH const R* a, TH const R* b) { r[0] = a[0] - b[0]; r[1] = a[1] - b[1]; r[2] = a[2] - b[2]; }
FN R dot3(TH const R* a, TH const R* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
FN R rsqrt0(R x) { return x > 0 ? RSQRT(x) : 0; }
FN R norm3(TH const R* a) { return rsqrt0(dot3(a, a)); }
FN void copy3(TH R* r, TH const R* a) { r[0] = a[0]; r[1] = a[1]; r[2] = a[2]; }
FN void scl3(TH R* r, TH const R* a, R s) { r[0] = s*a[0]; r[1] = s*a[1]; r[2] = s*a[2]; }
FN void addScl3(TH R* r, TH const R* a, TH const R* b, R s) { r[0] = a[0] + s*b[0]; r[1] = a[1] + s*b[1]; r[2] = a[2] + s*b[2]; }
FN void cross3(TH R* r, TH const R* a, TH const R* b) {
    r[0] = a[1]*b[2] - a[2]*b[1];
    r[1] = a[2]*b[0] - a[0]*b[2];
    r[2] = a[0]*b[1] - a[1]*b[0];
}
FN R det3(TH const R* a, TH const R* b, TH const R* c) {
    return a[0]*(b[1]*c[2] - b[2]*c[1]) + a[1]*(b[2]*c[0] - b[0]*c[2]) + a[2]*(b[0]*c[1] - b[1]*c[0]);
}
// mju_normalize3
FN R normalize3(TH R* a) {
    R n = rsqrt0(dot3(a, a));
    if (n < C_MINVAL) { a[0] = 1; a[1] = 0; a[2] = 0; }
    else { R s = 1 / n; a[0] *= s; a[1] *= s; a[2] *= s; }
    return n;
}
FN void mulMatVec3(TH R* r, TH const R* m, TH const R* v) {
    r[0] = m[0]*v[0] + m[1]*v[1] + m[2]*v[2];
    r[1] = m[3]*v[0] + m[4]*v[1] + m[5]*v[2];
    r[2] = m[6]*v[0] + m[7]*v[1] + m[8]*v[2];
}
FN void mulMatTVec3(TH R* r, TH const R* m, TH const R* v) {
    r[0] = m[0]*v[0] + m[3]*v[1] + m[6]*v[2];
    r[1] = m[1]*v[0] + m[4]*v[1] + m[7]*v[2];
    r[2] = m[2]*v[0] + m[5]*v[1] + m[8]*v[2];
}
FN R dot3f(TH const R* a, GD const float* b) { return a[0]*(R)b[0] + a[1]*(R)b[1] + a[2]*(R)b[2]; }
FN void globalcoord(TH R* r, TH const R* mat, TH const R* pos, R l1, R l2, R l3) {
    r[0] = mat[0]*l1 + mat[1]*l2 + mat[2]*l3;
    r[1] = mat[3]*l1 + mat[4]*l2 + mat[5]*l3;
    r[2] = mat[6]*l1 + mat[7]*l2 + mat[8]*l3;
    if (pos) { r[0] += pos[0]; r[1] += pos[1]; r[2] += pos[2]; }
}

// ------------------------------------------------------------------ mesh support
FN void meshSupport(TH R* res, TH Obj* o, TH const R* dir) {
    R ld[3];
    mulMatTVec3(ld, o->mat, dir);
    GD const float* V = o->m.vert;
    int imax;
    if (o->m.hasgraph && o->m.nvert >= 10) {
        GD const int* G = o->m.graph;
        int numvert = G[0];
        GD const int* edgeadr = G + 2;
        GD const int* gid = G + 2 + numvert;
        GD const int* edges = G + 2 + 2 * numvert;
        int cx = (ld[0] > (R)0.4) - (ld[0] < (R)-0.4) + 1;
        int cy = (ld[1] > (R)0.4) - (ld[1] < (R)-0.4) + 1;
        int cz = (ld[2] > (R)0.4) - (ld[2] < (R)-0.4) + 1;
        int grid = o->m.extrema[cx*9 + cy*3 + cz];
        if (o->meshindex >= 0) {
            R cd = dot3f(ld, V + 3*gid[o->meshindex]);
            R sd = dot3f(ld, V + 3*gid[grid]);
            imax = (sd > cd) ? grid : o->meshindex;
        } else {
            imax = grid;
        }
        R mx = dot3f(ld, V + 3*gid[imax]);
        int prev = -1;
        while (imax != prev) {
            prev = imax;
            int sub;
            for (int i = edgeadr[imax]; (sub = edges[i]) >= 0; i++) {
                R vd = dot3f(ld, V + 3*gid[sub]);
                if (vd > mx) { mx = vd; imax = sub; }
            }
        }
        o->meshindex = imax;
        imax = gid[imax];
    } else {
        R mx = -FLT_MAX;
        imax = 0;
        if (o->vertindex >= 0) { imax = o->vertindex; mx = dot3f(ld, V + 3*imax); }
        for (int i = 0; i < o->m.nvert; i++) {
            R vd = dot3f(ld, V + 3*i);
            if (vd > mx) { mx = vd; imax = i; }
        }
    }
    o->vertindex = imax;
    globalcoord(res, o->mat, o->pos, (R)V[3*imax], (R)V[3*imax+1], (R)V[3*imax+2]);
}

FN void support(TH Vtx* v, TH Obj* o1, TH Obj* o2, TH const R* dir, TH const R* dneg) {
    meshSupport(v->vert1, o1, dir);
    meshSupport(v->vert2, o2, dneg);
    sub3(v->vert, v->vert1, v->vert2);
    v->index1 = o1->vertindex;
    v->index2 = o2->vertindex;
}
FN void gjkSupport(TH Vtx* v, TH Obj* o1, TH Obj* o2, TH const R* xk, R xn) {
    R dneg[3], dir[3];
    scl3(dneg, xk, 1 / xn);
    scl3(dir, dneg, -1);
    support(v, o1, o2, dir, dneg);
}

// ------------------------------------------------------------------ GJK
FN void lincomb(TH R* r, TH const R* c, int n, TH const R* v1, TH const R* v2, TH const R* v3, TH const R* v4) {
    if (n == 1) { r[0] = c[0]*v1[0]; r[1] = c[0]*v1[1]; r[2] = c[0]*v1[2]; }
    else if (n == 2) { for (int k = 0; k < 3; k++) r[k] = c[0]*v1[k] + c[1]*v2[k]; }
    else if (n == 3) { for (int k = 0; k < 3; k++) r[k] = c[0]*v1[k] + c[1]*v2[k] + c[2]*v3[k]; }
    else if (n == 4) { for (int k = 0; k < 3; k++) r[k] = c[0]*v1[k] + c[1]*v2[k] + c[2]*v3[k] + c[3]*v4[k]; }
    else { r[0] = r[1] = r[2] = 0; }
}
FN int projectOriginPlane(TH R* res, TH const R* v1, TH const R* v2, TH const R* v3) {
    R d21[3], d31[3], d32[3], n[3], nv, nn;
    sub3(d21, v2, v1); sub3(d31, v3, v1); sub3(d32, v3, v2);
    cross3(n, d32, d21); nv = dot3(n, v2); nn = dot3(n, n);
    if (nn == 0) return 1;
    if (nv != 0 && nn > C_MINVAL) { scl3(res, n, nv / nn); return 0; }
    cross3(n, d21, d31); nv = dot3(n, v1); nn = dot3(n, n);
    if (nn == 0) return 1;
    if (nv != 0 && nn > C_MINVAL) { scl3(res, n, nv / nn); return 0; }
    cross3(n, d31, d32); nv = dot3(n, v3); nn = dot3(n, n);
    scl3(res, n, nv / nn);
    return 0;
}
FN void projectOriginLine(TH R* res, TH const R* v1, TH const R* v2) {
    R d[3]; sub3(d, v2, v1);
    R s = -(dot3(v2, d) / dot3(d, d));
    res[0] = v2[0] + s*d[0]; res[1] = v2[1] + s*d[1]; res[2] = v2[2] + s*d[2];
}
FN int sameSign2(R a, R b) {
    if (a > 0 && b > 0) return 1;
    if (a < 0 && b < 0) return -1;
    return 0;
}
FN void S1D(TH R* lam, TH const R* s1, TH const R* s2) {
    R po[3]; projectOriginLine(po, s1, s2);
    R mu = s1[0] - s2[0], mumax = mu; int idx = 0;
    mu = s1[1] - s2[1]; if (RABS(mu) >= RABS(mumax)) { mumax = mu; idx = 1; }
    mu = s1[2] - s2[2]; if (RABS(mu) >= RABS(mumax)) { mumax = mu; idx = 2; }
    R C1 = po[idx] - s2[idx], C2 = s1[idx] - po[idx];
    int same = sameSign2(mumax, C1) && sameSign2(mumax, C2);
    lam[0] = same ? C1 / mumax : 0;
    lam[1] = same ? C2 / mumax : 1;
}
FN void S2D(TH R* lam, TH const R* s1, TH const R* s2, TH const R* s3) {
    R po[3];
    if (projectOriginPlane(po, s1, s2, s3)) { S1D(lam, s1, s2); lam[2] = 0; return; }
    R M14 = s2[1]*s3[2] - s2[2]*s3[1] - s1[1]*s3[2] + s1[2]*s3[1] + s1[1]*s2[2] - s1[2]*s2[1];
    R M24 = s2[0]*s3[2] - s2[2]*s3[0] - s1[0]*s3[2] + s1[2]*s3[0] + s1[0]*s2[2] - s1[2]*s2[0];
    R M34 = s2[0]*s3[1] - s2[1]*s3[0] - s1[0]*s3[1] + s1[1]*s3[0] + s1[0]*s2[1] - s1[1]*s2[0];
    R Mmax; int x, y;
    R mu1 = RABS(M14), mu2 = RABS(M24), mu3 = RABS(M34);
    if (mu1 >= mu2 && mu1 >= mu3) { Mmax = M14; x = 1; y = 2; }
    else if (mu2 >= mu3) { Mmax = M24; x = 0; y = 2; }
    else { Mmax = M34; x = 0; y = 1; }
    R a0 = s1[x], a1 = s1[y], b0 = s2[x], b1 = s2[y], c0 = s3[x], c1 = s3[y], p0 = po[x], p1 = po[y];
    R C31 = p0*b1 + p1*c0 + b0*c1 - p0*c1 - p1*b0 - c0*b1;
    R C32 = p0*c1 + p1*a0 + c0*a1 - p0*a1 - p1*c0 - a0*c1;
    R C33 = p0*a1 + p1*b0 + a0*b1 - p0*b1 - p1*a0 - b0*a1;
    int c1s = sameSign2(Mmax, C31), c2s = sameSign2(Mmax, C32), c3s = sameSign2(Mmax, C33);
    if (c1s && c2s && c3s) { lam[0] = C31 / Mmax; lam[1] = C32 / Mmax; lam[2] = C33 / Mmax; return; }
    R dmin = C_MAXLIMIT;
    if (!c1s) {
        R l[2], xx[3]; S1D(l, s2, s3); lincomb(xx, l, 2, s2, s3, s3, s3);
        R d = dot3(xx, xx); lam[0] = 0; lam[1] = l[0]; lam[2] = l[1]; dmin = d;
    }
    if (!c2s) {
        R l[2], xx[3]; S1D(l, s1, s3); lincomb(xx, l, 2, s1, s3, s3, s3);
        R d = dot3(xx, xx); if (d < dmin) { lam[0] = l[0]; lam[1] = 0; lam[2] = l[1]; dmin = d; }
    }
    if (!c3s) {
        R l[2], xx[3]; S1D(l, s1, s2); lincomb(xx, l, 2, s1, s2, s2, s2);
        R d = dot3(xx, xx); if (d < dmin) { lam[0] = l[0]; lam[1] = l[1]; lam[2] = 0; }
    }
}
FN void S3D(TH R* lam, TH const R* s1, TH const R* s2, TH const R* s3, TH const R* s4) {
    R C41 = -det3(s2, s3, s4), C42 = det3(s1, s3, s4), C43 = -det3(s1, s2, s4), C44 = det3(s1, s2, s3);
    R md = C41 + C42 + C43 + C44;
    int c1 = sameSign2(md, C41), c2 = sameSign2(md, C42), c3 = sameSign2(md, C43), c4 = sameSign2(md, C44);
    if (c1 && c2 && c3 && c4) { lam[0] = C41/md; lam[1] = C42/md; lam[2] = C43/md; lam[3] = C44/md; return; }
    R dmin = C_MAXLIMIT;
    if (!c1) {
        R l[3], xx[3]; S2D(l, s2, s3, s4); lincomb(xx, l, 3, s2, s3, s4, s4);
        R d = dot3(xx, xx); lam[0] = 0; lam[1] = l[0]; lam[2] = l[1]; lam[3] = l[2]; dmin = d;
    }
    if (!c2) {
        R l[3], xx[3]; S2D(l, s1, s3, s4); lincomb(xx, l, 3, s1, s3, s4, s4);
        R d = dot3(xx, xx); if (d < dmin) { lam[0] = l[0]; lam[1] = 0; lam[2] = l[1]; lam[3] = l[2]; dmin = d; }
    }
    if (!c3) {
        R l[3], xx[3]; S2D(l, s1, s2, s4); lincomb(xx, l, 3, s1, s2, s4, s4);
        R d = dot3(xx, xx); if (d < dmin) { lam[0] = l[0]; lam[1] = l[1]; lam[2] = 0; lam[3] = l[2]; dmin = d; }
    }
    if (!c4) {
        R l[3], xx[3]; S2D(l, s1, s2, s3); lincomb(xx, l, 3, s1, s2, s3, s3);
        R d = dot3(xx, xx); if (d < dmin) { lam[0] = l[0]; lam[1] = l[1]; lam[2] = l[2]; lam[3] = 0; }
    }
}
FN void subdistance(TH R* lam, int n, TH const R* s) {
    lam[0] = lam[1] = lam[2] = lam[3] = 0;
    if (n == 4) S3D(lam, s, s + 3, s + 6, s + 9);
    else if (n == 3) S2D(lam, s, s + 3, s + 6);
    else if (n == 2) S1D(lam, s, s + 3);
    else lam[0] = 1;
}
FN R signedDistance(TH R* nrm, TH const Vtx* a, TH const Vtx* b, TH const Vtx* c) {
    R d1[3], d2[3];
    sub3(d1, c->vert, a->vert); sub3(d2, b->vert, a->vert);
    cross3(nrm, d1, d2);
    R n2 = dot3(nrm, nrm);
    if (n2 > C_MINVAL2 && n2 < C_MAXVAL2) { scl3(nrm, nrm, 1 / RSQRT(n2)); return dot3(nrm, a->vert); }
    return C_MAXLIMIT;
}
// 1 contact, 0 none, -1 inconclusive
FN int gjkIntersect(TH CStat* st, TH Obj* o1, TH Obj* o2) {
    Vtx sx[4];
    for (int i = 0; i < 4; i++) {
        copy3(sx[i].vert1, o1->suppvert + 3*i); copy3(sx[i].vert2, o2->suppvert + 3*i);
        sub3(sx[i].vert, sx[i].vert1, sx[i].vert2);
        sx[i].index1 = o1->suppind[i]; sx[i].index2 = o2->suppind[i];
    }
    int s[4] = {0, 1, 2, 3};
    int k = st->gjk_iterations;
    for (; k < CCD_ITER; k++) {
        R dist[4], nr[12];
        dist[0] = signedDistance(nr + 0, &sx[s[2]], &sx[s[1]], &sx[s[3]]);
        dist[1] = signedDistance(nr + 3, &sx[s[0]], &sx[s[2]], &sx[s[3]]);
        dist[2] = signedDistance(nr + 6, &sx[s[1]], &sx[s[0]], &sx[s[3]]);
        dist[3] = signedDistance(nr + 9, &sx[s[0]], &sx[s[1]], &sx[s[2]]);
        if (!dist[3] || !dist[2] || !dist[1] || !dist[0]) { st->gjk_iterations = k; return -1; }
        int i = (dist[0] < dist[1]) ? 0 : 1;
        int j = (dist[2] < dist[3]) ? 2 : 3;
        int idx = (dist[i] < dist[j]) ? i : j;
        if (dist[idx] > 0) {
            o1->nsupp = 4; o2->nsupp = 4;
            for (int m = 0; m < 4; m++) {
                copy3(o1->suppvert + 3*m, sx[s[m]].vert1); copy3(o2->suppvert + 3*m, sx[s[m]].vert2);
                o1->suppind[m] = sx[s[m]].index1; o2->suppind[m] = sx[s[m]].index2;
            }
            st->gjk_iterations = k;
            return 1;
        }
        R dneg[3]; scl3(dneg, nr + 3*idx, -1);
        support(&sx[s[idx]], o1, o2, nr + 3*idx, dneg);
        if (dot3(nr + 3*idx, sx[s[idx]].vert) < 0) {
            o1->nsupp = 0; o2->nsupp = 0; st->gjk_iterations = k; return 0;
        }
        i = (idx + 1) & 3; j = (idx + 2) & 3;
        int sw = s[i]; s[i] = s[j]; s[j] = sw;
    }
    st->gjk_iterations = k;
    return -1;
}
// GJK for contact only (dist_cutoff = 0, discrete geoms).
FN void gjk(TH CStat* st, TH Obj* o1, TH Obj* o2) {
    int backup = 1;
    R sp[12];
    TH R* sp1 = o1->suppvert;
    TH R* sp2 = o2->suppvert;
    TH int* i1 = o1->suppind;
    TH int* i2 = o2->suppind;
    int n = 0, k = 0;
    TH R* x1 = st->x1;
    TH R* x2 = st->x2;
    R xk[3], lam[4] = {0, 0, 0, 0};
    st->separated = 0;
    o1->nsupp = 0; o2->nsupp = 0;
    R eps = 0;                  // both discrete
    R min_norm = C_MINVAL;
    sub3(xk, x1, x2);
    R xn = norm3(xk), xnp = 0;
    for (; k < CCD_ITER; k++) {
        if (xn < min_norm || RABS(xnp - xn) < C_MINVAL) break;
        Vtx v;
        gjkSupport(&v, o1, o2, xk, xn);
        TH R* sk = sp + 3*n;
        copy3(sk, v.vert); copy3(sp1 + 3*n, v.vert1); copy3(sp2 + 3*n, v.vert2);
        i1[n] = v.index1; i2[n] = v.index2;
        R diff[3] = {xk[0] - sk[0], xk[1] - sk[1], xk[2] - sk[2]};
        if (dot3(xk, diff) < eps) break;
        R lower = dot3(xk, sk);
        if (lower > 0) {
            st->separated = 1; st->gjk_iterations = k; st->nx = 0; st->dist[0] = C_MAXLIMIT; return;
        }
        if (n == 3 && backup) {
            st->gjk_iterations = k;
            int ret = gjkIntersect(st, o1, o2);
            if (ret != -1) {
                st->nx = 0; st->separated = ret == 0; st->dist[0] = ret > 0 ? 0 : C_MAXLIMIT; return;
            }
            k = st->gjk_iterations;
            backup = 0;
        }
        subdistance(lam, n + 1, sp);
        n = 0;
        for (int i = 0; i < 4; i++) {
            if (!lam[i]) continue;
            if (n != i) {
                copy3(sp + 3*n, sp + 3*i); copy3(sp1 + 3*n, sp1 + 3*i); copy3(sp2 + 3*n, sp2 + 3*i);
                i1[n] = i1[i]; i2[n] = i2[i];
            }
            lam[n++] = lam[i];
        }
        if (n < 1) { st->gjk_iterations = k; st->nx = 0; st->dist[0] = C_MAXLIMIT; st->separated = 1; return; }
        lincomb(xk, lam, n, sp, sp + 3, sp + 6, sp + 9);
        xnp = xn;
        xn = norm3(xk);
        if (n == 4) break;
    }
    if (n > 0) {
        lincomb(x1, lam, n, sp1, sp1 + 3, sp1 + 6, sp1 + 9);
        lincomb(x2, lam, n, sp2, sp2 + 3, sp2 + 6, sp2 + 9);
    }
    Vtx tmp;
    gjkSupport(&tmp, o1, o2, xk, xn);
    if (dot3(xk, tmp.vert) > 0) st->separated = 1;
    st->nx = 1;
    st->gjk_iterations = k;
    o1->nsupp = n; o2->nsupp = n;
    st->dist[0] = (n == 4 && !st->separated) ? 0 : xn;
}

// ------------------------------------------------------------------ EPA
#define VX(f) ((f) & 0x3FF)
#define VY(f) (((f) >> 10) & 0x3FF)
#define VZ(f) (((f) >> 20) & 0x3FF)

FN int epaSupport(TH Polytope* pt, TH Obj* o1, TH Obj* o2, TH const R* d, R dn) {
    R dir[3] = {1, 0, 0}, dneg[3] = {-1, 0, 0};
    if (dn > C_MINVAL) { dir[0] = d[0] / dn; dir[1] = d[1] / dn; dir[2] = d[2] / dn; scl3(dneg, dir, -1); }
    int n = pt->nverts++;
    support(&pt->verts[n], o1, o2, dir, dneg);
    return n;
}
FN int insertVertex(TH Polytope* pt, TH const Obj* o1, TH const Obj* o2, int i) {
    int n = pt->nverts++;
    TH Vtx* v = &pt->verts[n];
    copy3(v->vert1, o1->suppvert + 3*i); copy3(v->vert2, o2->suppvert + 3*i);
    sub3(v->vert, v->vert1, v->vert2);
    v->index1 = o1->suppind[i]; v->index2 = o2->suppind[i];
    return n;
}
FN R attachFace(TH Polytope* pt, int v1, int v2, int v3, int a1, int a2, int a3) {
    TH Face* f = &pt->faces[pt->nfaces++];
    f->verts = v1 + (v2 << 10) + (v3 << 20);
    f->adj[0] = a1; f->adj[1] = a2; f->adj[2] = a3;
    if (projectOriginPlane(f->v, pt->verts[v3].vert, pt->verts[v2].vert, pt->verts[v1].vert)) return 0;
    R out[3]; sub3(out, pt->verts[v1].vert, pt->center);
    if (dot3(f->v, out) < 0) scl3(f->v, f->v, -1);
    f->dist2 = dot3(f->v, f->v);
    f->index = -1;
    return f->dist2;
}
FN void replaceSimplex3(TH Polytope* pt, TH Obj* o1, TH Obj* o2, int v1, int v2, int v3) {
    int v[3] = {v1, v2, v3};
    o1->nsupp = 3; o2->nsupp = 3;
    for (int i = 0; i < 3; i++) {
        copy3(o1->suppvert + 3*i, pt->verts[v[i]].vert1); copy3(o2->suppvert + 3*i, pt->verts[v[i]].vert2);
        o1->suppind[i] = pt->verts[v[i]].index1; o2->suppind[i] = pt->verts[v[i]].index2;
    }
    pt->nfaces = 0; pt->nverts = 0; pt->nmap = 0;
}
FN int sameSide(TH const R* p0, TH const R* p1, TH const R* p2, TH const R* p3) {
    R d1[3], d2[3], d3[3], d4[3], n[3];
    sub3(d1, p1, p0); sub3(d2, p2, p0); cross3(n, d1, d2);
    sub3(d3, p3, p0); R a = dot3(n, d3);
    scl3(d4, p0, -1); R b = dot3(n, d4);
    if (a > 0 && b > 0) return 1;
    if (a < 0 && b < 0) return 1;
    return 0;
}
FN int testTetra(TH const R* p0, TH const R* p1, TH const R* p2, TH const R* p3) {
    return sameSide(p0, p1, p2, p3) && sameSide(p1, p2, p3, p0) && sameSide(p2, p3, p0, p1) && sameSide(p3, p0, p1, p2);
}
FN void rotmat(TH R* Rm, TH const R* axis) {
    R n = norm3(axis);
    R u1 = axis[0] / n, u2 = axis[1] / n, u3 = axis[2] / n;
    const R sn = (R)0.86602540378, cs = (R)-0.5;
    Rm[0] = cs + u1*u1*(1 - cs); Rm[1] = u1*u2*(1 - cs) - u3*sn; Rm[2] = u1*u3*(1 - cs) + u2*sn;
    Rm[3] = u2*u1*(1 - cs) + u3*sn; Rm[4] = cs + u2*u2*(1 - cs); Rm[5] = u2*u3*(1 - cs) - u1*sn;
    Rm[6] = u1*u3*(1 - cs) - u2*sn; Rm[7] = u2*u3*(1 - cs) + u1*sn; Rm[8] = cs + u3*u3*(1 - cs);
}
FN int rayTriangle(TH const R* v1, TH const R* v2, TH const R* v3, TH const R* v4, TH const R* v5) {
    R d12[3], d13[3], d14[3], d15[3];
    sub3(d12, v2, v1); sub3(d13, v3, v1); sub3(d14, v4, v1); sub3(d15, v5, v1);
    R a = det3(d13, d14, d12), b = det3(d14, d15, d12), c = det3(d15, d13, d12);
    if (a >= 0 && b >= 0 && c >= 0) return 1;
    if (a <= 0 && b <= 0 && c <= 0) return -1;
    return 0;
}
FN void triAffineCoord(TH R* lam, TH const R* v1, TH const R* v2, TH const R* v3, TH const R* p) {
    R M14 = v2[1]*v3[2] - v2[2]*v3[1] - v1[1]*v3[2] + v1[2]*v3[1] + v1[1]*v2[2] - v1[2]*v2[1];
    R M24 = v2[0]*v3[2] - v2[2]*v3[0] - v1[0]*v3[2] + v1[2]*v3[0] + v1[0]*v2[2] - v1[2]*v2[0];
    R M34 = v2[0]*v3[1] - v2[1]*v3[0] - v1[0]*v3[1] + v1[1]*v3[0] + v1[0]*v2[1] - v1[1]*v2[0];
    R Mmax; int x, y;
    R mu1 = RABS(M14), mu2 = RABS(M24), mu3 = RABS(M34);
    if (mu1 >= mu2 && mu1 >= mu3) { Mmax = M14; x = 1; y = 2; }
    else if (mu2 >= mu3) { Mmax = M24; x = 0; y = 2; }
    else { Mmax = M34; x = 0; y = 1; }
    R C31 = p[x]*v2[y] + p[y]*v3[x] + v2[x]*v3[y] - p[x]*v3[y] - p[y]*v2[x] - v3[x]*v2[y];
    R C32 = p[x]*v3[y] + p[y]*v1[x] + v3[x]*v1[y] - p[x]*v1[y] - p[y]*v3[x] - v1[x]*v3[y];
    R C33 = p[x]*v1[y] + p[y]*v2[x] + v1[x]*v2[y] - p[x]*v2[y] - p[y]*v1[x] - v2[x]*v1[y];
    lam[0] = C31 / Mmax; lam[1] = C32 / Mmax; lam[2] = C33 / Mmax;
}
FN int triPointIntersect(TH const R* v1, TH const R* v2, TH const R* v3, TH const R* p) {
    R lam[3]; triAffineCoord(lam, v1, v2, v3, p);
    if (lam[0] < 0 || lam[1] < 0 || lam[2] < 0) return 0;
    R pr[3], d[3];
    for (int k = 0; k < 3; k++) pr[k] = v1[k]*lam[0] + v2[k]*lam[1] + v3[k]*lam[2];
    sub3(d, pr, p);
    return norm3(d) < C_MINVAL;
}
FN void mapAll(TH Polytope* pt, int n) {
    for (int i = 0; i < n; i++) { pt->map[i] = i; pt->faces[i].index = i; }
    pt->nmap = n;
}
FN int polytope3(TH Polytope* pt, TH CStat* st, TH Obj* o1, TH Obj* o2) {
    int v1i = insertVertex(pt, o1, o2, 0), v2i = insertVertex(pt, o1, o2, 1), v3i = insertVertex(pt, o1, o2, 2);
    R v1[3], v2[3], v3[3];
    copy3(v1, pt->verts[v1i].vert); copy3(v2, pt->verts[v2i].vert); copy3(v3, pt->verts[v3i].vert);
    add3(pt->center, v1, v2); add3(pt->center, pt->center, v3); scl3(pt->center, pt->center, (R)1.0 / (R)3.0);
    R d1[3], d2[3], n[3], nn[3];
    sub3(d1, v2, v1); sub3(d2, v3, v1); cross3(n, d1, d2);
    R nnorm = norm3(n);
    if (nnorm < C_MINVAL) return 4;          // P3_BAD_NORMAL
    scl3(nn, n, -1);
    int v5i = epaSupport(pt, o1, o2, nn, nnorm);
    int v4i = epaSupport(pt, o1, o2, n, nnorm);
    R v4[3], v5[3]; copy3(v4, pt->verts[v4i].vert); copy3(v5, pt->verts[v5i].vert);
    if (triPointIntersect(v1, v2, v3, v4)) return 5;
    if (triPointIntersect(v1, v2, v3, v5)) return 6;
    R d4[3], d5[3]; sub3(d4, v4, v1); sub3(d5, v5, v1);
    if (dot3(n, d4) < C_MINEPATOL*nnorm || dot3(nn, d5) < C_MINEPATOL*nnorm) return 8;
    if (st->dist[0] > 10*C_MINVAL && !testTetra(v1, v2, v3, v4) && !testTetra(v1, v2, v3, v5)) return 7;
    if (attachFace(pt, v4i, v1i, v2i, 1, 3, 2) < C_MINDIST3) return 8;
    if (attachFace(pt, v4i, v3i, v1i, 2, 4, 0) < C_MINDIST3) return 8;
    if (attachFace(pt, v4i, v2i, v3i, 0, 5, 1) < C_MINDIST3) return 8;
    if (attachFace(pt, v5i, v2i, v1i, 5, 0, 4) < C_MINDIST3) return 8;
    if (attachFace(pt, v5i, v1i, v3i, 3, 1, 5) < C_MINDIST3) return 8;
    if (attachFace(pt, v5i, v3i, v2i, 4, 2, 3) < C_MINDIST3) return 8;
    mapAll(pt, 6);
    return 0;
}
FN int polytope2(TH Polytope* pt, TH CStat* st, TH Obj* o1, TH Obj* o2) {
    int v1i = insertVertex(pt, o1, o2, 0), v2i = insertVertex(pt, o1, o2, 1);
    R v1[3], v2[3]; copy3(v1, pt->verts[v1i].vert); copy3(v2, pt->verts[v2i].vert);
    add3(pt->center, v1, v2); scl3(pt->center, pt->center, (R)0.5);
    R diff[3]; sub3(diff, v2, v1);
    R value = C_MAXLIMIT; int index = 0;
    for (int i = 0; i < 3; i++) if (RABS(diff[i]) < value) { value = RABS(diff[i]); index = i; }
    R e[3] = {0, 0, 0}; e[index] = 1;
    R d1[3], d2[3], d3[3], Rm[9];
    cross3(d1, e, diff);
    rotmat(Rm, diff);
    mulMatVec3(d2, Rm, d1);
    mulMatVec3(d3, Rm, d2);
    int v3i = epaSupport(pt, o1, o2, d1, norm3(d1));
    int v4i = epaSupport(pt, o1, o2, d2, norm3(d2));
    int v5i = epaSupport(pt, o1, o2, d3, norm3(d3));
    if (attachFace(pt, v1i, v3i, v4i, 1, 3, 2) < C_MINDIST2) { replaceSimplex3(pt, o1, o2, v1i, v3i, v4i); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v1i, v5i, v3i, 2, 4, 0) < C_MINDIST2) { replaceSimplex3(pt, o1, o2, v1i, v5i, v3i); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v1i, v4i, v5i, 0, 5, 1) < C_MINDIST2) { replaceSimplex3(pt, o1, o2, v1i, v4i, v5i); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v2i, v4i, v3i, 5, 0, 4) < C_MINDIST2) { replaceSimplex3(pt, o1, o2, v2i, v4i, v3i); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v2i, v3i, v5i, 3, 1, 5) < C_MINDIST2) { replaceSimplex3(pt, o1, o2, v2i, v3i, v5i); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v2i, v5i, v4i, 4, 2, 3) < C_MINDIST2) { replaceSimplex3(pt, o1, o2, v2i, v5i, v4i); return polytope3(pt, st, o1, o2); }
    if (!rayTriangle(v1, v2, pt->verts[v3i].vert, pt->verts[v4i].vert, pt->verts[v5i].vert)) return 2;
    mapAll(pt, 6);
    return 0;
}
FN int polytope4(TH Polytope* pt, TH CStat* st, TH Obj* o1, TH Obj* o2) {
    int v1 = insertVertex(pt, o1, o2, 0), v2 = insertVertex(pt, o1, o2, 1);
    int v3 = insertVertex(pt, o1, o2, 2), v4 = insertVertex(pt, o1, o2, 3);
    add3(pt->center, pt->verts[v1].vert, pt->verts[v2].vert);
    add3(pt->center, pt->center, pt->verts[v3].vert);
    add3(pt->center, pt->center, pt->verts[v4].vert);
    scl3(pt->center, pt->center, (R)0.25);
    if (attachFace(pt, v1, v2, v3, 1, 3, 2) < C_MINDIST4) { replaceSimplex3(pt, o1, o2, v1, v2, v3); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v1, v4, v2, 2, 3, 0) < C_MINDIST4) { replaceSimplex3(pt, o1, o2, v1, v4, v2); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v1, v3, v4, 0, 3, 1) < C_MINDIST4) { replaceSimplex3(pt, o1, o2, v1, v3, v4); return polytope3(pt, st, o1, o2); }
    if (attachFace(pt, v4, v3, v2, 2, 0, 1) < C_MINDIST4) { replaceSimplex3(pt, o1, o2, v4, v3, v2); return polytope3(pt, st, o1, o2); }
    if (!testTetra(pt->verts[v1].vert, pt->verts[v2].vert, pt->verts[v3].vert, pt->verts[v4].vert)) return 9;
    mapAll(pt, 4);
    return 0;
}
FN void deleteFace(TH Polytope* pt, int f) {
    int idx = pt->faces[f].index;
    if (idx >= 0) {
        pt->map[idx] = pt->map[--pt->nmap];
        pt->faces[pt->map[idx]].index = idx;
    }
    pt->faces[f].index = -2;
}
FN int addEdge(TH Polytope* pt, int index, int edge) {
    int i = pt->nedges++;
    if (i < EPA_NE) { pt->hedge[i] = edge; pt->hidx[i] = index; return 1; }
    return 0;
}
FN int getEdge(TH const Face* f, int vtx) {
    if (VX(f->verts) == vtx) return 0;
    if (VY(f->verts) == vtx) return 1;
    return 2;
}
FN int vertOf(int packed, int i) { return i == 0 ? VX(packed) : (i == 1 ? VY(packed) : VZ(packed)); }

// MuJoCo horizon / horizonRec without recursion. A frame visits edges k = k0.. of its face in the
// order the recursive code does; a child's result is applied when the child returns.
typedef struct { int face, e, k, kend, packed, ret, cadj, cedge; } HFrame;
FN int horizon(TH Polytope* pt, int face) {
    HFrame stk[EPA_STACK];
    deleteFace(pt, face);
    int sp = 0;
    stk[0].face = face; stk[0].e = 0; stk[0].k = 0; stk[0].kend = 3; stk[0].packed = pt->faces[face].verts;
    stk[0].ret = 0; stk[0].cadj = -1;
    int childres = 0, havechild = 0;
    while (sp >= 0) {
        TH HFrame* fr = &stk[sp];
        if (havechild) {
            havechild = 0;
            int r = childres;
            if (r < 0 || (!r && !addEdge(pt, fr->cadj, fr->cedge))) fr->ret = -1;
            fr->k++;
        }
        if (fr->k >= fr->kend) {
            childres = fr->ret;
            sp--;
            havechild = sp >= 0;
            continue;
        }
        int i = (fr->e + fr->k) % 3;
        int adj = pt->faces[fr->face].adj[i];
        if (pt->faces[adj].index > -2) {
            int aedge = getEdge(&pt->faces[adj], vertOf(fr->packed, (i + 1) % 3));
            fr->cadj = adj; fr->cedge = aedge;
            // child: horizonRec(adj, aedge)
            TH Face* af = &pt->faces[adj];
            if (dot3(af->v, pt->w) - af->dist2 > C_MINVAL) {
                if (sp + 1 >= EPA_STACK) return -1;
                int packed = af->verts;
                deleteFace(pt, adj);
                sp++;
                stk[sp].face = adj; stk[sp].e = aedge; stk[sp].k = 1; stk[sp].kend = 3;
                stk[sp].packed = packed; stk[sp].ret = 1; stk[sp].cadj = -1;
            } else {
                childres = 0; havechild = 1;     // not visible: result 0, no frame
            }
        } else {
            fr->k++;
        }
    }
    return childres;
}
FN R epaWitness(TH const Polytope* pt, TH const Face* f, TH R* x1, TH R* x2) {
    R lam[3];
    TH const Vtx* a = &pt->verts[VX(f->verts)];
    TH const Vtx* b = &pt->verts[VY(f->verts)];
    TH const Vtx* c = &pt->verts[VZ(f->verts)];
    triAffineCoord(lam, a->vert, b->vert, c->vert, f->v);
    lincomb(x1, lam, 3, a->vert1, b->vert1, c->vert1, c->vert1);
    lincomb(x2, lam, 3, a->vert2, b->vert2, c->vert2, c->vert2);
    return -rsqrt0(f->dist2);
}
// Returns the face index, or -1.
FN int epa(TH CStat* st, TH Polytope* pt, TH Obj* o1, TH Obj* o2) {
    R upper = C_MAXLIMIT, upper2 = C_MAXLIMIT, lower2;
    int face = -1, pface = -1;
    R tol = C_MINEPATOL;   // both discrete
    int k;
    for (k = 0; k < CCD_ITER; k++) {
        pface = face;
        lower2 = C_MAXLIMIT;
        for (int i = 0; i < pt->nmap; i++) {
            if (pt->faces[pt->map[i]].dist2 < lower2) { face = pt->map[i]; lower2 = pt->faces[face].dist2; }
        }
        if (lower2 > upper2 || face < 0) { face = pface; break; }
        if (lower2 <= 0) break;
        R lower = RSQRT(lower2);
        if (pt->nverts >= EPA_NV) break;
        int wi = epaSupport(pt, o1, o2, pt->faces[face].v, lower);
        TH const Vtx* w = &pt->verts[wi];
        R upk = dot3(pt->faces[face].v, w->vert) / lower;
        if (upk < upper) { upper = upk; upper2 = upper * upper; }
        if (upper - lower < tol) {
            if (k == 0 && upper < lower - (R)1e-10) { face = -1; st->epa_status = -1; }
            break;
        }
        {
            int i = 0, nv = pt->nverts - 1;
            for (; i < nv; i++) if (w->index1 == pt->verts[i].index1 && w->index2 == pt->verts[i].index2) break;
            if (i != nv) break;
        }
        copy3(pt->w, w->vert);
        pt->nedges = 0;
        if (horizon(pt, face) < 0) { face = -1; break; }
        if (pt->nedges < 3) { face = -1; break; }
        int nfaces = pt->nfaces, nedges = pt->nedges;
        if (nedges > EPA_NF - pt->nfaces) break;
        int hi = pt->hidx[0], he = pt->hedge[0];
        int hv = pt->faces[hi].verts;
        int v1 = vertOf(hv, he), v2 = vertOf(hv, (he + 1) % 3);
        pt->faces[hi].adj[he] = nfaces;
        R d2 = attachFace(pt, wi, v2, v1, nfaces + nedges - 1, hi, nfaces + 1);
        if (d2 == 0) { face = -1; break; }
        if (d2 >= lower2 && d2 <= upper2) { int i = pt->nmap++; pt->map[i] = pt->nfaces - 1; pt->faces[pt->nfaces - 1].index = i; }
        for (int i = 1; i < nedges; i++) {
            int cur = nfaces + i, next = nfaces + (i + 1) % nedges;
            hi = pt->hidx[i]; he = pt->hedge[i];
            hv = pt->faces[hi].verts;
            v1 = vertOf(hv, he); v2 = vertOf(hv, (he + 1) % 3);
            pt->faces[hi].adj[he] = cur;
            d2 = attachFace(pt, wi, v2, v1, cur - 1, hi, next);
            if (d2 == 0) { face = -1; break; }
            if (d2 >= lower2 && d2 <= upper2) { int ix = pt->nmap++; pt->map[ix] = pt->nfaces - 1; pt->faces[pt->nfaces - 1].index = ix; }
        }
        pt->nedges = 0;
        if (!pt->nmap || face < 0) break;
    }
    if (face >= 0) {
        st->dist[0] = epaWitness(pt, &pt->faces[face], st->x1, st->x2);
        st->nx = 1;
        int pv = pt->faces[face].verts;
        o1->nsupp = 3; o2->nsupp = 3;
        for (int i = 0; i < 3; i++) {
            int vi = vertOf(pv, i);
            copy3(o1->suppvert + 3*i, pt->verts[vi].vert1); copy3(o2->suppvert + 3*i, pt->verts[vi].vert2);
            o1->suppind[i] = pt->verts[vi].index1; o2->suppind[i] = pt->verts[vi].index2;
        }
    } else {
        st->nx = 0;
        st->dist[0] = 0;
    }
    return face;
}

// ------------------------------------------------------------------ multi-contact (mesh-mesh)
FN R area4(TH const R* h, int a, int b, int c, int d) {
    R ca[3], db[3], cr[3];
    sub3(ca, h + 3*a, h + 3*c); sub3(db, h + 3*b, h + 3*d); cross3(cr, ca, db);
    return (R)0.5 * norm3(cr);
}
FN void hull4(TH int* res, TH const R* h, int nh) {
    int a = 0, b = 1, c = 2, d = 3;
    res[0] = 0; res[1] = 1; res[2] = 2; res[3] = 3;
    R m = area4(h, a, b, c, d), mn;
    for (; a < nh; a++) {
        while (1) {
            int dn = (d + 1) % nh;
            mn = area4(h, a, b, c, dn);
            if (mn <= m) break;
            d = dn; m = mn; res[0] = a; res[1] = b; res[2] = c; res[3] = d;
            while (1) {
                int cn = (c + 1) % nh;
                mn = area4(h, a, b, cn, d);
                if (mn <= m) break;
                c = cn; m = mn; res[0] = a; res[1] = b; res[2] = c; res[3] = d;
            }
            while (1) {
                int bn = (b + 1) % nh;
                mn = area4(h, a, bn, c, d);
                if (mn <= m) break;
                b = bn; m = mn; res[0] = a; res[1] = b; res[2] = c; res[3] = d;
            }
        }
        if (b == a) {
            b = (b + 1) % nh;
            if (c == b) { c = (c + 1) % nh; if (d == c) d = (d + 1) % nh; }
        }
    }
}
FN R planeNormal(TH R* res, TH const R* v1, TH const R* v2, TH const R* n) {
    R v3[3], d1[3], d2[3];
    add3(v3, v1, n); sub3(d1, v2, v1); sub3(d2, v3, v1); cross3(res, d1, d2);
    normalize3(res);
    return dot3(res, v1);
}
FN int halfspace(TH const R* a, TH const R* n, TH const R* p) {
    R d[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    return dot3(d, n) > -C_MINVAL;
}
FN R witnessOnFace(TH R* w1, TH R* w2, TH const R* v, TH const R* p, TH const R* n, TH const R* dir) {
    R d[3] = {v[0] - p[0], v[1] - p[1], v[2] - p[2]};
    addScl3(w1, v, n, -dot3(d, n));
    sub3(d, w1, v);
    R dist = dot3(d, dir);
    addScl3(w2, w1, dir, -dist);
    return dist;
}
typedef struct {
    R poly[6 * NPOLYMAX], clip[6 * NPOLYMAX], pn[3 * NPOLYMAX], pd[NPOLYMAX];
} ClipBuf;
FN int polygonClip(TH R* x1, TH R* x2, TH R* dist, int nconmax, TH const R* face1, int nface1,
                   TH const R* face2, int nface2, TH const R* n, TH const R* dir, TH ClipBuf* B, R margin) {
    if (nface1 < 3) return 0;
    TH R* polygon = B->poly;
    TH R* clipped = B->clip;
    TH R* pn = B->pn;
    TH R* pd = B->pd;
    for (int i = 0; i < nface1 - 1; i++) pd[i] = planeNormal(pn + 3*i, face1 + 3*i, face1 + 3*i + 3, n);
    pd[nface1 - 1] = planeNormal(pn + 3*(nface1 - 1), face1 + 3*(nface1 - 1), face1, n);
    int npoly = nface2, nclip = 0;
    for (int i = 0; i < nface2; i++) copy3(polygon + 3*i, face2 + 3*i);
    for (int e = 0; e < 3 * nface1; e += 3) {
        for (int i = 0; i < npoly; i++) {
            TH R* P = polygon + 3*i;
            TH R* Q = (i < npoly - 1) ? polygon + 3*(i + 1) : polygon;
            R PQ[3] = {Q[0] - P[0], Q[1] - P[1], Q[2] - P[2]};
            int in1 = halfspace(face1 + e, pn + e, P), in2 = halfspace(face1 + e, pn + e, Q);
            if (!in1 && !in2) continue;
            if (in1 && in2) { if (nclip < 2 * NPOLYMAX) copy3(clipped + 3*nclip++, Q); continue; }
            R tmp = dot3(pn + e, PQ);
            if (tmp != 0) {
                R t = (pd[e/3] - dot3(pn + e, P)) / tmp;
                if (t >= 0 && t <= 1 && nclip < 2 * NPOLYMAX) addScl3(clipped + 3*nclip++, P, PQ, t);
            }
            if (in2 && nclip < 2 * NPOLYMAX) copy3(clipped + 3*nclip++, Q);
        }
        TH R* t = polygon; polygon = clipped; clipped = t;
        npoly = nclip; nclip = 0;
    }
    int m = npoly; npoly = 0;
    for (int i = 0; i < m; i++) {
        R d[3]; sub3(d, polygon + 3*i, face1);
        if (dot3(d, n) <= margin) { if (npoly != i) copy3(polygon + 3*npoly, polygon + 3*i); npoly++; }
    }
    if (npoly < 1) return 0;
    if (nconmax < 5 && npoly > 4) {
        int idx[4]; hull4(idx, polygon, npoly);
        for (int i = 0; i < 4; i++) dist[i] = witnessOnFace(x1 + 3*i, x2 + 3*i, polygon + 3*idx[i], face1, n, dir);
        return 4;
    }
    if (nface2 == 2 && npoly > 2) {
        int b1 = 0, b2 = 1; R d = 0;
        for (int i = 0; i < npoly; i++) for (int j = i + 1; j < npoly; j++) {
            R df[3]; sub3(df, polygon + 3*j, polygon + 3*i);
            R d2 = dot3(df, df);
            if (d2 > d) { d = d2; b1 = i; b2 = j; }
        }
        R d0 = witnessOnFace(x1, x2, polygon + 3*b1, face1, n, dir);
        R d1 = witnessOnFace(x1 + 3, x2 + 3, polygon + 3*b2, face1, n, dir);
        dist[0] = d0; dist[1] = d1;
        return 2;
    }
    npoly = npoly < nconmax ? npoly : nconmax;
    for (int i = 0; i < npoly; i++) dist[i] = witnessOnFace(x1 + 3*i, x2 + 3*i, polygon + 3*i, face1, n, dir);
    return npoly;
}
FN int intersect2(TH int* res, GD const int* a, GD const int* b, int n, int m) {
    int c = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) if (a[i] == b[j]) { res[c++] = a[i]; if (c == 2) return 2; }
    return c;
}
FN int intersect2t(TH int* res, TH const int* a, GD const int* b, int n, int m) {
    int c = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) if (a[i] == b[j]) { res[c++] = a[i]; if (c == 2) return 2; }
    return c;
}
FN void pnGlobal(TH R* r, TH const Obj* o, int idx) {
    GD const PN_T* q = o->m.pn + 3*idx;
    globalcoord(r, o->mat, 0, (R)q[0], (R)q[1], (R)q[2]);
}
FN int meshNormals(TH R* res, TH int* resind, int dim, TH const Obj* o, TH const int* vi) {
    GD const int* pm = o->m.pm;
    if (dim == 3) {
        int es[2], fs[2];
        int n = intersect2(es, pm + o->m.pmadr[vi[0]], pm + o->m.pmadr[vi[1]], o->m.pmnum[vi[0]], o->m.pmnum[vi[1]]);
        if (n == 0) return 0;
        n = intersect2t(fs, es, pm + o->m.pmadr[vi[2]], n, o->m.pmnum[vi[2]]);
        if (n == 0) return 0;
        pnGlobal(res, o, fs[0]); resind[0] = fs[0];
        return 1;
    }
    if (dim == 2) {
        int es[2];
        int n = intersect2(es, pm + o->m.pmadr[vi[0]], pm + o->m.pmadr[vi[1]], o->m.pmnum[vi[0]], o->m.pmnum[vi[1]]);
        for (int i = 0; i < n; i++) { pnGlobal(res + 3*i, o, es[i]); resind[i] = es[i]; }
        return n;
    }
    if (dim == 1) {
        int a = o->m.pmadr[vi[0]], num = o->m.pmnum[vi[0]];
        if (num > NDEGMAX) num = NDEGMAX;
        for (int i = 0; i < num; i++) { int ix = pm[a + i]; pnGlobal(res + 3*i, o, ix); resind[i] = ix; }
        return num;
    }
    return 0;
}
FN int meshEdgeNormals(TH R* res, TH R* endverts, int dim, TH const Obj* o, TH R* v, TH const int* vi) {
    TH R* v1 = v;
    TH R* v2 = v + 3;
    GD const float* V = o->m.vert;
    globalcoord(v1, o->mat, o->pos, V[3*vi[0]], V[3*vi[0]+1], V[3*vi[0]+2]);
    if (dim == 2) {
        globalcoord(v2, o->mat, o->pos, V[3*vi[1]], V[3*vi[1]+1], V[3*vi[1]+2]);
        copy3(endverts, v2);
        sub3(res, v2, v1);
        normalize3(res);
        return 1;
    }
    if (dim == 1) {
        int a = o->m.pmadr[vi[0]], num = o->m.pmnum[vi[0]];
        if (num > NDEGMAX) num = NDEGMAX;
        for (int i = 0; i < num; i++) {
            int idx = o->m.pm[a + i];
            int adr = o->m.pvadr[idx], nv = o->m.pvnum[idx];
            for (int j = 0; j < nv; j++) {
                if (o->m.pv[adr + j] == vi[0]) {
                    int k = (j == 0) ? nv - 1 : j - 1;
                    GD const float* vk = V + 3*o->m.pv[adr + k];
                    globalcoord(endverts + 3*i, o->mat, o->pos, vk[0], vk[1], vk[2]);
                    sub3(res + 3*i, endverts + 3*i, v1);
                    normalize3(res + 3*i);
                    break;
                }
            }
        }
        return num;
    }
    return 0;
}
FN int meshFace(TH R* res, TH const Obj* o, int idx) {
    int adr = o->m.pvadr[idx], nv = o->m.pvnum[idx], j = 0;
    if (nv > NPOLYMAX) nv = NPOLYMAX;
    GD const float* V = o->m.vert;
    for (int i = nv - 1; i >= 0; i--) {
        GD const float* p = V + 3*o->m.pv[adr + i];
        globalcoord(res + 3*j++, o->mat, o->pos, p[0], p[1], p[2]);
    }
    return nv;
}
FN int alignedFaces(TH int* res, TH const R* v, int nv, TH const R* w, int nw, TH const R* dir) {
    int found = 0;
    R best = -C_FACE_TOL, dtol = C_EDGE_TOL * norm3(dir);
    for (int i = 0; i < nv; i++) {
        if (dot3(v + 3*i, dir) >= -dtol) continue;
        for (int j = 0; j < nw; j++) {
            if (dot3(w + 3*j, dir) <= dtol) continue;
            R t = dot3(v + 3*i, w + 3*j);
            if (t < best) { best = t; res[0] = i; res[1] = j; found = 1; }
        }
    }
    return found;
}
FN int alignedFaceEdge(TH int* res, TH const R* edge, int ne, TH const R* face, int nf, TH const R* dir) {
    for (int i = 0; i < nf; i++) {
        if (dot3(face + 3*i, dir) <= C_MINVAL) continue;
        for (int j = 0; j < ne; j++) if (RABS(dot3(edge + 3*j, face + 3*i)) < C_EDGE_TOL) { res[0] = j; res[1] = i; return 1; }
    }
    return 0;
}
FN int simplexDim(TH int* vi, TH R* v) {
    if (vi[0] != vi[1]) return (vi[2] == vi[0] || vi[2] == vi[1]) ? 2 : 3;
    if (vi[0] != vi[2]) { vi[1] = vi[2]; copy3(v + 3, v + 6); return 2; }
    return 1;
}
typedef struct {
    R n1[3 * NDEGMAX], n2[3 * NDEGMAX], endverts[3 * NDEGMAX];
    R face1[3 * NPOLYMAX], face2[3 * NPOLYMAX];
    int idx1[NDEGMAX], idx2[NDEGMAX];
    ClipBuf clip;
} MCBuf;
FN int multicontact(TH Obj* o1, TH Obj* o2, TH R* x1, TH R* x2, TH R* dist, int nconmax, TH MCBuf* B) {
    if (o1->nsupp < 1 || o2->nsupp < 1) return 1;
    if (!o1->m.npoly || !o2->m.npoly) return 1;
    int s11 = o1->nsupp > 1 ? 1 : 0, s12 = o1->nsupp > 2 ? 2 : 0;
    int s21 = o2->nsupp > 1 ? 1 : 0, s22 = o2->nsupp > 2 ? 2 : 0;
    int t1i[3] = {o1->suppind[0], o1->suppind[s11], o1->suppind[s12]};
    int t2i[3] = {o2->suppind[0], o2->suppind[s21], o2->suppind[s22]};
    R t1[9], t2[9];
    copy3(t1, o1->suppvert); copy3(t1 + 3, o1->suppvert + 3*s11); copy3(t1 + 6, o1->suppvert + 3*s12);
    copy3(t2, o2->suppvert); copy3(t2 + 3, o2->suppvert + 3*s21); copy3(t2 + 6, o2->suppvert + 3*s22);
    int nface1 = simplexDim(t1i, t1), nface2 = simplexDim(t2i, t2);
    R dir[3], dneg[3];
    sub3(dir, x2, x1); sub3(dneg, x1, x2);
    int nn1 = meshNormals(B->n1, B->idx1, nface1, o1, t1i);
    int nn2 = meshNormals(B->n2, B->idx2, nface2, o2, t2i);
    int res[2] = {0, 0}, ec1 = 0, ec2 = 0;
    if (!alignedFaces(res, B->n1, nn1, B->n2, nn2, dir)) {
        if (nface1 < 3 && nn2 && (nface1 <= nface2 || !nn1)) {
            nn1 = meshEdgeNormals(B->n1, B->endverts, nface1, o1, t1, t1i);
            if (!alignedFaceEdge(res, B->n1, nn1, B->n2, nn2, dir)) return 1;
            ec1 = 1;
        } else if (nface2 < 3) {
            nn2 = meshEdgeNormals(B->n2, B->endverts, nface2, o2, t2, t2i);
            if (!alignedFaceEdge(res, B->n2, nn2, B->n1, nn1, dneg)) return 1;
            ec2 = 1;
        } else {
            return 1;
        }
    }
    int i = res[0], j = res[1];
    if (ec1) { copy3(B->face1, t1); copy3(B->face1 + 3, B->endverts + 3*i); nface1 = 2; }
    else nface1 = meshFace(B->face1, o1, ec2 ? B->idx1[j] : B->idx1[i]);
    if (ec2) { copy3(B->face2, t2); copy3(B->face2 + 3, B->endverts + 3*i); nface2 = 2; }
    else nface2 = meshFace(B->face2, o2, B->idx2[j]);
    R wd[3];
    int nx;
    if (ec1) {
        scl3(wd, B->n2 + 3*j, -1);
        nx = polygonClip(x2, x1, dist, nconmax, B->face2, nface2, B->face1, nface1, B->n2 + 3*j, wd, &B->clip, 0);
    } else if (ec2) {
        scl3(wd, B->n1 + 3*j, -1);
        nx = polygonClip(x1, x2, dist, nconmax, B->face1, nface1, B->face2, nface2, B->n1 + 3*j, wd, &B->clip, 0);
    } else {
        copy3(wd, B->n2 + 3*j);
        nx = polygonClip(x1, x2, dist, nconmax, B->face1, nface1, B->face2, nface2, B->n1 + 3*i, wd, &B->clip, 0);
    }
    return nx > 0 ? nx : 1;
}

// ------------------------------------------------------------------ driver (mjc_Convex for mesh-mesh)
// Contacts: pos[3*i], normal[3*i] (from geom 1 to geom 2), dist[i]; returns the count (0..4).
typedef struct {
    Polytope pt;
    MCBuf mc;
} CcdScratch;
FN int ccd_mesh_mesh(TH Obj* o1, TH Obj* o2, TH R* cpos, TH R* cnrm, TH R* cdist, TH CcdScratch* S) {
    CStat st;
    st.epa_status = -1;
    st.gjk_iterations = 0;
    copy3(st.x1, o1->pos);    // mjc_center: geom positions
    copy3(st.x2, o2->pos);
    st.dist[0] = 0;
    o1->vertindex = -1; o1->meshindex = -1; o1->nsupp = 0;
    o2->vertindex = -1; o2->meshindex = -1; o2->nsupp = 0;
    gjk(&st, o1, o2);
    int ncon = 0;
    if (st.dist[0] <= (R)CCD_TOL && o1->nsupp > 1 && !st.separated) {
        st.dist[0] = 0;
        TH Polytope* pt = &S->pt;
        pt->nfaces = 0; pt->nmap = 0; pt->nverts = 0; pt->nedges = 0;
        int ret;
        if (o1->nsupp == 2) ret = polytope2(pt, &st, o1, o2);
        else if (o1->nsupp == 3) ret = polytope3(pt, &st, o1, o2);
        else ret = polytope4(pt, &st, o1, o2);
        st.epa_status = ret;
        if (!ret) {
            int face = epa(&st, pt, o1, o2);
            if (face >= 0) st.nx = multicontact(o1, o2, st.x1, st.x2, st.dist, 4, &S->mc);
        }
    } else {
        st.nx = st.separated ? 0 : st.nx;
    }
    R mind = st.dist[0];
    for (int i = 1; i < st.nx; i++) if (st.dist[i] < mind) mind = st.dist[i];
    if (mind < 0) {
        for (int i = 0; i < st.nx; i++) {
            cdist[i] = st.dist[i];
            for (int k = 0; k < 3; k++) {
                cpos[3*i + k] = (R)0.5 * (st.x1[3*i + k] + st.x2[3*i + k]);
                cnrm[3*i + k] = st.x1[3*i + k] - st.x2[3*i + k];
            }
            normalize3(cnrm + 3*i);
        }
        ncon = st.nx;
    }
    return ncon;
}
