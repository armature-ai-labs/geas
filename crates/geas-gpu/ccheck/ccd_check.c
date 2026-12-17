// Check ccd_mesh.h (C build) against MuJoCo 3.17's mj_collision on the duck's mesh-mesh pairs.
// Usage: ccd_check scene.xml [samples] [scale]
//   samples: random leg poses (joint angles uniform in range x scale around qpos0)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>
#ifndef PN_T
#define PN_T mjtNum
#endif
#include "ccd_mesh.h"

static MeshD meshOf(const mjModel* m, int g) {
    int id = m->geom_dataid[g];
    int vadr = m->mesh_vertadr[id], padr = m->mesh_polyadr[id], gadr = m->mesh_graphadr[id];
    MeshD d;
    d.vert = m->mesh_vert + 3 * vadr;
    d.nvert = m->mesh_vertnum[id];
    d.hasgraph = gadr >= 0;
    d.graph = gadr >= 0 ? m->mesh_graph + gadr : NULL;
    d.extrema = m->mesh_extrema + 27 * id;
    d.pmadr = m->mesh_polymapadr + vadr;
    d.pmnum = m->mesh_polymapnum + vadr;
    d.pm = m->mesh_polymap;
    d.pvadr = m->mesh_polyvertadr + padr;
    d.pvnum = m->mesh_polyvertnum + padr;
    d.pv = m->mesh_polyvert;
    d.pn = m->mesh_polynormal + 3 * padr;
    d.npoly = m->mesh_polynum[id];
    return d;
}

static double urand(void) { return rand() / (RAND_MAX + 1.0); }

int main(int argc, char** argv) {
    char err[1000];
    mjModel* m = mj_loadXML(argv[1], NULL, err, sizeof(err));
    if (!m) { printf("load: %s\n", err); return 1; }
    int ns = argc > 2 ? atoi(argv[2]) : 2000;
    double scale = argc > 3 ? atof(argv[3]) : 1.0;
    mjData* d = mj_makeData(m);
    // mesh-mesh pairs MuJoCo can collide (same filter as geas coll.rs)
    int pa[64], pb[64], np = 0;
    for (int a = 0; a < m->ngeom; a++) for (int b = a + 1; b < m->ngeom; b++) {
        if (m->geom_type[a] != mjGEOM_MESH || m->geom_type[b] != mjGEOM_MESH) continue;
        if (!((m->geom_contype[a] & m->geom_conaffinity[b]) || (m->geom_contype[b] & m->geom_conaffinity[a]))) continue;
        int b1 = m->body_weldid[m->geom_bodyid[a]], b2 = m->body_weldid[m->geom_bodyid[b]];
        if (b1 == b2) continue;
        if (b1 && b2 && (m->body_weldid[m->body_parentid[b1]] == b2 || m->body_weldid[m->body_parentid[b2]] == b1)) continue;
        pa[np] = a; pb[np] = b; np++;
    }
    int maxpoly = 0, maxdeg = 0;
    for (int i = 0; i < np; i++) for (int s = 0; s < 2; s++) {
        int id = m->geom_dataid[s ? pb[i] : pa[i]];
        for (int p = 0; p < m->mesh_polynum[id]; p++) { int n = m->mesh_polyvertnum[m->mesh_polyadr[id] + p]; if (n > maxpoly) maxpoly = n; }
        for (int v = 0; v < m->mesh_vertnum[id]; v++) { int n = m->mesh_polymapnum[m->mesh_vertadr[id] + v]; if (n > maxdeg) maxdeg = n; }
    }
    printf("%d mesh-mesh pairs, max polygon %d (NPOLYMAX %d), max polygons per vertex %d (NDEGMAX %d), ccd_iterations %d tol %g\n",
           np, maxpoly, NPOLYMAX, maxdeg, NDEGMAX, m->opt.ccd_iterations, m->opt.ccd_tolerance);
    static CcdScratch S;
    long ncheck = 0, nmj = 0, nours = 0, cnt_mismatch = 0, pairs_hit = 0;
    double maxdp = 0, maxdn = 0, maxdd = 0, sumdd = 0;
    int shown = 0;
    srand(1);
    for (int s = 0; s < ns; s++) {
        mju_copy(d->qpos, m->qpos0, m->nq);
        for (int j = 0; j < m->njnt; j++) {
            if (m->jnt_type[j] != mjJNT_HINGE) continue;
            double lo = m->jnt_range[2*j], hi = m->jnt_range[2*j+1];
            if (!m->jnt_limited[j]) { lo = -3.14; hi = 3.14; }
            double q0 = m->qpos0[m->jnt_qposadr[j]];
            double q = lo + (hi - lo) * urand();
            d->qpos[m->jnt_qposadr[j]] = q0 + scale * (q - q0);
        }
        mj_fwdPosition(m, d);
        for (int i = 0; i < np; i++) {
            int g1 = pa[i], g2 = pb[i];
            int mjc[8], nm = 0;
            for (int c = 0; c < d->ncon; c++) {
                if ((d->contact[c].geom[0] == g1 && d->contact[c].geom[1] == g2) ||
                    (d->contact[c].geom[0] == g2 && d->contact[c].geom[1] == g1)) { if (nm < 8) mjc[nm] = c; nm++; }
            }
            Obj o1, o2;
            o1.m = meshOf(m, g1); o2.m = meshOf(m, g2);
            for (int k = 0; k < 3; k++) { o1.pos[k] = d->geom_xpos[3*g1 + k]; o2.pos[k] = d->geom_xpos[3*g2 + k]; }
            for (int k = 0; k < 9; k++) { o1.mat[k] = d->geom_xmat[9*g1 + k]; o2.mat[k] = d->geom_xmat[9*g2 + k]; }
            R cp[12], cn[12], cd[4];
            int n = 0;
            // MuJoCo's bounding-sphere test first
            double dx[3]; mju_sub3(dx, d->geom_xpos + 3*g1, d->geom_xpos + 3*g2);
            if (mju_norm3(dx) <= m->geom_rbound[g1] + m->geom_rbound[g2]) n = ccd_mesh_mesh(&o1, &o2, cp, cn, cd, &S);
            ncheck++; nmj += nm; nours += n;
            if (nm || n) pairs_hit++;
            if (nm != n) {
                cnt_mismatch++;
                if (shown < 8) {
                    shown++;
                    printf("sample %d pair %d (%d,%d): MuJoCo %d contacts, ours %d", s, i, g1, g2, nm, n);
                    if (nm) printf(" mj dist %.3g", d->contact[mjc[0]].dist);
                    if (n) printf(" our dist %.3g", (double)cd[0]);
                    printf("\n");
                }
                continue;
            }
            for (int c = 0; c < n; c++) {
                mjContact* C = d->contact + mjc[c];
                double dp = 0, dn = 0;
                for (int k = 0; k < 3; k++) {
                    double a = fabs(C->pos[k] - (double)cp[3*c + k]); if (a > dp) dp = a;
                    double b = fabs(C->frame[k] - (double)cn[3*c + k]); if (b > dn) dn = b;
                }
                double dd = fabs(C->dist - (double)cd[c]);
                if (dp > maxdp) maxdp = dp;
                if (dn > maxdn) maxdn = dn;
                if (dd > maxdd) maxdd = dd;
                sumdd += dd;
            }
        }
    }
    printf("samples %d scale %.2f: pair checks %ld, pairs with contacts %ld, contacts MuJoCo %ld ours %ld, count mismatches %ld\n",
           ns, scale, ncheck, pairs_hit, nmj, nours, cnt_mismatch);
    printf("matched contacts: max |pos| %.3g m, max |normal| %.3g, max |dist| %.3g m (mean %.3g)\n",
           maxdp, maxdn, maxdd, nours ? sumdd / nours : 0);
    return 0;
}
