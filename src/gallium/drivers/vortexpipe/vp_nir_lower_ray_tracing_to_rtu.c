/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_nir_lower_ray_tracing_to_rtu -- lower Vulkan ray queries to the
 * Vortex RTU.
 *
 * lavapipe normally expands rq_* into a software BVH walk
 * (lvp_nir_lower_ray_queries). When the device has the RTU, lavapipe leaves
 * them intact in the stages the device runs (the driver_ray_query_stages cap)
 * and this pass rewrites them into the RTU vendor intrinsics (vortex_rt_wtrace /
 * wait / continue / get), which vp_nir_to_llvm emits as CUSTOM1 ops.
 *
 * The model is the RTU's candidate-return protocol, which is the shape of
 * rayQueryProceedEXT: rayQueryInitializeEXT issues the ray, every proceed but
 * the first hands back the verdict on the candidate the previous one returned,
 * and each ends by blocking on the trace handle. The ray is issued where the
 * query is initialized because the lanes doing so are together there: lanes
 * of one query may each make their first proceed at a different point, and
 * issuing there would give the query a trace per point. When that would hold
 * more traces open than the RTU gives a warp, the shader may instead issue each
 * query's ray at its first proceed, counted the same way from the proceeds
 * (vp_nir_rtu_traces_open). Opaque hits are committed by the RTU itself;
 * non-opaque triangles and procedural boxes come back as candidates.
 *
 * Every rayQueryEXT variable (or array element, with run-time indexing) gets
 * its own state: the staged ray, the trace handle and status, the verdict for
 * the candidate in hand, the candidate itself and a committed record. The hit
 * window holds one record per warp, whichever of the warp's open traces wrote
 * it last, so every value a query needs from it is copied into the query's
 * own state right after the WAIT that delivered it, before another query can
 * WAIT: the candidate as each proceed returns it, the committed record from
 * the shader's own confirm / generate and from the RTU's terminal record.
 *
 * A trace left open -- a query re-initialized or abandoned mid-traversal -- is
 * drained before the query is reused and at the end of the shader, so no
 * trace is ever left parked in the RTU.
 */

#include "vp_nir_to_llvm.h"
#include "vp_launch.h"   /* VP_RTU_INST_TABLE_STRIDE */

#include "nir.h"
#include "nir_builder.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"

/* The RTU window slot numbers and wait status codes are ABI, owned by
 * VX_types.toml and generated into VX_types.h. */
#include "VX_types.h"

/* SPIR-V RayQueryCommittedIntersectionType / CandidateIntersectionType. */
#define RQ_COMMITTED_NONE      0
#define RQ_COMMITTED_TRIANGLE  1
#define RQ_COMMITTED_GENERATED 2
#define RQ_CANDIDATE_TRIANGLE  0
#define RQ_CANDIDATE_AABB      1

/* Status values no RTU code takes: never initialized; traced, with no record
 * taken yet. */
#define RQ_STS_IDLE     0x40u
#define RQ_STS_LAUNCHED 0x41u

/* Ray flags the RTU takes from the query; the bits above are the RTU's own
 * callback enables, never the application's. */
#define RQ_RAY_FLAGS_MASK 0x3ffu

/* lavapipe's lvp_bvh_instance_node, which the device encode places for each
 * instance ID just below the scene base (VP_RTU_INST_TABLE_STRIDE apart). */
#define LVP_INST_BVH_PTR_OFF  0
#define LVP_INST_SBTFLAGS_OFF 12
#define LVP_INST_WTO_OFF      16
#define LVP_INST_OTW_OFF      72

/* lavapipe's BLAS, which keeps its triangles by primitive index. */
#define LVP_BVH_LEAF_NODES_OFF 32   /* lvp_bvh_header.leaf_nodes_offset */
#define LVP_TRI_NODE_BYTES     48   /* lvp_bvh_triangle_node */

struct rq_var {
   nir_variable *var;
   unsigned array_length;
};

struct rq_state {
   /* flags: the TRACE config word, ray flags (low 16) | cull mask (high 16) */
   struct rq_var scene, flags, origin, dir, tmin, tmax;
   struct rq_var handle, status, action, terminated, gen_t;
   /* candidate in hand */
   struct rq_var k_t, k_u, k_v, k_prim, k_geom, k_inst, k_custom, k_oorig, k_odir;
   /* committed record */
   struct rq_var c_kind, c_t, c_u, c_v, c_prim, c_geom, c_inst, c_custom;
   /* the lanes may hold different handles: a WAIT or CONTINUE runs once per
    * handle */
   bool divergent_handle;
   unsigned num_inits;
};

/* Record values the shader reads; only those are captured. */
enum {
   CV_T      = 1 << 0,
   CV_BARY   = 1 << 1,
   CV_PRIM   = 1 << 2,
   CV_GEOM   = 1 << 3,
   CV_INST   = 1 << 4,
   CV_CUSTOM = 1 << 5,
   CV_ORAY   = 1 << 6,
};

struct rq_ctx {
   nir_shader *shader;
   /* a query traces at its first rayQueryProceedEXT, not where it is
    * initialized (vp_nir_lower_ray_tracing_to_rtu) */
   bool lazy;
   void *mem;
   struct hash_table *queries;   /* nir_variable * -> struct rq_state * */
   /* The same states in the order the queries were found. Code emitted once
    * per query walks this, never the table: the table's order is that of
    * the variables' heap addresses, which differ from run to run, and the
    * shader built from it with them. */
   struct util_dynarray states;  /* struct rq_state * */
   unsigned committed_used;
   /* candidate values read, as candidates or by a later confirm */
   unsigned candidate_used;
};

static struct rq_var
rq_var_create(struct rq_ctx *c, unsigned len, const struct glsl_type *type,
              const char *base, const char *name)
{
   const struct glsl_type *t = len == 1 ? type : glsl_array_type(type, len, 0);
   char *full = ralloc_asprintf(c->mem, "%s_%s", base ? base : "rq", name);
   return (struct rq_var){
      .var = nir_variable_create(c->shader, nir_var_shader_temp, t, full),
      .array_length = len,
   };
}

static nir_deref_instr *
rq_deref(nir_builder *b, nir_def *index, struct rq_var *v)
{
   nir_deref_instr *d = nir_build_deref_var(b, v->var);
   return v->array_length == 1 ? d : nir_build_deref_array(b, d, index);
}

static nir_def *
rq_load(nir_builder *b, nir_def *index, struct rq_var *v)
{
   return nir_load_deref(b, rq_deref(b, index, v));
}

static void
rq_store(nir_builder *b, nir_def *index, struct rq_var *v, nir_def *value)
{
   nir_store_deref(b, rq_deref(b, index, v), value,
                   nir_component_mask(value->num_components));
}

static void
rq_state_create(struct rq_ctx *c, nir_variable *query)
{
   unsigned len = glsl_type_is_array(query->type) ? glsl_get_aoa_size(query->type) : 1;
   struct rq_state *s = rzalloc(c->mem, struct rq_state);
   const struct glsl_type *u = glsl_uint_type(), *f = glsl_float_type();
   const struct glsl_type *v3 = glsl_vec_type(3);
   const char *n = query->name;
   s->scene      = rq_var_create(c, len, glsl_uint64_t_type(), n, "scene");
   s->flags      = rq_var_create(c, len, u, n, "flags");
   s->origin     = rq_var_create(c, len, v3, n, "origin");
   s->dir        = rq_var_create(c, len, v3, n, "dir");
   s->tmin       = rq_var_create(c, len, f, n, "tmin");
   s->tmax       = rq_var_create(c, len, f, n, "tmax");
   s->handle     = rq_var_create(c, len, u, n, "handle");
   s->status     = rq_var_create(c, len, u, n, "status");
   s->action     = rq_var_create(c, len, u, n, "action");
   s->terminated = rq_var_create(c, len, u, n, "terminated");
   s->gen_t      = rq_var_create(c, len, f, n, "gen_t");
   s->k_t        = rq_var_create(c, len, f, n, "k_t");
   s->k_u        = rq_var_create(c, len, f, n, "k_u");
   s->k_v        = rq_var_create(c, len, f, n, "k_v");
   s->k_prim     = rq_var_create(c, len, u, n, "k_prim");
   s->k_geom     = rq_var_create(c, len, u, n, "k_geom");
   s->k_inst     = rq_var_create(c, len, u, n, "k_inst");
   s->k_custom   = rq_var_create(c, len, u, n, "k_custom");
   s->k_oorig    = rq_var_create(c, len, v3, n, "k_oorig");
   s->k_odir     = rq_var_create(c, len, v3, n, "k_odir");
   s->c_kind     = rq_var_create(c, len, u, n, "c_kind");
   s->c_t        = rq_var_create(c, len, f, n, "c_t");
   s->c_u        = rq_var_create(c, len, f, n, "c_u");
   s->c_v        = rq_var_create(c, len, f, n, "c_v");
   s->c_prim     = rq_var_create(c, len, u, n, "c_prim");
   s->c_geom     = rq_var_create(c, len, u, n, "c_geom");
   s->c_inst     = rq_var_create(c, len, u, n, "c_inst");
   s->c_custom   = rq_var_create(c, len, u, n, "c_custom");
   _mesa_hash_table_insert(c->queries, query, s);
   util_dynarray_append(&c->states, struct rq_state *, s);
}

static nir_def *
rt_get(nir_builder *b, unsigned slot, nir_def *status)
{
   return nir_vortex_rt_get(b, 32, status, .base = slot);
}

/* The lane holds a candidate this iteration. */
static nir_def *
sts_has_candidate(nir_builder *b, nir_def *status)
{
   return nir_ior(b, nir_ieq_imm(b, status, VX_RT_STS_YIELD_ANYHIT),
                     nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC));
}


static nir_def *
sts_is_terminal(nir_builder *b, nir_def *status)
{
   return nir_ior(b, nir_ieq_imm(b, status, VX_RT_STS_DONE_HIT),
                     nir_ieq_imm(b, status, VX_RT_STS_DONE_MISS));
}

/* One word of the instance's lavapipe node in the table below the scene. */
static nir_def *
inst_word(nir_builder *b, nir_def *scene, nir_def *inst, unsigned off)
{
   nir_def *entry = nir_isub(b, scene,
                             nir_u2u64(b, nir_imul_imm(b, nir_iadd_imm(b, inst, 1),
                                                       VP_RTU_INST_TABLE_STRIDE)));
   return nir_build_load_global(b, 1, 32, nir_iadd_imm(b, entry, off));
}

/* Row r of the instance's 3x4 world-to-object or object-to-world matrix. */
static nir_def *
inst_row(nir_builder *b, nir_def *scene, nir_def *inst, unsigned base, unsigned r)
{
   nir_def *c[4];
   for (unsigned k = 0; k < 4; k++)
      c[k] = inst_word(b, scene, inst, base + 4 * (r * 4 + k));
   return nir_vec(b, c, 4);
}

static nir_def *
xform(nir_builder *b, nir_def *rows[3], nir_def *v, bool point)
{
   nir_def *o[3];
   for (unsigned r = 0; r < 3; r++) {
      nir_def *m = rows[r];
      nir_def *x = nir_fmul(b, nir_channel(b, m, 0), nir_channel(b, v, 0));
      x = nir_ffma(b, nir_channel(b, m, 1), nir_channel(b, v, 1), x);
      x = nir_ffma(b, nir_channel(b, m, 2), nir_channel(b, v, 2), x);
      if (point)
         x = nir_fadd(b, x, nir_channel(b, m, 3));
      o[r] = x;
   }
   return nir_vec(b, o, 3);
}

static void
capture_terminal(nir_builder *b, struct rq_ctx *c, nir_def *index,
                 struct rq_state *s, nir_def *status);

/* Copy the candidate the window holds into the query's state. Called right
 * after the WAIT that returned it, while the window still holds it. */
static void
capture_candidate(nir_builder *b, struct rq_ctx *c, nir_def *index,
                  struct rq_state *s, nir_def *status)
{
   unsigned used = c->candidate_used;
   rq_store(b, index, &s->k_t, rt_get(b, VX_RT_HIT_T, status));
   if (used & CV_BARY) {
      rq_store(b, index, &s->k_u, rt_get(b, VX_RT_HIT_BARY_U, status));
      rq_store(b, index, &s->k_v, rt_get(b, VX_RT_HIT_BARY_V, status));
   }
   if (used & CV_PRIM)
      rq_store(b, index, &s->k_prim, rt_get(b, VX_RT_HIT_PRIMITIVE_ID, status));
   if (used & CV_GEOM)
      rq_store(b, index, &s->k_geom, rt_get(b, VX_RT_HIT_GEOMETRY_INDEX, status));
   if (used & CV_INST)
      rq_store(b, index, &s->k_inst, rt_get(b, VX_RT_HIT_INSTANCE_ID, status));
   if (used & CV_CUSTOM)
      rq_store(b, index, &s->k_custom, rt_get(b, VX_RT_HIT_INSTANCE_CUSTOM, status));
   if (used & CV_ORAY) {
      rq_store(b, index, &s->k_oorig,
               nir_vec3(b, rt_get(b, VX_RT_OBJECT_RAY_ORIGIN + 0, status),
                           rt_get(b, VX_RT_OBJECT_RAY_ORIGIN + 1, status),
                           rt_get(b, VX_RT_OBJECT_RAY_ORIGIN + 2, status)));
      rq_store(b, index, &s->k_odir,
               nir_vec3(b, rt_get(b, VX_RT_OBJECT_RAY_DIRECTION + 0, status),
                           rt_get(b, VX_RT_OBJECT_RAY_DIRECTION + 1, status),
                           rt_get(b, VX_RT_OBJECT_RAY_DIRECTION + 2, status)));
   }
}

/* Fill the committed record from the candidate in hand. */
static void
commit_candidate(nir_builder *b, struct rq_ctx *c, nir_def *index,
                 struct rq_state *s, nir_def *kind, nir_def *t)
{
   rq_store(b, index, &s->c_kind, kind);
   rq_store(b, index, &s->c_t, t);
   if (c->committed_used & CV_BARY) {
      rq_store(b, index, &s->c_u, rq_load(b, index, &s->k_u));
      rq_store(b, index, &s->c_v, rq_load(b, index, &s->k_v));
   }
   if (c->committed_used & CV_PRIM)
      rq_store(b, index, &s->c_prim, rq_load(b, index, &s->k_prim));
   if (c->committed_used & CV_GEOM)
      rq_store(b, index, &s->c_geom, rq_load(b, index, &s->k_geom));
   if (c->committed_used & CV_INST)
      rq_store(b, index, &s->c_inst, rq_load(b, index, &s->k_inst));
   if (c->committed_used & CV_CUSTOM)
      rq_store(b, index, &s->c_custom, rq_load(b, index, &s->k_custom));
}

/* The terminal record, read straight from the window right after its WAIT. */
static void
commit_terminal(nir_builder *b, struct rq_ctx *c, nir_def *index,
                struct rq_state *s, nir_def *status, nir_def *kind, nir_def *t)
{
   rq_store(b, index, &s->c_kind, kind);
   rq_store(b, index, &s->c_t, t);
   if (c->committed_used & CV_BARY) {
      rq_store(b, index, &s->c_u, rt_get(b, VX_RT_HIT_BARY_U, status));
      rq_store(b, index, &s->c_v, rt_get(b, VX_RT_HIT_BARY_V, status));
   }
   if (c->committed_used & CV_PRIM)
      rq_store(b, index, &s->c_prim, rt_get(b, VX_RT_HIT_PRIMITIVE_ID, status));
   if (c->committed_used & CV_GEOM)
      rq_store(b, index, &s->c_geom, rt_get(b, VX_RT_HIT_GEOMETRY_INDEX, status));
   if (c->committed_used & CV_INST)
      rq_store(b, index, &s->c_inst, rt_get(b, VX_RT_HIT_INSTANCE_ID, status));
   if (c->committed_used & CV_CUSTOM)
      rq_store(b, index, &s->c_custom, rt_get(b, VX_RT_HIT_INSTANCE_CUSTOM, status));
}

/* Loop over the distinct handles the lanes hold, the lanes of one handle at a
 * time: returns the handle of this round's lanes, inside the ifs that select
 * them, which rq_handle_round_end closes. The loop leaves when every lane has
 * had its round, all together: a lane leaving on its own would be held at the
 * loop's exit until the last one did, and the op after it would run for the
 * whole warp. */
static nir_def *
rq_handle_round(nir_builder *b, nir_def *index, struct rq_state *s, nir_variable **done)
{
   nir_def *h = rq_load(b, index, &s->handle);
   if (!s->divergent_handle)
      return h;
   *done = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_round_done");
   nir_store_var(b, *done, nir_imm_false(b), 0x1);
   nir_push_loop(b);
   nir_push_if(b, nir_inot(b, nir_load_var(b, *done)));
   h = rq_load(b, index, &s->handle);
   nir_def *first = nir_read_first_invocation(b, h);
   nir_push_if(b, nir_ieq(b, h, first));
   return first;
}

static void
rq_handle_round_end(nir_builder *b, struct rq_state *s, nir_variable *done)
{
   if (!s->divergent_handle)
      return;
   nir_store_var(b, done, nir_imm_true(b), 0x1);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_break_if(b, nir_vote_all(b, 1, nir_load_var(b, done)));
   nir_pop_loop(b, NULL);
}

/* A CONTINUE names the trace it answers: rs1 carries the handle above the
 * verdict, since a warp may hold several open traces. */
static void
rt_continue(nir_builder *b, struct rq_state *s, nir_def *index, nir_def *verdict,
            nir_def *t)
{
   nir_variable *done = NULL;
   nir_def *h = rq_handle_round(b, index, s, &done);
   nir_vortex_rt_continue(b, nir_ior(b, verdict, nir_ishl_imm(b, h, VX_RT_CB_HANDLE_SHIFT)),
                          t, nir_imm_int(b, 0));
   rq_handle_round_end(b, s, done);
}

static void
capture_record(nir_builder *b, struct rq_ctx *c, nir_def *index,
               struct rq_state *s, nir_def *status);

/* WAIT on the query's trace; the status goes to the query's state, and what
 * the record brings with it is copied out before another round's WAIT can
 * overwrite the window: the whole record, or only a candidate. */
static nir_def *
rt_wait(nir_builder *b, struct rq_ctx *c, struct rq_state *s, nir_def *index,
        bool whole_record)
{
   nir_variable *done = NULL;
   nir_def *h = rq_handle_round(b, index, s, &done);
   nir_def *st = nir_vortex_rt_wait(b, 32, h);
   rq_store(b, index, &s->status, st);
   if (whole_record) {
      capture_record(b, c, index, s, st);
   } else {
      nir_push_if(b, sts_has_candidate(b, st));
      capture_candidate(b, c, index, s, st);
      nir_pop_if(b, NULL);
   }
   rq_handle_round_end(b, s, done);
   return rq_load(b, index, &s->status);
}

/* After a WAIT: keep what the window holds before another trace overwrites it. */
static void
capture_record(nir_builder *b, struct rq_ctx *c, nir_def *index,
               struct rq_state *s, nir_def *status)
{
   nir_push_if(b, sts_has_candidate(b, status));
   capture_candidate(b, c, index, s, status);
   nir_push_else(b, NULL);
   nir_push_if(b, sts_is_terminal(b, status));
   capture_terminal(b, c, index, s, status);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

/* The trace has ended: take the RTU's terminal record as the committed one.
 * The record says whether the hit is a procedural primitive the shader
 * generated or a triangle. */
static void
capture_terminal(nir_builder *b, struct rq_ctx *c, nir_def *index,
                 struct rq_state *s, nir_def *status)
{
   nir_push_if(b, nir_ieq_imm(b, status, VX_RT_STS_DONE_HIT));
   {
      nir_def *geom = rt_get(b, VX_RT_HIT_GEOMETRY_INDEX, status);
      nir_def *kind = nir_bcsel(b, nir_test_mask(b, geom, VX_RT_HIT_COMMITTED_PROC),
                                nir_imm_int(b, RQ_COMMITTED_GENERATED),
                                nir_imm_int(b, RQ_COMMITTED_TRIANGLE));
      commit_terminal(b, c, index, s, status, kind, rt_get(b, VX_RT_HIT_T, status));
   }
   nir_push_else(b, NULL);
   {
      rq_store(b, index, &s->c_kind, nir_imm_int(b, RQ_COMMITTED_NONE));
   }
   nir_pop_if(b, NULL);
}

/* End an open trace: ABORT drops the candidate in hand and stops traversal.
 * It loops until the lane's trace has ended. */
static void
drain(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   /* a trace never proceeded has no candidate to answer yet */
   nir_push_if(b, nir_ieq_imm(b, rq_load(b, index, &s->status), RQ_STS_LAUNCHED));
   {
      rt_wait(b, c, s, index, false);
   }
   nir_pop_if(b, NULL);
   nir_push_loop(b);
   {
      nir_def *status = rq_load(b, index, &s->status);
      nir_break_if(b, nir_inot(b, sts_has_candidate(b, status)));
      rt_continue(b, s, index, nir_imm_int(b, VX_RT_CB_ABORT), rq_load(b, index, &s->k_t));
      rt_wait(b, c, s, index, false);
   }
   nir_pop_loop(b, NULL);
}

/* Trace the query's ray. */
static void
rq_issue(nir_builder *b, nir_def *index, struct rq_state *s)
{
   nir_def *handle =
      nir_vortex_rt_wtrace(b, 32, rq_load(b, index, &s->scene), rq_load(b, index, &s->flags),
                           rq_load(b, index, &s->origin), rq_load(b, index, &s->dir),
                           rq_load(b, index, &s->tmin), rq_load(b, index, &s->tmax));
   rq_store(b, index, &s->handle, handle);
   rq_store(b, index, &s->status, nir_imm_int(b, RQ_STS_LAUNCHED));
}

static void
lower_initialize(nir_builder *b, struct rq_ctx *c, nir_intrinsic_instr *in,
                 nir_def *index, struct rq_state *s)
{
   /* src = { query, accel, flags, cull_mask, origin(vec3), tmin,
    *         direction(vec3), tmax } */
   nir_def *accel = in->src[1].ssa;

   /* A query re-initialized mid-traversal still owns an open trace. */
   drain(b, c, index, s);

   /* The trace narrows the scene to the XLEN-wide config register, so rv64
    * keeps the whole address. */
   nir_def *scene = nir_u2u64(b, accel);
   nir_def *flags = nir_iand_imm(b, nir_u2u32(b, in->src[2].ssa), RQ_RAY_FLAGS_MASK);
   nir_def *cull = nir_iand_imm(b, nir_u2u32(b, in->src[3].ssa), 0xff);
   rq_store(b, index, &s->scene, scene);
   rq_store(b, index, &s->flags, nir_ior(b, flags, nir_ishl_imm(b, cull, 16)));
   rq_store(b, index, &s->origin, in->src[4].ssa);
   rq_store(b, index, &s->tmin, in->src[5].ssa);
   rq_store(b, index, &s->dir, in->src[6].ssa);
   rq_store(b, index, &s->tmax, in->src[7].ssa);
   /* The trace starts here, where the lanes initializing the query are
    * together, so the query holds one trace however its lanes go on to
    * proceed; or, lazily, at the first proceed. */
   nir_push_if(b, nir_ine_imm(b, scene, 0));
   {
      if (c->lazy)
         rq_store(b, index, &s->status, nir_imm_int(b, RQ_STS_IDLE));
      else
         rq_issue(b, index, s);
   }
   nir_push_else(b, NULL);
   {
      /* A null acceleration structure: every ray misses, nothing traced. */
      rq_store(b, index, &s->status, nir_imm_int(b, VX_RT_STS_DONE_MISS));
   }
   nir_pop_if(b, NULL);
   rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_IGNORE));
   rq_store(b, index, &s->terminated, nir_imm_int(b, 0));
   rq_store(b, index, &s->c_kind, nir_imm_int(b, RQ_COMMITTED_NONE));
   rq_store(b, index, &s->c_t, in->src[7].ssa);
}

static nir_def *
lower_proceed(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   if (c->lazy) {
      nir_push_if(b, nir_ieq_imm(b, rq_load(b, index, &s->status), RQ_STS_IDLE));
      rq_issue(b, index, s);
      nir_pop_if(b, NULL);
   }
   nir_def *status = rq_load(b, index, &s->status);

   nir_push_if(b, nir_ieq_imm(b, status, RQ_STS_LAUNCHED));
   {
      rt_wait(b, c, s, index, true);
   }
   nir_push_else(b, NULL);
   nir_push_if(b, sts_has_candidate(b, status));
   {
      nir_def *action = rq_load(b, index, &s->action);
      nir_def *accept = nir_ieq_imm(b, action, VX_RT_CB_ACCEPT);
      nir_def *terminated = nir_ine_imm(b, rq_load(b, index, &s->terminated), 0);
      /* A procedural candidate commits at the distance the shader generated;
       * any other verdict hands the candidate's own distance back. */
      nir_def *t = nir_bcsel(b,
         nir_iand(b, accept, nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC)),
         rq_load(b, index, &s->gen_t), rq_load(b, index, &s->k_t));
      /* rayQueryTerminateEXT ends traversal with the committed record as it
       * stands: ABORT drops the candidate in hand, and a candidate confirmed in
       * the same iteration goes in with TERMINATE, which accepts and stops. */
      nir_def *verdict = nir_bcsel(b, terminated,
         nir_bcsel(b, accept, nir_imm_int(b, VX_RT_CB_TERMINATE),
                   nir_imm_int(b, VX_RT_CB_ABORT)),
         action);
      rt_continue(b, s, index, verdict, t);
      rt_wait(b, c, s, index, true);
   }
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);

   rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_IGNORE));
   rq_store(b, index, &s->terminated, nir_imm_int(b, 0));
   return sts_has_candidate(b, rq_load(b, index, &s->status));
}

static void
lower_confirm(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   nir_def *status = rq_load(b, index, &s->status);
   nir_push_if(b, sts_has_candidate(b, status));
   {
      rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_ACCEPT));
      commit_candidate(b, c, index, s, nir_imm_int(b, RQ_COMMITTED_TRIANGLE),
                       rq_load(b, index, &s->k_t));
   }
   nir_pop_if(b, NULL);
}

static void
lower_generate(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s,
               nir_def *t)
{
   nir_def *status = rq_load(b, index, &s->status);
   nir_push_if(b, sts_has_candidate(b, status));
   {
      rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_ACCEPT));
      rq_store(b, index, &s->gen_t, t);
      commit_candidate(b, c, index, s, nir_imm_int(b, RQ_COMMITTED_GENERATED), t);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
lower_load(nir_builder *b, nir_intrinsic_instr *in, nir_def *index, struct rq_state *s)
{
   nir_ray_query_value value = nir_intrinsic_ray_query_value(in);
   bool committed = nir_intrinsic_committed(in);
   nir_def *status = rq_load(b, index, &s->status);
   nir_def *scene = rq_load(b, index, &s->scene);

   nir_def *inst = rq_load(b, index, committed ? &s->c_inst : &s->k_inst);
   nir_def *geom = rq_load(b, index, committed ? &s->c_geom : &s->k_geom);

   switch (value) {
   case nir_ray_query_value_intersection_type:
      if (committed)
         return rq_load(b, index, &s->c_kind);
      return nir_bcsel(b, nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC),
                       nir_imm_int(b, RQ_CANDIDATE_AABB),
                       nir_imm_int(b, RQ_CANDIDATE_TRIANGLE));
   case nir_ray_query_value_intersection_t:
      return rq_load(b, index, committed ? &s->c_t : &s->k_t);
   case nir_ray_query_value_intersection_barycentrics:
      if (committed)
         return nir_vec2(b, rq_load(b, index, &s->c_u), rq_load(b, index, &s->c_v));
      return nir_vec2(b, rq_load(b, index, &s->k_u), rq_load(b, index, &s->k_v));
   case nir_ray_query_value_intersection_primitive_index:
      return rq_load(b, index, committed ? &s->c_prim : &s->k_prim);
   case nir_ray_query_value_intersection_geometry_index:
      return nir_iand_imm(b, geom, VX_RT_HIT_GEOMETRY_MASK);
   case nir_ray_query_value_intersection_front_face:
      return nir_ieq_imm(b, nir_iand_imm(b, geom, VX_RT_HIT_BACK_FACING), 0);
   case nir_ray_query_value_intersection_instance_id:
      return inst;
   case nir_ray_query_value_intersection_instance_custom_index:
      return rq_load(b, index, committed ? &s->c_custom : &s->k_custom);
   case nir_ray_query_value_intersection_instance_sbt_index:
      return nir_iand_imm(b, inst_word(b, scene, inst, LVP_INST_SBTFLAGS_OFF), 0xffffff);
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object: {
      unsigned base = value == nir_ray_query_value_intersection_object_to_world
                         ? LVP_INST_OTW_OFF : LVP_INST_WTO_OFF;
      unsigned col = nir_intrinsic_column(in);
      return nir_vec3(b, inst_word(b, scene, inst, base + 4 * (0 * 4 + col)),
                         inst_word(b, scene, inst, base + 4 * (1 * 4 + col)),
                         inst_word(b, scene, inst, base + 4 * (2 * 4 + col)));
   }
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_ray_direction: {
      bool origin = value == nir_ray_query_value_intersection_object_ray_origin;
      if (!committed) {
         /* The RTU stages the instance-space ray with each candidate. */
         return rq_load(b, index, origin ? &s->k_oorig : &s->k_odir);
      }
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; r++)
         rows[r] = inst_row(b, scene, inst, LVP_INST_WTO_OFF, r);
      return xform(b, rows, rq_load(b, index, origin ? &s->origin : &s->dir), origin);
   }
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_test_mask(b, geom, VX_RT_HIT_OPAQUE);
   case nir_ray_query_value_tmin:
      return rq_load(b, index, &s->tmin);
   case nir_ray_query_value_flags:
      return nir_iand_imm(b, rq_load(b, index, &s->flags), RQ_RAY_FLAGS_MASK);
   case nir_ray_query_value_world_ray_origin:
      return rq_load(b, index, &s->origin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load(b, index, &s->dir);
   case nir_ray_query_value_intersection_triangle_vertex_positions: {
      /* From the BLAS the instance names, where lavapipe keeps its triangles
       * in object space by primitive index, as its own walk reads them. */
      nir_def *prim = rq_load(b, index, committed ? &s->c_prim : &s->k_prim);
      nir_def *blas = nir_pack_64_2x32_split(b, inst_word(b, scene, inst, LVP_INST_BVH_PTR_OFF),
                                             inst_word(b, scene, inst, LVP_INST_BVH_PTR_OFF + 4));
      nir_def *leaves = nir_build_load_global(b, 1, 32,
                                              nir_iadd_imm(b, blas, LVP_BVH_LEAF_NODES_OFF));
      nir_def *off = nir_iadd(b, leaves, nir_imul_imm(b, prim, LVP_TRI_NODE_BYTES));
      off = nir_iadd_imm(b, off, nir_intrinsic_column(in) * 3 * 4);
      return nir_build_load_global(b, 3, 32, nir_iadd(b, blas, nir_u2u64(b, off)));
   }
   default:
      return nir_imm_zero(b, in->def.num_components, in->def.bit_size);
   }
}

/* The values a shader reads decide what the committed record, or the
 * candidate copy, holds. */
static unsigned
record_values_used(nir_function_impl *impl, bool committed)
{
   unsigned used = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_rq_load || nir_intrinsic_committed(in) != committed)
            continue;
         switch (nir_intrinsic_ray_query_value(in)) {
         case nir_ray_query_value_intersection_t:               used |= CV_T; break;
         case nir_ray_query_value_intersection_barycentrics:    used |= CV_BARY; break;
         case nir_ray_query_value_intersection_primitive_index: used |= CV_PRIM; break;
         case nir_ray_query_value_intersection_geometry_index:
         case nir_ray_query_value_intersection_front_face:      used |= CV_GEOM; break;
         case nir_ray_query_value_intersection_instance_custom_index:
                                                                used |= CV_CUSTOM; break;
         case nir_ray_query_value_intersection_instance_id:
         case nir_ray_query_value_intersection_instance_sbt_index:
         case nir_ray_query_value_intersection_object_to_world:
         case nir_ray_query_value_intersection_world_to_object:
                                                                used |= CV_INST; break;
         /* a candidate's instance-space ray is staged with it */
         case nir_ray_query_value_intersection_object_ray_origin:
         case nir_ray_query_value_intersection_object_ray_direction:
                                       used |= committed ? CV_INST : CV_ORAY; break;
         case nir_ray_query_value_intersection_candidate_aabb_opaque:
                                                                used |= CV_GEOM; break;
         case nir_ray_query_value_intersection_triangle_vertex_positions:
                                                                used |= CV_INST | CV_PRIM; break;
         default: break;
         }
      }
   }
   return used;
}

/* The query an rq_* intrinsic names. */
static nir_variable *
rq_query_of(nir_intrinsic_instr *in, nir_def **index)
{
   nir_deref_instr *d = nir_src_as_deref(in->src[0]);
   *index = NULL;
   if (d->deref_type == nir_deref_type_array) {
      *index = d->arr.index.ssa;
      d = nir_deref_instr_parent(d);
   }
   return d->deref_type == nir_deref_type_var ? d->var : NULL;
}

/* The query variable an rq_* instruction names, as its bit in vars[] (0 for
 * one past the first 32). */
static uint32_t
rq_var_bit(nir_instr *instr, nir_variable **vars, unsigned nvars)
{
   if (instr->type != nir_instr_type_intrinsic ||
       !nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic))
      return 0;
   nir_def *index;
   nir_variable *var = rq_query_of(nir_instr_as_intrinsic(instr), &index);
   for (unsigned i = 0; i < nvars; i++) {
      if (vars[i] == var)
         return 1u << i;
   }
   return 0;
}

/* Whether the instruction initializes the whole of its query variable anew:
 * initializing one element of an array leaves the others' traces to be read. */
static bool
rq_kills(nir_instr *instr)
{
   nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
   if (in->intrinsic != nir_intrinsic_rq_initialize)
      return false;
   nir_def *index;
   nir_variable *var = rq_query_of(in, &index);
   return var && (!glsl_type_is_array(var->type) || glsl_get_aoa_size(var->type) == 1);
}

/* The queries some path from the start of `block` reads before initializing
 * them anew, given those live at its end. */
static uint32_t
rq_live_in(nir_block *block, uint32_t live, nir_variable **vars, unsigned nvars)
{
   nir_foreach_instr_reverse(instr, block) {
      uint32_t v = rq_var_bit(instr, vars, nvars);
      if (!v)
         continue;
      if (rq_kills(instr))
         live &= ~v;
      else if (nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_rq_initialize)
         live |= v;
   }
   return live;
}

/* Per block, the queries some path from its end reads (an rq_* other than an
 * initialization) before initializing them anew. */
static uint32_t *
rq_live_out(void *mem, nir_function_impl *impl, nir_variable **vars, unsigned nvars)
{
   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned nb = impl->num_blocks;
   uint32_t *live_out = rzalloc_array(mem, uint32_t, nb);
   for (bool changed = true; changed;) {
      changed = false;
      nir_foreach_block_reverse(block, impl) {
         uint32_t out = 0;
         for (unsigned j = 0; j < 2; j++) {
            nir_block *succ = block->successors[j];
            if (succ && succ->index < nb)
               out |= rq_live_in(succ, live_out[succ->index], vars, nvars);
         }
         if (out != live_out[block->index]) {
            live_out[block->index] = out;
            changed = true;
         }
      }
   }
   return live_out;
}

/* Where a query stops being read on one way out of a block but not on the
 * other -- a branch whose other side reads it on -- nothing on that side
 * would drain it: give the side a read of its own at its start, which the
 * lowering drains after (rq_last_uses). */
static void
rq_mark_branch_deaths(nir_function_impl *impl, nir_variable **vars, unsigned nvars)
{
   void *mem = ralloc_context(NULL);
   uint32_t *live_out = rq_live_out(mem, impl, vars, nvars);
   const unsigned nb = impl->num_blocks;
   uint32_t *dies = rzalloc_array(mem, uint32_t, nb);
   nir_block **blocks = rzalloc_array(mem, nir_block *, nb);
   nir_foreach_block(block, impl) {
      blocks[block->index] = block;
      for (unsigned j = 0; j < 2; j++) {
         nir_block *succ = block->successors[j];
         if (succ && succ->index < nb)
            dies[succ->index] |= live_out[block->index] &
                                 ~rq_live_in(succ, live_out[succ->index], vars, nvars);
      }
   }
   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   for (unsigned i = 0; i < nb; i++) {
      if (!dies[i])
         continue;
      b.cursor = nir_after_phis(blocks[i]);
      u_foreach_bit(v, dies[i]) {
         nir_deref_instr *d = nir_build_deref_var(&b, vars[v]);
         if (glsl_type_is_array(vars[v]->type))
            d = nir_build_deref_array_imm(&b, d, 0);
         nir_rq_load(&b, 1, 32, &d->def, .ray_query_value = nir_ray_query_value_intersection_type,
                     .committed = true, .column = 0);
      }
      progress = true;
   }
   ralloc_free(mem);
   nir_progress(progress, impl, nir_metadata_control_flow);
}

/* The rq_* instructions after which no path reads their query again before it
 * is initialized anew: the trace it may hold there can be drained, nothing
 * reads it. A set of the instructions; queries are numbered in vars[]. */
static struct set *
rq_last_uses(void *mem, nir_function_impl *impl, nir_variable **vars, unsigned nvars)
{
   struct set *last = _mesa_pointer_set_create(mem);
   uint32_t *live_out = rq_live_out(mem, impl, vars, nvars);
   nir_foreach_block(block, impl) {
      uint32_t l = live_out[block->index];
      nir_foreach_instr_reverse(instr, block) {
         uint32_t v = rq_var_bit(instr, vars, nvars);
         if (!v)
            continue;
         if (!(l & v))
            _mesa_set_add(last, instr);
         if (rq_kills(instr))
            l &= ~v;
         else if (nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_rq_initialize)
            l |= v;
      }
   }
   return last;
}

/* The ray-query variables of the shader, at most 32 of them. */
static unsigned
rq_query_vars(nir_shader *shader, nir_function_impl *impl, nir_variable **vars)
{
   unsigned n = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query && n < 32)
         vars[n++] = var;
   }
   nir_foreach_function_temp_variable(var, impl) {
      if (var->data.ray_query && n < 32)
         vars[n++] = var;
   }
   return n;
}

/* Drain every query still open when the shader ends. */
static void
drain_at_end(nir_builder *b, struct rq_ctx *c, nir_function_impl *impl)
{
   b->cursor = nir_after_impl(impl);
   util_dynarray_foreach(&c->states, struct rq_state *, sp) {
      struct rq_state *s = *sp;
      unsigned len = s->status.array_length;
      for (unsigned i = 0; i < len; i++)
         drain(b, c, nir_imm_int(b, i), s);
   }
}

static nir_loop *
innermost_loop(nir_instr *instr)
{
   for (nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

bool
vp_nir_ray_query_in_candidate_loop(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   struct set *cand_loops = _mesa_pointer_set_create(NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_vortex_rt_continue)
            continue;
         nir_loop *loop = innermost_loop(instr);
         if (loop)
            _mesa_set_add(cand_loops, loop);
      }
   }

   bool nested = false;
   if (cand_loops->entries) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                !nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic))
               continue;
            for (nir_cf_node *n = block->cf_node.parent; n && !nested; n = n->parent)
               nested = n->type == nir_cf_node_loop && _mesa_set_search(cand_loops, n);
            if (nested)
               break;
         }
         if (nested)
            break;
      }
   }
   _mesa_set_destroy(cand_loops, NULL);
   return nested;
}

/* How many traces one warp may hold open at once.
 *
 * A trace is issued where a query is initialized, so each rq_initialize is a
 * "site", one bit of a mask; a mask is the set of sites whose trace the lanes
 * may hold at a point, and a state is the set of masks the paths there can
 * produce. The warp runs both sides of a divergent branch, one after the
 * other, so what one side's lanes hold stays held while the other runs:
 * a divergent region is walked from nothing, under the traces the rest of the
 * warp holds ("hold"). A trace closes where every lane holding it has run its
 * query to the end -- a loop left through a break taken only once a
 * rayQueryProceedEXT of that query has failed -- or initializes the query
 * again, which drains it. A site a lane subset may run again while the trace
 * it issued before is still open has no bound, and the shader is refused. */
#define RQ_MAX_SITES   64
/* a set of sites, one bit each */
typedef uint64_t rq_mask_t;
#define RQ_BIT(i) (UINT64_C(1) << (i))
#define RQ_PATH_SETS   32

/* The sets of traces the lanes may hold, one per path. A path a break made
 * also knows the condition of the branch it broke from (fc, true on the side
 * fv): a later branch on the same value sends all of its lanes one way. */
struct rq_paths {
   unsigned n;
   rq_mask_t m[RQ_PATH_SETS];
   nir_def *fc[RQ_PATH_SETS];
   bool fv[RQ_PATH_SETS];
};

struct rq_site {
   nir_intrinsic_instr *init;
   nir_variable *var;
   nir_def *index;   /* the array index, NULL for a whole variable */
   /* traces the site may hold open at once: one, or the array's length when
    * a loop runs it for another element while the last one's is open */
   unsigned weight;
   uint32_t var_bit;   /* its query in rq_count::live_out's numbering */
};

struct rq_count;
static unsigned rq_weight(const struct rq_count *k, rq_mask_t mask);

struct rq_count {
   struct rq_site site[RQ_MAX_SITES];
   unsigned num_sites;
   /* the rq_* instructions after which their query is drained (rq_last_uses) */
   struct set *last_uses;
   /* per block, the queries read after it (rq_live_out): no lane holds a
    * trace of any other there, each was drained where it stopped being read */
   uint32_t *live_out;
   nir_variable **vars;   /* the query variables, numbered for live_out */
   unsigned nvars;
   /* sites are the proceeds, the first of which traces
    * (vp_nir_lower_ray_tracing_to_rtu lazily): lanes running one again have
    * their trace issued already */
   bool lazy;
   unsigned max;
   bool unbounded;
   bool reweighed;   /* a site's weight grew: walk again */
   rq_mask_t ret;   /* traces lanes that have returned still hold */
   /* traces lanes that left an enclosing divergent loop hold while the rest
    * of the warp goes round it */
   rq_mask_t left;
   /* lazily, sites a lane subset issued (one side of a divergent branch, or
    * taken out of a divergent loop): another proceed of the query by lanes
    * that did not issue it traces anew, so it does not end the trace */
   rq_mask_t partial;
};

static unsigned
rq_weight(const struct rq_count *k, rq_mask_t mask)
{
   unsigned n = 0;
   u_foreach_bit64(i, mask)
      n += k->site[i].weight;
   return n;
}

static bool
cf_in_loop(nir_block *block, nir_loop *loop)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

/* The loop initializes the query variable somewhere inside it. */
static bool
rq_inits_in_loop(nir_variable *var, nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_rq_initialize)
            continue;
         nir_def *index;
         if (rq_query_of(nir_instr_as_intrinsic(instr), &index) == var)
            return true;
      }
   }
   return false;
}

/* The value is computed inside the loop, so it may differ each time round (a
 * constant placed there does not). */
static bool
rq_def_in_loop(nir_def *def, nir_loop *loop)
{
   return def->parent_instr->type != nir_instr_type_load_const &&
          cf_in_loop(def->parent_instr->block, loop);
}

struct rq_loop_ctx {
   nir_loop *nl;
   bool divergent;
   struct rq_paths brk, cont;
   rq_mask_t sites;       /* sites inside the loop */
   rq_mask_t div_sites;   /* ... that a lane subset may reach alone */
   rq_mask_t left;        /* traces lanes took out of a divergent loop */
   uint32_t init_vars;    /* queries initialized inside it */
   uint32_t div_init_vars;   /* ... by a lane subset (in divergent control flow) */
};

/* Path i of a covers a path holding m with the condition fc: it holds no
 * fewer traces and knows no more. */
static bool
rq_path_covers(const struct rq_paths *a, unsigned i, rq_mask_t m, nir_def *fc, bool fv)
{
   return (a->m[i] | m) == a->m[i] && (!a->fc[i] || (a->fc[i] == fc && a->fv[i] == fv));
}

static bool
rq_paths_add_f(struct rq_paths *p, rq_mask_t m, nir_def *fc, bool fv)
{
   for (unsigned i = 0; i < p->n; i++) {
      if (rq_path_covers(p, i, m, fc, fv))
         return false;
   }
   if (p->n == RQ_PATH_SETS) {
      /* Too many paths to keep apart: merging them only overcounts. */
      for (unsigned i = 1; i < p->n; i++)
         p->m[0] |= p->m[i];
      p->fc[0] = NULL;
      p->n = 1;
   }
   p->m[p->n] = m;
   p->fc[p->n] = fc;
   p->fv[p->n] = fv;
   p->n++;
   return true;
}

static bool
rq_paths_add(struct rq_paths *p, rq_mask_t m)
{
   return rq_paths_add_f(p, m, NULL, false);
}

static void
rq_paths_merge(struct rq_paths *dst, const struct rq_paths *src)
{
   for (unsigned i = 0; i < src->n; i++)
      rq_paths_add_f(dst, src->m[i], src->fc[i], src->fv[i]);
}

static rq_mask_t
rq_paths_union(const struct rq_paths *p)
{
   rq_mask_t u = 0;
   for (unsigned i = 0; i < p->n; i++)
      u |= p->m[i];
   return u;
}

static bool
rq_paths_covers(const struct rq_paths *a, const struct rq_paths *b)
{
   for (unsigned i = 0; i < b->n; i++) {
      bool found = false;
      for (unsigned j = 0; j < a->n && !found; j++)
         found = rq_path_covers(a, j, b->m[i], b->fc[i], b->fv[i]);
      if (!found)
         return false;
   }
   return true;
}

/* The block may run with only part of the warp that entered the shader:
 * under a divergent branch, or in a loop the lanes leave at different times. */
static bool
rq_in_divergent_cf(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_if &&
          nir_src_is_divergent(&nir_cf_node_as_if(n)->condition))
         return true;
      if (n->type == nir_cf_node_loop && nir_loop_is_divergent(nir_cf_node_as_loop(n)))
         return true;
   }
   return false;
}

static bool
rq_same_query(nir_variable *va, nir_def *ia, nir_variable *vb, nir_def *ib)
{
   if (!va || va != vb)
      return false;
   if (!ia || !ib)
      return ia == ib;
   if (ia == ib)
      return true;
   return nir_scalar_is_const(nir_get_scalar(ia, 0)) &&
          nir_scalar_is_const(nir_get_scalar(ib, 0)) &&
          nir_scalar_as_uint(nir_get_scalar(ia, 0)) ==
          nir_scalar_as_uint(nir_get_scalar(ib, 0));
}

static rq_mask_t
rq_sites_of(const struct rq_count *k, nir_variable *var, nir_def *index)
{
   rq_mask_t m = 0;
   for (unsigned i = 0; i < k->num_sites; i++) {
      if (rq_same_query(k->site[i].var, k->site[i].index, var, index))
         m |= RQ_BIT(i);
   }
   return m;
}

#define RQ_ALL_SITES UINT64_MAX

/* The sites whose traces are closed whenever the boolean v equals pol: v is
 * built of rayQueryProceedEXT results (false once a query's walk has ended),
 * constants, inot / ior / iand, and phis of such values. A constant that never
 * takes pol, or a phi met again round a loop, closes everything (that case
 * never happens, or is decided by the other way into the phi). A value a phi
 * takes from one side of the if it joins comes with that side's condition. */
static rq_mask_t
rq_closed_when(const struct rq_count *k, nir_def *v, bool pol, nir_phi_instr **seen,
               unsigned depth)
{
   if (depth > 16)
      return 0;
   nir_instr *pi = v->parent_instr;
   switch (pi->type) {
   case nir_instr_type_load_const:
      return (nir_instr_as_load_const(pi)->value[0].b != pol) ? RQ_ALL_SITES : 0;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(pi);
      if (in->intrinsic != nir_intrinsic_rq_proceed || pol)
         return 0;
      nir_def *index;
      nir_variable *var = rq_query_of(in, &index);
      return rq_sites_of(k, var, index);
   }
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(pi);
      if (alu->def.num_components != 1)
         return 0;
      switch (alu->op) {
      case nir_op_inot:
         return rq_closed_when(k, alu->src[0].src.ssa, !pol, seen, depth + 1);
      case nir_op_ior:
      case nir_op_iand: {
         rq_mask_t x = rq_closed_when(k, alu->src[0].src.ssa, pol, seen, depth + 1);
         rq_mask_t y = rq_closed_when(k, alu->src[1].src.ssa, pol, seen, depth + 1);
         /* ior false / iand true: both operands are; otherwise either */
         return ((alu->op == nir_op_ior) == !pol) ? (x | y) : (x & y);
      }
      default:
         return 0;
      }
   }
   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(pi);
      for (unsigned i = 0; i < depth; i++) {
         if (seen[i] == phi)
            return RQ_ALL_SITES;
      }
      seen[depth] = phi;
      /* a phi joining an if: the value from one side also comes with the
       * branch condition taking that side */
      nir_cf_node *prev = nir_cf_node_prev(&pi->block->cf_node);
      nir_if *nif = (prev && prev->type == nir_cf_node_if) ? nir_cf_node_as_if(prev) : NULL;
      rq_mask_t m = RQ_ALL_SITES;
      nir_foreach_phi_src(src, phi) {
         rq_mask_t c = rq_closed_when(k, src->src.ssa, pol, seen, depth + 1);
         if (nif && src->pred == nir_if_last_then_block(nif))
            c |= rq_closed_when(k, nif->condition.ssa, true, seen, depth + 1);
         else if (nif && src->pred == nir_if_last_else_block(nif))
            c |= rq_closed_when(k, nif->condition.ssa, false, seen, depth + 1);
         m &= c;
      }
      seen[depth] = NULL;
      return m;
   }
   default:
      return 0;
   }
}

/* The sites whose traces a path leaving the loop through a break taken where
 * cond is side has closed. A query initialized inside the loop may have
 * traced again since the proceed that ended its last trace. */
static rq_mask_t
rq_break_closes(const struct rq_count *k, nir_loop *loop, nir_def *cond, bool side)
{
   if (!cond)
      return 0;
   nir_phi_instr *seen[17] = { NULL };
   rq_mask_t m = rq_closed_when(k, cond, side, seen, 0);
   for (unsigned i = 0; i < k->num_sites; i++) {
      /* lazily, a proceed inside the loop traces again only once its query
       * is initialized again */
      if (k->lazy ? rq_inits_in_loop(k->site[i].var, loop)
                  : cf_in_loop(k->site[i].init->instr.block, loop))
         m &= ~RQ_BIT(i);
   }
   return m & BITFIELD64_MASK(k->num_sites);
}

/* Two definitions compute the same value: the same instruction on the same
 * values, which need not have been merged (one may be inside a loop the other
 * follows). */
static bool
rq_same_value(nir_def *a, nir_def *b, unsigned depth)
{
   if (a == b)
      return true;
   if (depth > 8 || a->num_components != b->num_components || a->bit_size != b->bit_size)
      return false;
   nir_instr *ia = a->parent_instr, *ib = b->parent_instr;
   if (ia->type != ib->type)
      return false;
   if (ia->type == nir_instr_type_load_const)
      return nir_instrs_equal(ia, ib);
   if (ia->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *x = nir_instr_as_alu(ia), *y = nir_instr_as_alu(ib);
   if (x->op != y->op)
      return false;
   for (unsigned i = 0; i < nir_op_infos[x->op].num_inputs; i++) {
      if (memcmp(x->src[i].swizzle, y->src[i].swizzle, sizeof(x->src[i].swizzle)) ||
          !rq_same_value(x->src[i].src.ssa, y->src[i].src.ssa, depth + 1))
         return false;
   }
   return true;
}

/* The side of a branch on `cond` that path i's lanes all take: 1 then, 0 else,
 * -1 unknown. */
static int
rq_path_side(const struct rq_paths *p, unsigned i, nir_def *cond)
{
   if (!p->fc[i] || !rq_same_value(p->fc[i], cond, 0))
      return -1;
   return p->fv[i] ? 1 : 0;
}

static void
rq_walk(struct rq_count *k, struct exec_list *list, struct rq_paths *st,
        rq_mask_t hold, rq_mask_t base, bool div, struct rq_loop_ctx *loop,
        nir_def *cond, bool side);

/* Lazily, sites a lane subset issued: walk again if that is news. */
static void
rq_mark_partial(struct rq_count *k, rq_mask_t m)
{
   if (!k->lazy || !(m & ~k->partial))
      return;
   k->partial |= m;
   k->reweighed = true;
}

static void
rq_walk_loop(struct rq_count *k, nir_loop *loop, struct rq_paths *st,
             rq_mask_t hold, bool div, struct rq_loop_ctx *outer)
{
   const bool divergent = nir_loop_is_divergent(loop);
   struct rq_paths in = *st, cur = *st;
   struct rq_loop_ctx ctx;
   /* Lanes leave a divergent loop at different times and keep what they
    * hold while the others go round: what they took out is held by the warp
    * for the rest of the loop, and all of it together at its exit. */
   const rq_mask_t left_outer = k->left;
   rq_mask_t left = 0;
   for (unsigned iter = 0;; iter++) {
      memset(&ctx, 0, sizeof(ctx));
      ctx.nl = loop;
      ctx.divergent = divergent;
      struct rq_paths body = { 0 };
      rq_mask_t lanes = rq_paths_union(&cur);
      if (divergent) {
         /* lanes leave and go round at different times: the body is one
          * subset's, under what the others hold */
         k->left = left_outer | left;
         body.n = 1;
         rq_walk(k, &loop->body, &body, hold | lanes, lanes, false, &ctx, NULL, false);
      } else {
         body = cur;
         rq_walk(k, &loop->body, &body, hold, 0, false, &ctx, NULL, false);
      }
      struct rq_paths back = body;
      rq_paths_merge(&back, &ctx.cont);
      /* a trace a subset may issue again while it is open; lazily, only
       * lanes that did not reach the proceed with the rest issue there, or
       * that initialized its query again inside the loop */
      rq_mask_t again = divergent && !k->lazy ? ctx.sites : ctx.div_sites;
      if (k->lazy) {
         /* every lane initializes it again each time round a uniform loop
          * (draining its trace), unless only some of them do */
         const uint32_t reinit = divergent ? ctx.init_vars : ctx.div_init_vars;
         u_foreach_bit64(i, ctx.sites) {
            if (k->site[i].var_bit & reinit)
               again |= RQ_BIT(i);
         }
      }
      rq_mask_t survive = rq_paths_union(&back);
      if (survive & again)
         k->unbounded = true;
      /* a trace taken out of the loop by lanes leaving it while the others
       * may issue it again */
      const rq_mask_t left_new = left | ctx.left;
      if (left_new & again)
         k->unbounded = true;
      /* a site the loop runs for another array element each time round, while
       * the last element's trace is open, holds one trace per element */
      u_foreach_bit64(i, survive & ctx.sites) {
         struct rq_site *site = &k->site[i];
         if (!site->index || !rq_def_in_loop(site->index, loop))
            continue;
         unsigned len = glsl_type_is_array(site->var->type) ? glsl_get_aoa_size(site->var->type) : 0;
         if (len == 0) {
            k->unbounded = true;
         } else if (site->weight < len) {
            site->weight = len;
            k->reweighed = true;
         }
      }
      /* the next round starts from the entry and from what went round (lanes
       * going round keep holding a lazy trace they issued) */
      struct rq_paths next = in;
      rq_paths_merge(&next, &back);
      const bool settled = rq_paths_covers(&cur, &next) && left_new == left;
      left = left_new;
      if (settled || k->unbounded || iter == 64) {
         if (iter == 64)
            k->unbounded = true;
         break;
      }
      cur = next;
   }
   k->left = left_outer;
   if (outer) {
      outer->sites |= ctx.sites;
      outer->div_sites |= ctx.div_sites | (div || (divergent && !k->lazy) ? ctx.sites : 0);
      outer->init_vars |= ctx.init_vars;
      outer->div_init_vars |= ctx.div_init_vars | (div || divergent ? ctx.init_vars : 0);
   }
   st->n = 0;
   if (divergent) {
      /* every lane leaves through one of the breaks, holding what it took */
      if (ctx.brk.n)
         rq_paths_add(st, left);
      rq_mark_partial(k, left & ctx.sites);
      return;
   }
   for (unsigned i = 0; i < ctx.brk.n; i++) {
      rq_mask_t closes = rq_break_closes(k, loop, ctx.brk.fc[i], ctx.brk.fv[i]);
      rq_paths_add_f(st, ctx.brk.m[i] & ~closes, ctx.brk.fc[i], ctx.brk.fv[i]);
   }
}

static void
rq_walk(struct rq_count *k, struct exec_list *list, struct rq_paths *st,
        rq_mask_t hold, rq_mask_t base, bool div, struct rq_loop_ctx *loop,
        nir_def *cond, bool side)
{
   foreach_list_typed(nir_cf_node, n, node, list) {
      switch (n->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(n)) {
            /* the query's last use drains it (vp_nir_lower_ray_tracing_to_rtu) */
            rq_mask_t drained = 0;
            if (_mesa_set_search(k->last_uses, instr)) {
               nir_def *index;
               nir_variable *var = rq_query_of(nir_instr_as_intrinsic(instr), &index);
               for (unsigned i = 0; i < k->num_sites; i++) {
                  if (k->site[i].var == var)
                     drained |= RQ_BIT(i);
               }
            }
            if (k->lazy && instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_rq_initialize) {
               /* initializing drains the query's trace and issues none */
               nir_def *index;
               nir_variable *var = rq_query_of(nir_instr_as_intrinsic(instr), &index);
               rq_mask_t same = rq_sites_of(k, var, index);
               for (unsigned i = 0; i < st->n; i++)
                  st->m[i] &= ~(same | drained);
               if (loop) {
                  loop->init_vars |= rq_var_bit(instr, k->vars, k->nvars);
                  if (div)
                     loop->div_init_vars |= rq_var_bit(instr, k->vars, k->nvars);
               }
            } else if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                (k->lazy ? nir_intrinsic_rq_proceed : nir_intrinsic_rq_initialize)) {
               rq_mask_t bit = 0, same = 0;
               for (unsigned i = 0; i < k->num_sites; i++) {
                  if (k->site[i].init == nir_instr_as_intrinsic(instr))
                     bit = RQ_BIT(i);
               }
               /* initializing a query drains the trace its lanes still hold
                * for it (lower_initialize); lazily, a proceed goes on with the
                * trace its lanes issued at another proceed of the query, held
                * by the lanes here and by those elsewhere (hold) alike, but
                * not with one a lane subset issued */
               if (bit) {
                  const struct rq_site *self = &k->site[__builtin_ctzll(bit)];
                  same = rq_sites_of(k, self->var, self->index);
                  if (k->lazy)
                     same &= ~k->partial | bit;
               }
               const rq_mask_t held = k->lazy ? hold & ~(same & ~bit) : hold;
               for (unsigned i = 0; i < st->n; i++) {
                  st->m[i] = (st->m[i] & ~same) | bit;
                  k->max = MAX2(k->max, rq_weight(k, st->m[i] | held | k->ret | k->left));
                  st->m[i] &= ~drained;
               }
               if (loop) {
                  loop->sites |= bit;
                  /* lanes that went round early reach a proceed later */
                  if (div || (k->lazy && loop->cont.n))
                     loop->div_sites |= bit;
               }
            } else if (drained) {
               for (unsigned i = 0; i < st->n; i++)
                  st->m[i] &= ~drained;
            } else if (instr->type == nir_instr_type_jump) {
               switch (nir_instr_as_jump(instr)->type) {
               case nir_jump_break:
                  for (unsigned i = 0; loop && i < st->n; i++) {
                     rq_paths_add_f(&loop->brk, st->m[i] | base, cond, side);
                     if (loop->divergent) {
                        const rq_mask_t took = (st->m[i] | base) &
                                               ~rq_break_closes(k, loop->nl, cond, side);
                        loop->left |= took;
                        k->left |= took;
                     }
                  }
                  break;
               case nir_jump_continue:
                  for (unsigned i = 0; loop && i < st->n; i++)
                     rq_paths_add(&loop->cont, st->m[i] | base);
                  break;
               default:
                  k->ret |= rq_paths_union(st) | base | hold;
                  break;
               }
               st->n = 0;
            }
         }
         {
            uint32_t live = k->live_out[nir_cf_node_as_block(n)->index];
            rq_mask_t keep = 0;
            for (unsigned i = 0; i < k->num_sites; i++) {
               if (k->site[i].var_bit & live)
                  keep |= RQ_BIT(i);
            }
            for (unsigned i = 0; i < st->n; i++)
               st->m[i] &= keep;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(n);
         nir_def *c = nif->condition.ssa;
         /* a value computed in a loop the lanes left at different times
          * differs between them where it is used after it */
         const bool c_div = nir_src_is_divergent(&nif->condition);
         /* a path whose lanes all take one side runs only that side */
         struct rq_paths fr = { 0 }, out = { 0 };
         for (unsigned i = 0; i < st->n; i++) {
            int to = rq_path_side(st, i, c);
            if (to < 0) {
               rq_paths_add_f(&fr, st->m[i], st->fc[i], st->fv[i]);
               continue;
            }
            struct rq_paths one = { 0 };
            rq_paths_add_f(&one, st->m[i], st->fc[i], st->fv[i]);
            rq_walk(k, to ? &nif->then_list : &nif->else_list, &one, hold, base,
                    div || c_div, loop, c, to);
            rq_paths_merge(&out, &one);
         }
         if (!c_div) {
            struct rq_paths t = fr, e = fr;
            rq_walk(k, &nif->then_list, &t, hold, base, div, loop, c, true);
            rq_walk(k, &nif->else_list, &e, hold, base, div, loop, c, false);
            rq_paths_merge(&out, &t);
            rq_paths_merge(&out, &e);
         } else if (fr.n) {
            /* both sides run, one after the other */
            rq_mask_t u = rq_paths_union(&fr);
            struct rq_paths t = { .n = 1 }, e = { .n = 1 }, t2 = { .n = 1 };
            rq_walk(k, &nif->then_list, &t, hold | u, base | u, true, loop, c, true);
            rq_mark_partial(k, rq_paths_union(&t) & ~u);
            rq_walk(k, &nif->else_list, &e, hold | u | rq_paths_union(&t), base | u, true, loop, c, false);
            rq_mark_partial(k, rq_paths_union(&e) & ~u);
            rq_walk(k, &nif->then_list, &t2, hold | u | rq_paths_union(&e), base | u, true, loop, c, true);
            rq_mark_partial(k, rq_paths_union(&t2) & ~u);
            /* a side every lane of which left the region adds no path */
            if (t.n || e.n) {
               for (unsigned i = 0; i < fr.n; i++) {
                  for (unsigned a = 0; a < MAX2(t.n, 1); a++) {
                     for (unsigned b = 0; b < MAX2(e.n, 1); b++) {
                        rq_paths_add(&out, fr.m[i] | (t.n ? t.m[a] : 0) | (e.n ? e.m[b] : 0));
                     }
                  }
               }
            }
         }
         *st = out;
         break;
      }
      case nir_cf_node_loop:
         if (st->n)
            rq_walk_loop(k, nir_cf_node_as_loop(n), st, hold, div, loop);
         break;
      default:
         break;
      }
   }
}

/* The most traces one warp may hold open at once, plus the trace of an
 * any-hit or intersection shader its queries run inside; VP_RTU_TRACES_UNBOUNDED when no
 * bound is known. */
unsigned
vp_nir_rtu_traces_open(nir_shader *shader, bool lazy)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return 0;
   struct rq_count *k = calloc(1, sizeof(*k));
   if (!k)
      return VP_RTU_TRACES_UNBOUNDED;
   nir_variable *vars[32];
   const unsigned nvars = rq_query_vars(shader, impl, vars);
   rq_mark_branch_deaths(impl, vars, nvars);
   void *mem = ralloc_context(NULL);
   k->last_uses = rq_last_uses(mem, impl, vars, nvars);
   k->live_out = rq_live_out(mem, impl, vars, nvars);
   k->vars = vars;
   k->nvars = nvars;
   k->lazy = lazy;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
             (lazy ? nir_intrinsic_rq_proceed : nir_intrinsic_rq_initialize))
            continue;
         /* a null acceleration structure issues no trace */
         nir_src *accel = &nir_instr_as_intrinsic(instr)->src[1];
         if (!lazy && nir_src_is_const(*accel) && nir_src_as_uint(*accel) == 0)
            continue;
         if (k->num_sites == RQ_MAX_SITES) {
            k->unbounded = true;
            break;
         }
         struct rq_site *site = &k->site[k->num_sites++];
         site->init = nir_instr_as_intrinsic(instr);
         site->var = rq_query_of(site->init, &site->index);
         site->weight = 1;
         site->var_bit = rq_var_bit(instr, vars, nvars);
         if (!site->var_bit)
            site->var_bit = ~0u;   /* past the 32 numbered: never taken for drained */
      }
   }
   unsigned n = 0;
   if (k->num_sites && !k->unbounded) {
      nir_divergence_analysis(shader);
      for (unsigned pass = 0; pass < RQ_MAX_SITES + 1; pass++) {
         struct rq_paths st = { .n = 1 };
         k->reweighed = false;
         k->max = 0;
         k->ret = 0;
         k->left = 0;
         rq_walk(k, &impl->body, &st, 0, 0, false, NULL, NULL, false);
         if (!k->reweighed || k->unbounded)
            break;
      }
      n = k->unbounded ? VP_RTU_TRACES_UNBOUNDED : k->max;
   } else if (k->unbounded) {
      n = VP_RTU_TRACES_UNBOUNDED;
   }
   ralloc_free(mem);
   free(k);
   if (n && n != VP_RTU_TRACES_UNBOUNDED && vp_nir_ray_query_in_candidate_loop(shader))
      ++n;
   return n;
}

bool
vp_nir_lower_ray_tracing_to_rtu(nir_shader *shader, bool lazy)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   bool has_rq = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic)) {
            has_rq = true;
            break;
         }
      }
      if (has_rq)
         break;
   }
   if (!has_rq)
      return false;

   struct rq_ctx c = {
      .shader = shader,
      .lazy = lazy,
      .mem = ralloc_context(NULL),
      .committed_used = record_values_used(impl, true),
   };
   /* a confirm commits the candidate's values the committed record holds */
   c.candidate_used = record_values_used(impl, false) | c.committed_used;
   c.queries = _mesa_pointer_hash_table_create(c.mem);
   util_dynarray_init(&c.states, c.mem);

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query)
         rq_state_create(&c, var);
   }
   nir_foreach_function_temp_variable(var, impl) {
      if (var->data.ray_query)
         rq_state_create(&c, var);
   }

   /* A query initialized at more than one point, or where the warp may be
    * split, can hold a different trace in different lanes. Looked at before
    * returns are lowered: lanes that have returned hold nothing. */
   nir_divergence_analysis(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             !nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic))
            continue;
         nir_def *index;
         nir_variable *var = rq_query_of(nir_instr_as_intrinsic(instr), &index);
         struct hash_entry *he = var ? _mesa_hash_table_search(c.queries, var) : NULL;
         if (!he)
            continue;
         struct rq_state *s = he->data;
         /* lanes naming different elements of a query array hold different
          * traces */
         if (index && index->parent_instr->type != nir_instr_type_load_const)
            s->divergent_handle = true;
         if (nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_rq_initialize)
            continue;
         /* a lazy query traces at whichever proceed its lanes reach first */
         if (lazy || ++s->num_inits > 1 || rq_in_divergent_cf(block))
            s->divergent_handle = true;
      }
   }

   /* A query's last use drains its trace, so the warp holds no trace nothing
    * reads (vp_nir_rtu_traces_open counts the same). */
   nir_variable *vars[32];
   const unsigned nvars = rq_query_vars(shader, impl, vars);
   rq_mark_branch_deaths(impl, vars, nvars);
   struct set *last_uses = rq_last_uses(c.mem, impl, vars, nvars);

   /* Every lane reaches the end of the shader, where open queries drain. */
   NIR_PASS(_, shader, nir_lower_returns);

   /* No query owns a trace until it is initialized. */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   util_dynarray_foreach(&c.states, struct rq_state *, sp) {
      struct rq_state *s = *sp;
      for (unsigned i = 0; i < s->status.array_length; i++)
         rq_store(&b, nir_imm_int(&b, i), &s->status, nir_imm_int(&b, VX_RT_STS_DONE_MISS));
   }

   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (!nir_intrinsic_is_ray_query(in->intrinsic))
            continue;

         nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
         nir_def *index = NULL;
         if (deref->deref_type == nir_deref_type_array) {
            index = deref->arr.index.ssa;
            deref = nir_deref_instr_parent(deref);
         }
         assert(deref->deref_type == nir_deref_type_var);
         struct hash_entry *he = _mesa_hash_table_search(c.queries, deref->var);
         assert(he);
         struct rq_state *s = he->data;

         b.cursor = nir_before_instr(instr);
         nir_def *def = NULL;
         switch (in->intrinsic) {
         case nir_intrinsic_rq_initialize:
            lower_initialize(&b, &c, in, index, s);
            break;
         case nir_intrinsic_rq_proceed:
            def = lower_proceed(&b, &c, index, s);
            break;
         case nir_intrinsic_rq_load:
            def = lower_load(&b, in, index, s);
            break;
         case nir_intrinsic_rq_confirm_intersection:
            lower_confirm(&b, &c, index, s);
            break;
         case nir_intrinsic_rq_generate_intersection:
            lower_generate(&b, &c, index, s, in->src[1].ssa);
            break;
         case nir_intrinsic_rq_terminate:
            rq_store(&b, index, &s->terminated, nir_imm_int(&b, 1));
            break;
         default:
            unreachable("unhandled ray-query intrinsic");
         }
         if (_mesa_set_search(last_uses, instr)) {
            for (unsigned i = 0; i < s->status.array_length; i++)
               drain(&b, &c, nir_imm_int(&b, i), s);
         }
         if (def)
            nir_def_rewrite_uses(&in->def, def);
         nir_instr_remove(instr);
      }
   }

   drain_at_end(&b, &c, impl);
   ralloc_free(c.mem);

   nir_progress(true, impl, nir_metadata_none);

   /* The query state is local: lift it to SSA so the translator sees values,
    * and resolve run-time indexing of query arrays into selects. */
   NIR_PASS(_, shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, shader, nir_lower_indirect_derefs, nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, shader, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, shader, nir_opt_dce);
   return true;
}
