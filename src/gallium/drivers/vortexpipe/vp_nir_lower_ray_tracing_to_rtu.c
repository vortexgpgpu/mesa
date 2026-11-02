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
 * and this pass rewrites them into the RTU vendor intrinsics (vortex_rt_wtrace / wait / continue /
 * get), which vp_nir_to_llvm emits as CUSTOM1 ops.
 *
 * The model is the RTU's candidate-return protocol, which is the shape of
 * rayQueryProceedEXT: the first proceed issues the ray, every later one hands
 * back the verdict on the candidate the previous one returned, and each ends by
 * blocking on the trace handle. Opaque hits are committed by the RTU itself;
 * non-opaque triangles and procedural boxes come back as candidates.
 *
 * Every rayQueryEXT variable (or array element, with run-time indexing) gets
 * its own state: the staged ray, the trace handle and status, the verdict for
 * the candidate in hand, and a committed record. The committed record is
 * filled from the shader's own confirm / generate while traversal runs, and
 * from the RTU's terminal record when it ends, so committed values survive a
 * later trace that reuses the warp's hit window. Candidate values are read
 * from the window, which holds the candidate until the next proceed.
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

/* A status value no RTU code takes -- above the codes, below the error range:
 * initialized, not traced yet. */
#define RQ_STS_IDLE 0x40u

/* Ray flags the RTU takes from the query; the bits above are the RTU's own
 * callback enables, never the application's. */
#define RQ_RAY_FLAGS_MASK 0x3ffu

/* lavapipe's lvp_bvh_instance_node, which vp_transcode_as places for each
 * instance ID just below the scene base (VP_RTU_INST_TABLE_STRIDE apart). */
#define LVP_INST_SBTFLAGS_OFF 12
#define LVP_INST_WTO_OFF      16
#define LVP_INST_OTW_OFF      72

struct rq_var {
   nir_variable *var;
   unsigned array_length;
};

struct rq_state {
   struct rq_var scene, flags, cull, origin, dir, tmin, tmax;
   struct rq_var handle, status, action, gen_t;
   /* committed record */
   struct rq_var c_kind, c_t, c_u, c_v, c_prim, c_geom, c_inst, c_custom;
};

/* Committed values the shader reads; only those are captured. */
enum {
   CV_T      = 1 << 0,
   CV_BARY   = 1 << 1,
   CV_PRIM   = 1 << 2,
   CV_GEOM   = 1 << 3,
   CV_INST   = 1 << 4,
   CV_CUSTOM = 1 << 5,
};

struct rq_ctx {
   nir_shader *shader;
   void *mem;
   struct hash_table *queries;   /* nir_variable * -> struct rq_state * */
   unsigned committed_used;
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
   s->cull       = rq_var_create(c, len, u, n, "cull");
   s->origin     = rq_var_create(c, len, v3, n, "origin");
   s->dir        = rq_var_create(c, len, v3, n, "dir");
   s->tmin       = rq_var_create(c, len, f, n, "tmin");
   s->tmax       = rq_var_create(c, len, f, n, "tmax");
   s->handle     = rq_var_create(c, len, u, n, "handle");
   s->status     = rq_var_create(c, len, u, n, "status");
   s->action     = rq_var_create(c, len, u, n, "action");
   s->gen_t      = rq_var_create(c, len, f, n, "gen_t");
   s->c_kind     = rq_var_create(c, len, u, n, "c_kind");
   s->c_t        = rq_var_create(c, len, f, n, "c_t");
   s->c_u        = rq_var_create(c, len, f, n, "c_u");
   s->c_v        = rq_var_create(c, len, f, n, "c_v");
   s->c_prim     = rq_var_create(c, len, u, n, "c_prim");
   s->c_geom     = rq_var_create(c, len, u, n, "c_geom");
   s->c_inst     = rq_var_create(c, len, u, n, "c_inst");
   s->c_custom   = rq_var_create(c, len, u, n, "c_custom");
   _mesa_hash_table_insert(c->queries, query, s);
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

/* The trace is open: the lane holds a candidate, or rides along while other
 * lanes of its trace do (PENDING), and must answer before the RTU goes on. */
static nir_def *
sts_is_open(nir_builder *b, nir_def *status)
{
   return nir_ior(b, sts_has_candidate(b, status),
                     nir_ieq_imm(b, status, VX_RT_STS_PENDING));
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

/* Fill the committed record from the candidate the window holds. */
static void
commit_candidate(nir_builder *b, struct rq_ctx *c, nir_def *index,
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
      commit_candidate(b, c, index, s, status, kind, rt_get(b, VX_RT_HIT_T, status));
   }
   nir_push_else(b, NULL);
   {
      rq_store(b, index, &s->c_kind, nir_imm_int(b, RQ_COMMITTED_NONE));
   }
   nir_pop_if(b, NULL);
}

/* Settle a lane that rides along in a batch with nothing of its own to answer
 * (PENDING): the batch is answered with IGNORE, which the RTU applies to no
 * candidate of this lane, until the lane holds one or its trace has ended. */
static nir_def *
settle(nir_builder *b, nir_def *index, struct rq_state *s, nir_def *status)
{
   nir_variable *st = nir_local_variable_create(b->impl, glsl_uint_type(), "rq_settle");
   nir_store_var(b, st, status, 0x1);
   nir_push_loop(b);
   {
      nir_def *cur = nir_load_var(b, st);
      nir_break_if(b, nir_ine_imm(b, cur, VX_RT_STS_PENDING));
      nir_vortex_rt_continue(b, nir_imm_int(b, VX_RT_CB_IGNORE),
                             rt_get(b, VX_RT_HIT_T, cur), nir_imm_int(b, 0));
      nir_store_var(b, st, nir_vortex_rt_wait(b, 32, rq_load(b, index, &s->handle)), 0x1);
   }
   nir_pop_loop(b, NULL);
   return nir_load_var(b, st);
}

/* End an open trace: ABORT drops the candidate in hand and stops traversal. The
 * status the query last saw may be stale -- a lane that left its proceed loop
 * with a candidate had it ABORTed by the next CONTINUE of the lanes that stayed
 * -- so the lane's live status is read from the window, which holds this
 * query's record: at most one trace is open per invocation. A lane whose
 * candidate a later batch delivers answers again, so this loops until the
 * trace is closed; the record it ends with is the committed one. */
static void
drain(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   nir_push_if(b, sts_is_open(b, rq_load(b, index, &s->status)));
   {
      nir_push_loop(b);
      {
         nir_def *live = rt_get(b, VX_RT_STATUS, rq_load(b, index, &s->status));
         rq_store(b, index, &s->status, live);
         nir_break_if(b, nir_inot(b, sts_is_open(b, live)));
         nir_vortex_rt_continue(b, nir_imm_int(b, VX_RT_CB_ABORT),
                                rt_get(b, VX_RT_HIT_T, live), nir_imm_int(b, 0));
         rq_store(b, index, &s->status,
                  nir_vortex_rt_wait(b, 32, rq_load(b, index, &s->handle)));
      }
      nir_pop_loop(b, NULL);
      capture_terminal(b, c, index, s, rq_load(b, index, &s->status));
   }
   nir_pop_if(b, NULL);
}

/* Before a query traces, close every other open query of the invocation: the
 * RTU stages one returned candidate per warp, so only one trace may be open.
 * (Shaders that keep two open at once are refused before this runs:
 * vp_nir_ray_queries_interleave.) */
static void
drain_others(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *self)
{
   hash_table_foreach(c->queries, entry) {
      struct rq_state *o = entry->data;
      for (unsigned j = 0; j < o->status.array_length; j++) {
         nir_def *jj = nir_imm_int(b, j);
         if (o != self) {
            drain(b, c, jj, o);
         } else if (o->status.array_length > 1) {
            nir_push_if(b, nir_ine(b, jj, index));
            drain(b, c, jj, o);
            nir_pop_if(b, NULL);
         }
      }
   }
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
   rq_store(b, index, &s->scene, nir_u2u64(b, accel));
   rq_store(b, index, &s->flags,
            nir_iand_imm(b, nir_u2u32(b, in->src[2].ssa), RQ_RAY_FLAGS_MASK));
   rq_store(b, index, &s->cull, nir_iand_imm(b, nir_u2u32(b, in->src[3].ssa), 0xff));
   rq_store(b, index, &s->origin, in->src[4].ssa);
   rq_store(b, index, &s->tmin, in->src[5].ssa);
   rq_store(b, index, &s->dir, in->src[6].ssa);
   rq_store(b, index, &s->tmax, in->src[7].ssa);
   rq_store(b, index, &s->status, nir_imm_int(b, RQ_STS_IDLE));
   rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_IGNORE));
   rq_store(b, index, &s->c_kind, nir_imm_int(b, RQ_COMMITTED_NONE));
   rq_store(b, index, &s->c_t, in->src[7].ssa);
}

static nir_def *
lower_proceed(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   nir_def *status = rq_load(b, index, &s->status);

   nir_push_if(b, nir_ieq_imm(b, status, RQ_STS_IDLE));
   {
      nir_def *scene = rq_load(b, index, &s->scene);
      nir_push_if(b, nir_ine_imm(b, scene, 0));
      {
         drain_others(b, c, index, s);
         /* config word: ray flags (low 16) | cull mask (high 16) */
         nir_def *flags_cull =
            nir_ior(b, rq_load(b, index, &s->flags),
                       nir_ishl_imm(b, rq_load(b, index, &s->cull), 16));
         nir_def *handle =
            nir_vortex_rt_wtrace(b, 32, scene, flags_cull,
                                 rq_load(b, index, &s->origin),
                                 rq_load(b, index, &s->dir),
                                 rq_load(b, index, &s->tmin),
                                 rq_load(b, index, &s->tmax));
         rq_store(b, index, &s->handle, handle);
         nir_def *st = settle(b, index, s, nir_vortex_rt_wait(b, 32, handle));
         rq_store(b, index, &s->status, st);
         nir_push_if(b, sts_is_terminal(b, st));
         capture_terminal(b, c, index, s, st);
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         /* A null acceleration structure: every ray misses, nothing traced. */
         rq_store(b, index, &s->status, nir_imm_int(b, VX_RT_STS_DONE_MISS));
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   nir_push_if(b, sts_is_open(b, status));
   {
      nir_def *action = rq_load(b, index, &s->action);
      nir_def *accept = nir_ieq_imm(b, action, VX_RT_CB_ACCEPT);
      /* A procedural candidate commits at the distance the shader generated;
       * any other verdict hands the candidate's own distance back. */
      nir_def *t = nir_bcsel(b,
         nir_iand(b, accept, nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC)),
         rq_load(b, index, &s->gen_t), rt_get(b, VX_RT_HIT_T, status));
      nir_vortex_rt_continue(b, action, t, nir_imm_int(b, 0));
      nir_def *st = settle(b, index, s,
                           nir_vortex_rt_wait(b, 32, rq_load(b, index, &s->handle)));
      rq_store(b, index, &s->status, st);
      nir_push_if(b, sts_is_terminal(b, st));
      capture_terminal(b, c, index, s, st);
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);

   rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_IGNORE));
   return sts_has_candidate(b, rq_load(b, index, &s->status));
}

/* rayQueryTerminateEXT ends traversal at once, with the committed record as it
 * stands: ABORT drops the candidate in hand, and a candidate confirmed in the
 * same iteration goes in with TERMINATE, which accepts and stops. */
static void
lower_terminate(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   nir_def *status = rq_load(b, index, &s->status);
   nir_push_if(b, sts_has_candidate(b, status));
   {
      nir_def *accept = nir_ieq_imm(b, rq_load(b, index, &s->action), VX_RT_CB_ACCEPT);
      nir_def *t = nir_bcsel(b,
         nir_iand(b, accept, nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC)),
         rq_load(b, index, &s->gen_t), rt_get(b, VX_RT_HIT_T, status));
      nir_vortex_rt_continue(b, nir_bcsel(b, accept, nir_imm_int(b, VX_RT_CB_TERMINATE),
                                          nir_imm_int(b, VX_RT_CB_ABORT)),
                             t, nir_imm_int(b, 0));
      rq_store(b, index, &s->status,
               nir_vortex_rt_wait(b, 32, rq_load(b, index, &s->handle)));
   }
   nir_pop_if(b, NULL);
   drain(b, c, index, s);
   nir_push_if(b, sts_is_terminal(b, rq_load(b, index, &s->status)));
   capture_terminal(b, c, index, s, rq_load(b, index, &s->status));
   nir_pop_if(b, NULL);
   rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_IGNORE));
}

static void
lower_confirm(nir_builder *b, struct rq_ctx *c, nir_def *index, struct rq_state *s)
{
   nir_def *status = rq_load(b, index, &s->status);
   nir_push_if(b, sts_has_candidate(b, status));
   {
      rq_store(b, index, &s->action, nir_imm_int(b, VX_RT_CB_ACCEPT));
      commit_candidate(b, c, index, s, status, nir_imm_int(b, RQ_COMMITTED_TRIANGLE),
                       rt_get(b, VX_RT_HIT_T, status));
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
      commit_candidate(b, c, index, s, status, nir_imm_int(b, RQ_COMMITTED_GENERATED), t);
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

   nir_def *inst = committed ? rq_load(b, index, &s->c_inst)
                             : rt_get(b, VX_RT_HIT_INSTANCE_ID, status);
   nir_def *geom = committed ? rq_load(b, index, &s->c_geom)
                             : rt_get(b, VX_RT_HIT_GEOMETRY_INDEX, status);

   switch (value) {
   case nir_ray_query_value_intersection_type:
      if (committed)
         return rq_load(b, index, &s->c_kind);
      return nir_bcsel(b, nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC),
                       nir_imm_int(b, RQ_CANDIDATE_AABB),
                       nir_imm_int(b, RQ_CANDIDATE_TRIANGLE));
   case nir_ray_query_value_intersection_t:
      return committed ? rq_load(b, index, &s->c_t) : rt_get(b, VX_RT_HIT_T, status);
   case nir_ray_query_value_intersection_barycentrics:
      if (committed)
         return nir_vec2(b, rq_load(b, index, &s->c_u), rq_load(b, index, &s->c_v));
      return nir_vec2(b, rt_get(b, VX_RT_HIT_BARY_U, status),
                         rt_get(b, VX_RT_HIT_BARY_V, status));
   case nir_ray_query_value_intersection_primitive_index:
      return committed ? rq_load(b, index, &s->c_prim)
                       : rt_get(b, VX_RT_HIT_PRIMITIVE_ID, status);
   case nir_ray_query_value_intersection_geometry_index:
      return nir_iand_imm(b, geom, VX_RT_HIT_GEOMETRY_MASK);
   case nir_ray_query_value_intersection_front_face:
      return nir_ieq_imm(b, nir_iand_imm(b, geom, VX_RT_HIT_BACK_FACING), 0);
   case nir_ray_query_value_intersection_instance_id:
      return inst;
   case nir_ray_query_value_intersection_instance_custom_index:
      return committed ? rq_load(b, index, &s->c_custom)
                       : rt_get(b, VX_RT_HIT_INSTANCE_CUSTOM, status);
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
         unsigned base = origin ? VX_RT_OBJECT_RAY_ORIGIN : VX_RT_OBJECT_RAY_DIRECTION;
         return nir_vec3(b, rt_get(b, base + 0, status), rt_get(b, base + 1, status),
                            rt_get(b, base + 2, status));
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
      return rq_load(b, index, &s->flags);
   case nir_ray_query_value_world_ray_origin:
      return rq_load(b, index, &s->origin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load(b, index, &s->dir);
   default:
      /* Triangle vertex positions need the BLAS leaf, which the transcoded
       * scene does not keep addressable from a hit. */
      return nir_imm_zero(b, in->def.num_components, in->def.bit_size);
   }
}

/* The committed values a shader reads decide what the committed record holds. */
static unsigned
committed_values_used(nir_function_impl *impl)
{
   unsigned used = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_rq_load || !nir_intrinsic_committed(in))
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
         case nir_ray_query_value_intersection_object_ray_origin:
         case nir_ray_query_value_intersection_object_ray_direction:
                                                                used |= CV_INST; break;
         default: break;
         }
      }
   }
   return used;
}

/* Drain every query still open when the shader ends. */
static void
drain_at_end(nir_builder *b, struct rq_ctx *c, nir_function_impl *impl)
{
   b->cursor = nir_after_impl(impl);
   hash_table_foreach(c->queries, entry) {
      struct rq_state *s = entry->data;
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

/* The query variable a ray-query intrinsic names, and its array index (NULL
 * for a single query). */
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

static bool
cf_inside(const nir_cf_node *node, const nir_cf_node *ancestor)
{
   for (const nir_cf_node *n = node; n; n = n->parent) {
      if (n == ancestor)
         return true;
   }
   return false;
}

/* Whether a value can differ between iterations of a loop: it is computed in
 * the loop from something that is not a constant or defined outside it. */
static bool
varies_in_loop(nir_def *def, nir_loop *loop, unsigned depth)
{
   nir_instr *instr = def->parent_instr;
   if (instr->type == nir_instr_type_load_const)
      return false;
   if (!cf_inside(&instr->block->cf_node, &loop->cf_node))
      return false;
   if (instr->type != nir_instr_type_alu || depth > 16)
      return true;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (varies_in_loop(alu->src[i].src.ssa, loop, depth + 1))
         return true;
   }
   return false;
}

bool
vp_nir_ray_queries_interleave(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   struct util_dynarray proceeds;
   util_dynarray_init(&proceeds, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_rq_proceed)
            util_dynarray_append(&proceeds, nir_intrinsic_instr *, nir_instr_as_intrinsic(instr));
      }
   }

   bool interleave = false;
   util_dynarray_foreach(&proceeds, nir_intrinsic_instr *, pp) {
      nir_def *index;
      nir_variable *q = rq_query_of(*pp, &index);
      nir_loop *loop = innermost_loop(&(*pp)->instr);
      if (!q || !loop)
         continue;
      /* One proceed whose query index changes from one iteration of the loop
       * around it to the next proceeds several queries in turn. */
      if (index && varies_in_loop(index, loop, 0)) {
         interleave = true;
         break;
      }
      /* Another query proceeded inside this query's loop runs while this one
       * holds its candidate. */
      util_dynarray_foreach(&proceeds, nir_intrinsic_instr *, op) {
         nir_def *oindex;
         if (*op != *pp && rq_query_of(*op, &oindex) != q &&
             cf_inside(&(*op)->instr.block->cf_node, &loop->cf_node)) {
            interleave = true;
            break;
         }
      }
      if (interleave)
         break;
   }
   util_dynarray_fini(&proceeds);
   return interleave;
}

bool
vp_nir_ray_query_trace_at_barrier(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;
   nir_metadata_require(impl, nir_metadata_block_index);

   struct util_dynarray proceeds, barriers;
   util_dynarray_init(&proceeds, NULL);
   util_dynarray_init(&barriers, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_rq_proceed)
            util_dynarray_append(&proceeds, nir_instr *, instr);
         else if (in->intrinsic == nir_intrinsic_barrier &&
                  nir_intrinsic_execution_scope(in) >= SCOPE_WORKGROUP)
            util_dynarray_append(&barriers, nir_instr *, instr);
      }
   }

   /* A barrier is safe when no proceed can run before it: it comes earlier
    * in the shader than every proceed, and no loop holds both. */
   bool open = false;
   util_dynarray_foreach(&barriers, nir_instr *, bp) {
      util_dynarray_foreach(&proceeds, nir_instr *, pp) {
         bool shared_loop = false;
         for (nir_cf_node *n = (*bp)->block->cf_node.parent; n && !shared_loop; n = n->parent)
            shared_loop = n->type == nir_cf_node_loop &&
                          cf_inside(&(*pp)->block->cf_node, n);
         if (shared_loop || (*pp)->block->index <= (*bp)->block->index) {
            open = true;
            break;
         }
      }
      if (open)
         break;
   }
   util_dynarray_fini(&proceeds);
   util_dynarray_fini(&barriers);
   return open;
}

bool
vp_nir_lower_ray_tracing_to_rtu(nir_shader *shader)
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

   /* Every lane reaches the end of the shader, where open queries drain. */
   NIR_PASS(_, shader, nir_lower_returns);

   struct rq_ctx c = {
      .shader = shader,
      .mem = ralloc_context(NULL),
      .committed_used = committed_values_used(impl),
   };
   c.queries = _mesa_pointer_hash_table_create(c.mem);

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query)
         rq_state_create(&c, var);
   }
   nir_foreach_function_temp_variable(var, impl) {
      if (var->data.ray_query)
         rq_state_create(&c, var);
   }

   /* No query owns a trace until it is initialized and proceeds. */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   hash_table_foreach(c.queries, entry) {
      struct rq_state *s = entry->data;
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
            lower_terminate(&b, &c, index, s);
            break;
         default:
            unreachable("unhandled ray-query intrinsic");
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
