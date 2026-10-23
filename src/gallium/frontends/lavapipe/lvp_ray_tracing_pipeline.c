/*
 * Copyright © 2024 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "lvp_private.h"
#include "lvp_acceleration_structure.h"
#include "nir/lvp_nir.h"

/* Vortex RTU register-file slot ABI + wait-status codes (generated from
 * VX_types.toml). Used by the hardware ray-traversal path below, which lowers
 * VkTraceRaysKHR onto the RTU via the vortex_rt_* NIR intrinsics — the same
 * intrinsics vortexpipe already emits for VK_KHR_ray_query. */
#include "VX_types.h"

#include "vk_pipeline.h"

#include "spirv/spirv.h"

#include "util/mesa-sha1.h"
#include "util/simple_mtx.h"

static void
lvp_init_ray_tracing_groups(struct lvp_pipeline *pipeline,
                            const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   uint32_t i = 0;
   for (; i < create_info->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *group_info = create_info->pGroups + i;
      struct lvp_ray_tracing_group *dst = pipeline->rt.groups + i;

      dst->recursive_index = VK_SHADER_UNUSED_KHR;
      dst->ahit_index = VK_SHADER_UNUSED_KHR;
      dst->isec_index = VK_SHADER_UNUSED_KHR;

      switch (group_info->type) {
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
         if (group_info->generalShader != VK_SHADER_UNUSED_KHR) {
            dst->recursive_index = group_info->generalShader;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
         if (group_info->closestHitShader != VK_SHADER_UNUSED_KHR) {
            dst->recursive_index = group_info->closestHitShader;
         }
         if (group_info->anyHitShader != VK_SHADER_UNUSED_KHR) {
            dst->ahit_index = group_info->anyHitShader;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
         if (group_info->closestHitShader != VK_SHADER_UNUSED_KHR) {
            dst->recursive_index = group_info->closestHitShader;
         }
         if (group_info->intersectionShader != VK_SHADER_UNUSED_KHR) {
            dst->isec_index = group_info->intersectionShader;

            if (group_info->anyHitShader != VK_SHADER_UNUSED_KHR)
               dst->ahit_index = group_info->anyHitShader;
         }
         break;
      default:
         unreachable("Unimplemented VkRayTracingShaderGroupTypeKHR");
      }

      dst->handle.index = p_atomic_inc_return(&pipeline->device->group_handle_alloc);
   }

   if (!create_info->pLibraryInfo)
      return;

   uint32_t stage_base_index = create_info->stageCount;
   for (uint32_t library_index = 0; library_index < create_info->pLibraryInfo->libraryCount; library_index++) {
      VK_FROM_HANDLE(lvp_pipeline, library, create_info->pLibraryInfo->pLibraries[library_index]);
      for (uint32_t group_index = 0; group_index < library->rt.group_count; group_index++) {
         const struct lvp_ray_tracing_group *src = library->rt.groups + group_index;
         struct lvp_ray_tracing_group *dst = pipeline->rt.groups + i;

         dst->handle = src->handle;

         if (src->recursive_index != VK_SHADER_UNUSED_KHR)
            dst->recursive_index = stage_base_index + src->recursive_index;
         else
            dst->recursive_index = VK_SHADER_UNUSED_KHR;

         if (src->ahit_index != VK_SHADER_UNUSED_KHR)
            dst->ahit_index = stage_base_index + src->ahit_index;
         else
            dst->ahit_index = VK_SHADER_UNUSED_KHR;

         if (src->isec_index != VK_SHADER_UNUSED_KHR)
            dst->isec_index = stage_base_index + src->isec_index;
         else
            dst->isec_index = VK_SHADER_UNUSED_KHR;

         i++;
      }
      stage_base_index += library->rt.stage_count;
   }
}

static bool
lvp_lower_ray_tracing_derefs(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   bool progress = false;

   nir_builder _b = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &_b;

   nir_def *arg_offset = nir_load_shader_call_data_offset_lvp(b);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (!nir_deref_mode_is_one_of(deref, nir_var_shader_call_data |
                                       nir_var_ray_hit_attrib))
            continue;

         bool is_shader_call_data = nir_deref_mode_is(deref, nir_var_shader_call_data);

         deref->modes = nir_var_function_temp;
         progress = true;

         if (deref->deref_type == nir_deref_type_var) {
            b->cursor = nir_before_instr(&deref->instr);
            nir_def *offset = is_shader_call_data ? arg_offset : nir_imm_int(b, 0);
            nir_deref_instr *replacement =
               nir_build_deref_cast(b, offset, nir_var_function_temp, deref->var->type, 0);
            nir_def_replace(&deref->def, &replacement->def);
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
lvp_move_ray_tracing_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_world_direction:
   case nir_intrinsic_load_ray_t_max:
      nir_instr_move(nir_before_impl(b->impl), &instr->instr);
      return true;
   default:
      return false;
   }
}

static VkResult
lvp_compile_ray_tracing_stages(struct lvp_pipeline *pipeline,
                               const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < create_info->stageCount; i++) {
      nir_shader *nir;
      result = lvp_spirv_to_nir(pipeline, create_info->pNext, create_info->pStages + i, &nir);
      if (result != VK_SUCCESS)
         return result;

      assert(!nir->scratch_size);
      if (nir->info.stage == MESA_SHADER_ANY_HIT ||
          nir->info.stage == MESA_SHADER_CLOSEST_HIT ||
          nir->info.stage == MESA_SHADER_INTERSECTION)
         nir->scratch_size = LVP_RAY_HIT_ATTRIBS_SIZE;

      /* A ray query the driver lowers stays a variable: it is not memory, and
       * lowering its function-temp storage to scratch offsets would leave the
       * query intrinsics without the variable that names the query. */
      if (lvp_driver_ray_queries(pipeline->device->pscreen, nir->info.stage)) {
         bool moved = false;
         nir_foreach_function_temp_variable_safe(var, nir_shader_get_entrypoint(nir)) {
            if (!var->data.ray_query)
               continue;
            exec_node_remove(&var->node);
            var->data.mode = nir_var_shader_temp;
            nir_shader_add_variable(nir, var);
            moved = true;
         }
         if (moved)
            nir_fixup_deref_modes(nir);
      }

      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_function_temp | nir_var_shader_call_data | nir_var_ray_hit_attrib,
               glsl_get_natural_size_align_bytes);

      NIR_PASS(_, nir, lvp_lower_ray_tracing_derefs);

      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp, nir_address_format_32bit_offset);

      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lvp_move_ray_tracing_intrinsic,
               nir_metadata_control_flow, NULL);

      pipeline->rt.stages[i] = lvp_create_pipeline_nir(nir);
      if (!pipeline->rt.stages[i]) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         ralloc_free(nir);
         return result;
      }
      if (pipeline->layout)
         pipeline->shaders[nir->info.stage].push_constant_size = pipeline->layout->push_constant_size;
   }

   if (!create_info->pLibraryInfo)
      return result;

   for (uint32_t library_index = 0; library_index < create_info->pLibraryInfo->libraryCount; library_index++) {
      VK_FROM_HANDLE(lvp_pipeline, library, create_info->pLibraryInfo->pLibraries[library_index]);
      for (uint32_t stage_index = 0; stage_index < library->rt.stage_count; stage_index++) {
         lvp_pipeline_nir_ref(pipeline->rt.stages + i, library->rt.stages[stage_index]);
         i++;
      }
   }

   return result;
}

static nir_def *
lvp_load_trace_ray_command_field(nir_builder *b, uint32_t command_offset,
                                 uint32_t num_components, uint32_t bit_size)
{
   return nir_load_ssbo(b, num_components, bit_size, nir_imm_int(b, 0),
                        nir_imm_int(b, command_offset));
}

struct lvp_sbt_entry {
   nir_def *value;
   nir_def *shader_record_ptr;
};

static struct lvp_sbt_entry
lvp_load_sbt_entry(nir_builder *b, nir_def *index,
                   uint32_t command_offset, uint32_t index_offset)
{
   nir_def *addr = lvp_load_trace_ray_command_field(b, command_offset, 1, 64);

   if (index) {
      /* The 32 high bits of stride can be ignored. */
      nir_def *stride = lvp_load_trace_ray_command_field(
         b, command_offset + sizeof(VkDeviceSize) * 2, 1, 32);
      addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul(b, index, stride)));
   }

   return (struct lvp_sbt_entry) {
      .value = nir_build_load_global(b, 1, 32, nir_iadd_imm(b, addr, index_offset)),
      .shader_record_ptr = nir_iadd_imm(b, addr, LVP_RAY_TRACING_GROUP_HANDLE_SIZE),
   };
}

struct lvp_ray_traversal_state {
   nir_variable *origin;
   nir_variable *dir;
   nir_variable *inv_dir;
   nir_variable *bvh_base;
   nir_variable *current_node;
   nir_variable *stack_base;
   nir_variable *stack_ptr;
   nir_variable *stack;
   nir_variable *hit;

   nir_variable *instance_addr;
   nir_variable *sbt_offset_and_flags;
};

struct lvp_ray_tracing_state {
   nir_variable *bvh_base;
   nir_variable *flags;
   nir_variable *cull_mask;
   nir_variable *sbt_offset;
   nir_variable *sbt_stride;
   nir_variable *miss_index;
   nir_variable *origin;
   nir_variable *tmin;
   nir_variable *dir;
   nir_variable *tmax;

   nir_variable *instance_addr;
   nir_variable *primitive_id;
   nir_variable *geometry_id_and_flags;
   nir_variable *hit_kind;
   nir_variable *sbt_index;

   /* Hardware-traversal (RTU) path only: the RTU returns the instance custom
    * index as a value, not the instance-node device address the software path
    * reads it from, so stage it here and short-circuit the intrinsic. */

   nir_variable *shader_record_ptr;
   nir_variable *stack_ptr;
   nir_variable *shader_call_data_offset;

   nir_variable *accept;
   nir_variable *terminate;
   nir_variable *opaque;

   struct lvp_ray_traversal_state traversal;
};

struct lvp_rt_cont;

struct lvp_ray_tracing_pipeline_compiler {
   struct lvp_pipeline *pipeline;
   VkPipelineCreateFlags2KHR flags;

   struct lvp_ray_tracing_state state;

   struct hash_table *functions;

   /* The continuation dispatch loop of a device (RTU) pipeline; NULL when the
    * pipeline runs on llvmpipe, which calls its stages as functions. */
   struct lvp_rt_cont *cont;

   uint32_t raygen_size;
   uint32_t ahit_size;
   uint32_t chit_size;
   uint32_t miss_size;
   uint32_t isec_size;
   uint32_t callable_size;
};

static uint32_t
lvp_ray_tracing_pipeline_compiler_get_stack_size(
   struct lvp_ray_tracing_pipeline_compiler *compiler, nir_function *function)
{
   hash_table_foreach(compiler->functions, entry) {
      if (entry->data == function) {
         const nir_shader *shader = entry->key;
         return shader->scratch_size;
      }
   }
   return 0;
}

static void
lvp_ray_tracing_state_init(nir_shader *nir, struct lvp_ray_tracing_state *state)
{
   state->bvh_base = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "bvh_base");
   state->flags = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "flags");
   state->cull_mask = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "cull_mask");
   state->sbt_offset = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_offset");
   state->sbt_stride = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_stride");
   state->miss_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "miss_index");
   state->origin = nir_variable_create(nir, nir_var_shader_temp, glsl_vec_type(3), "origin");
   state->tmin = nir_variable_create(nir, nir_var_shader_temp, glsl_float_type(), "tmin");
   state->dir = nir_variable_create(nir, nir_var_shader_temp, glsl_vec_type(3), "dir");
   state->tmax = nir_variable_create(nir, nir_var_shader_temp, glsl_float_type(), "tmax");

   state->instance_addr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "instance_addr");
   state->primitive_id = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "primitive_id");
   state->geometry_id_and_flags = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "geometry_id_and_flags");
   state->hit_kind = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "hit_kind");
   state->sbt_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_index");

   state->shader_record_ptr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "shader_record_ptr");
   state->stack_ptr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "stack_ptr");
   state->shader_call_data_offset = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "shader_call_data_offset");

   state->accept = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "accept");
   state->terminate = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "terminate");
   state->opaque = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "opaque");
}

static void
lvp_ray_traversal_state_init(nir_function_impl *impl, struct lvp_ray_traversal_state *state)
{
   state->origin = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.origin");
   state->dir = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.dir");
   state->inv_dir = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.inv_dir");
   state->bvh_base = nir_local_variable_create(impl, glsl_uint64_t_type(), "traversal.bvh_base");
   state->current_node = nir_local_variable_create(impl, glsl_uint_type(), "traversal.current_node");
   state->stack_base = nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_base");
   state->stack_ptr = nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_ptr");
   state->stack = nir_local_variable_create(impl, glsl_array_type(glsl_uint_type(), 24 * 2, 0), "traversal.stack");
   state->hit = nir_local_variable_create(impl, glsl_bool_type(), "traversal.hit");

   state->instance_addr = nir_local_variable_create(impl, glsl_uint64_t_type(), "traversal.instance_addr");
   state->sbt_offset_and_flags = nir_local_variable_create(impl, glsl_uint_type(), "traversal.sbt_offset_and_flags");
}

static void
lvp_call_ray_tracing_stage(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler, nir_shader *stage)
{
   nir_function *function;

   struct hash_entry *entry = _mesa_hash_table_search(compiler->functions, stage);
   if (entry) {
      function = entry->data;
   } else {
      nir_function_impl *stage_entrypoint = nir_shader_get_entrypoint(stage);
      nir_function_impl *copy = nir_function_impl_clone(b->shader, stage_entrypoint);

      struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);

      nir_foreach_block(block, copy) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;

            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var ||
                deref->var->data.mode == nir_var_function_temp)
               continue;

            struct hash_entry *entry =
               _mesa_hash_table_search(var_remap, deref->var);
            if (!entry) {
               nir_variable *new_var = nir_variable_clone(deref->var, b->shader);
               nir_shader_add_variable(b->shader, new_var);
               entry = _mesa_hash_table_insert(var_remap,
                                               deref->var, new_var);
            }
            deref->var = entry->data;
         }
      }

      function = nir_function_create(
         b->shader, _mesa_shader_stage_to_string(stage->info.stage));
      nir_function_set_impl(function, copy);

      ralloc_free(var_remap);

      _mesa_hash_table_insert(compiler->functions, stage, function);
   }

   nir_build_call(b, function, 0, NULL);

   switch(stage->info.stage) {
   case MESA_SHADER_RAYGEN:
      compiler->raygen_size = MAX2(compiler->raygen_size, stage->scratch_size);
      break;
   case MESA_SHADER_ANY_HIT:
      compiler->ahit_size = MAX2(compiler->ahit_size, stage->scratch_size);
      break;
   case MESA_SHADER_CLOSEST_HIT:
      compiler->chit_size = MAX2(compiler->chit_size, stage->scratch_size);
      break;
   case MESA_SHADER_MISS:
      compiler->miss_size = MAX2(compiler->miss_size, stage->scratch_size);
      break;
   case MESA_SHADER_INTERSECTION:
      compiler->isec_size = MAX2(compiler->isec_size, stage->scratch_size);
      break;
   case MESA_SHADER_CALLABLE:
      compiler->callable_size = MAX2(compiler->callable_size, stage->scratch_size);
      break;
   default:
      unreachable("Invalid ray tracing stage");
      break;
   }
}

static void
lvp_execute_callable(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                     nir_intrinsic_instr *instr)
{
   struct lvp_ray_tracing_state *state = &compiler->state;

   nir_def *sbt_index = instr->src[0].ssa;
   nir_def *payload = instr->src[1].ssa;

   struct lvp_sbt_entry callable_entry = lvp_load_sbt_entry(
      b,
      sbt_index,
      offsetof(VkTraceRaysIndirectCommand2KHR, callableShaderBindingTableAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, compiler->state.shader_record_ptr, callable_entry.shader_record_ptr, 0x1);

   uint32_t stack_size =
      lvp_ray_tracing_pipeline_compiler_get_stack_size(compiler, b->impl->function);
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);

   nir_store_var(b, state->shader_call_data_offset, nir_iadd_imm(b, payload, -stack_size), 0x1);

   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;

      nir_shader *stage = compiler->pipeline->rt.stages[group->recursive_index]->nir;
      if (stage->info.stage != MESA_SHADER_CALLABLE)
         continue;

      nir_push_if(b, nir_ieq_imm(b, callable_entry.value, group->handle.index));
      lvp_call_ray_tracing_stage(b, compiler, stage);
      nir_pop_if(b, NULL);
   }

   nir_store_var(b, state->stack_ptr, stack_ptr, 0x1);
}

struct lvp_lower_isec_intrinsic_state {
   struct lvp_ray_tracing_pipeline_compiler *compiler;
   nir_shader *ahit;
};

static bool
lvp_lower_isec_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_report_ray_intersection)
      return false;

   struct lvp_lower_isec_intrinsic_state *isec_state = data;
   struct lvp_ray_tracing_pipeline_compiler *compiler = isec_state->compiler;
   struct lvp_ray_tracing_state *state = &compiler->state;

   b->cursor = nir_after_instr(&instr->instr);

   nir_def *t = instr->src[0].ssa;
   nir_def *hit_kind = instr->src[1].ssa;

   nir_def *prev_accept = nir_load_var(b, state->accept);
   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);

   nir_variable *commit = nir_local_variable_create(b->impl, glsl_bool_type(), "commit");
   nir_store_var(b, commit, nir_imm_false(b), 0x1);

   nir_def *in_range = nir_iand(b, nir_fge(b, t, nir_load_var(b, state->tmin)), nir_fge(b, nir_load_var(b, state->tmax), t));
   nir_def *terminated = nir_iand(b, nir_load_var(b, state->terminate), nir_load_var(b, state->accept));
   nir_push_if(b, nir_iand(b, in_range, nir_inot(b, terminated)));
   {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);

      nir_store_var(b, state->tmax, t, 1);
      nir_store_var(b, state->hit_kind, hit_kind, 1);

      if (isec_state->ahit) {
         nir_def *prev_terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_imm_false(b), 0x1);

         nir_push_if(b, nir_inot(b, nir_load_var(b, state->opaque)));
         {
            lvp_call_ray_tracing_stage(b, compiler, isec_state->ahit);
         }
         nir_pop_if(b, NULL);

         nir_def *terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_ior(b, terminate, prev_terminate), 0x1);

         nir_push_if(b, terminate);
         nir_jump(b, nir_jump_return);
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, state->accept));
      {
         nir_store_var(b, commit, nir_imm_true(b), 0x1);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, state->accept, prev_accept, 0x1);
         nir_store_var(b, state->tmax, prev_tmax, 1);
         nir_store_var(b, state->hit_kind, prev_hit_kind, 1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_def_replace(&instr->def, nir_load_var(b, commit));

   return true;
}

static void
lvp_handle_aabb_intersection(nir_builder *b, struct lvp_leaf_intersection *intersection,
                             const struct lvp_ray_traversal_args *args,
                             const struct lvp_ray_flags *ray_flags)
{
   struct lvp_ray_tracing_pipeline_compiler *compiler = args->data;
   struct lvp_ray_tracing_state *state = &compiler->state;

   bool has_isec = false;
   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->isec_index != VK_SHADER_UNUSED_KHR) {
         has_isec = true;
         break;
      }
   }

   if (!has_isec)
      return;

   nir_store_var(b, state->accept, nir_imm_false(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);
   nir_store_var(b, state->opaque, intersection->opaque, 0x1);

   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags = nir_load_var(b, state->geometry_id_and_flags);

   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags, intersection->geometry_id_and_flags, 0x1);

   nir_def *geometry_id = nir_iand_imm(b, intersection->geometry_id_and_flags, 0xfffffff);
   nir_def *sbt_index =
      nir_iadd(b,
               nir_iadd(b, nir_load_var(b, state->sbt_offset),
                        nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags), 0xffffff)),
               nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));

   struct lvp_sbt_entry isec_entry = lvp_load_sbt_entry(
      b,
      sbt_index,
      offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, compiler->state.shader_record_ptr, isec_entry.shader_record_ptr, 0x1);

   for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
      if (group->isec_index == VK_SHADER_UNUSED_KHR)
         continue;

      nir_shader *stage = compiler->pipeline->rt.stages[group->isec_index]->nir;

      nir_push_if(b, nir_ieq_imm(b, isec_entry.value, group->handle.index));
      lvp_call_ray_tracing_stage(b, compiler, stage);
      nir_pop_if(b, NULL);

      nir_shader *ahit_stage = NULL;
      if (group->ahit_index != VK_SHADER_UNUSED_KHR)
         ahit_stage = compiler->pipeline->rt.stages[group->ahit_index]->nir;

      struct lvp_lower_isec_intrinsic_state isec_state = {
         .compiler = compiler,
         .ahit = ahit_stage,
      };
      nir_shader_intrinsics_pass(b->shader, lvp_lower_isec_intrinsic,
                                 nir_metadata_none, &isec_state);
   }

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

      nir_break_if(b, nir_load_var(b, state->terminate));
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags, prev_geometry_id_and_flags, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
lvp_handle_triangle_intersection(nir_builder *b,
                                 struct lvp_triangle_intersection *intersection,
                                 const struct lvp_ray_traversal_args *args,
                                 const struct lvp_ray_flags *ray_flags)
{
   struct lvp_ray_tracing_pipeline_compiler *compiler = args->data;
   struct lvp_ray_tracing_state *state = &compiler->state;

   nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);

   /* The hit attributes sit at the base of the stack frame the hit shaders get.
    * The continuation loop emits this before its stack offsets are applied,
    * the function-call pipeline while applying them. */
   nir_def *barycentrics_offset = compiler->cont ? nir_imm_int(b, 0)
                                                 : nir_load_var(b, state->stack_ptr);

   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags = nir_load_var(b, state->geometry_id_and_flags);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);
   nir_def *prev_barycentrics = nir_load_scratch(b, 2, 32, barycentrics_offset);

   nir_store_var(b, state->tmax, intersection->t, 0x1);
   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->base.primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags, intersection->base.geometry_id_and_flags, 0x1);
   nir_store_var(b, state->hit_kind,
                 nir_bcsel(b, intersection->frontface, nir_imm_int(b, 0xFE), nir_imm_int(b, 0xFF)), 0x1);

   nir_store_scratch(b, intersection->barycentrics, barycentrics_offset);

   nir_def *geometry_id = nir_iand_imm(b, intersection->base.geometry_id_and_flags, 0xfffffff);
   nir_def *sbt_index =
      nir_iadd(b,
               nir_iadd(b, nir_load_var(b, state->sbt_offset),
                        nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags), 0xffffff)),
               nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));

   nir_push_if(b, nir_inot(b, intersection->base.opaque));
   {
      struct lvp_sbt_entry ahit_entry = lvp_load_sbt_entry(
         b,
         sbt_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, ahit_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
         struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
         if (group->ahit_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->rt.stages[group->ahit_index]->nir;

         nir_push_if(b, nir_ieq_imm(b, ahit_entry.value, group->handle.index));
         lvp_call_ray_tracing_stage(b, compiler, stage);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

      nir_break_if(b, nir_load_var(b, state->terminate));
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->tmax, prev_tmax, 0x1);
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags, prev_geometry_id_and_flags, 0x1);
      nir_store_var(b, state->hit_kind, prev_hit_kind, 0x1);
      nir_store_scratch(b, prev_barycentrics, barycentrics_offset);
   }
   nir_pop_if(b, NULL);
}

/* Hardware ray traversal on the Vortex RTU.
 *
 * The RTU walks the transcoded two-level scene (vp_transcode_as) and returns
 * either the committed hit or a candidate the pipeline must decide: a
 * non-opaque triangle (YIELD_ANYHIT) or a procedural AABB (YIELD_PROC). Each
 * candidate is decided by the same handlers the software traversal uses -- the
 * any-hit and intersection shaders run and commit into the same closest-hit
 * state -- and the verdict goes back to the RTU, which resumes the walk.
 *
 * The RTU reports an instance only by ID. vp_transcode_as places lavapipe's
 * lvp_bvh_instance_node for each instance ID just below the scene base, so the
 * instance address every instance builtin reads is derived from that ID. */
#define LVP_RTU_INST_TABLE_STRIDE 128   /* vp_launch.h VP_RTU_INST_TABLE_STRIDE */

static nir_def *
lvp_rtu_instance_addr(nir_builder *b, nir_def *scene, nir_def *instance_id)
{
   nir_def *off = nir_imul_imm(b, nir_iadd_imm(b, instance_id, 1), LVP_RTU_INST_TABLE_STRIDE);
   return nir_isub(b, scene, nir_u2u64(b, off));
}

static nir_def *
lvp_rtu_is_candidate(nir_builder *b, nir_def *status)
{
   return nir_ior(b, nir_ieq_imm(b, status, VX_RT_STS_YIELD_ANYHIT),
                     nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC));
}

static void
lvp_trace_ray_rtu(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                  nir_def *accel_struct, nir_def *flags, nir_def *cull_mask,
                  nir_def *origin, nir_def *tmin, nir_def *dir, nir_def *tmax)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   nir_def *scene64 = nir_u2u64(b, accel_struct);

   /* Config word: ray_flags (low 16) | cull_mask (high 16), matching the
    * ray-query lowering's lane-3 packing. Only the Vulkan ray flags pass: the
    * bits above them are the RTU's own callback enables. */
   nir_def *flags_cull =
      nir_ior(b, nir_iand_imm(b, flags, 0x3ff),
                 nir_ishl_imm(b, nir_iand_imm(b, cull_mask, 0xff), 16));

   nir_def *handle = nir_vortex_rt_wtrace(b, 32, scene64, flags_cull, origin, dir, tmin, tmax);
   nir_variable *status_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rtu_status");
   nir_store_var(b, status_var, nir_vortex_rt_wait(b, 32, handle), 0x1);

   struct lvp_ray_traversal_args args = { .data = compiler };
   struct lvp_ray_flags ray_flags = {
      .terminate_on_first_hit = nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
   };
   const bool skip_aabbs = compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR;

   /* Decide candidates until the walk ends. */
   nir_push_loop(b);
   {
      /* A lane still traversing while others hold candidates reads PENDING: it
       * stays in the loop, and the RTU discards the verdict it sends. */
      nir_def *status = nir_load_var(b, status_var);
      nir_def *pending = nir_ieq_imm(b, status, VX_RT_STS_PENDING);
      nir_break_if(b, nir_inot(b, nir_ior(b, pending, lvp_rtu_is_candidate(b, status))));

      nir_def *cand_t = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_T);
      nir_def *prim   = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_PRIMITIVE_ID);
      nir_def *geom   = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_GEOMETRY_INDEX);
      nir_def *inst   = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_INSTANCE_ID);
      nir_def *inst_addr = lvp_rtu_instance_addr(b, scene64, inst);
      nir_store_var(b, state->traversal.instance_addr, inst_addr, 0x1);
      nir_store_var(b, state->traversal.sbt_offset_and_flags,
                    nir_build_load_global(b, 1, 32,
                       nir_iadd_imm(b, inst_addr,
                          offsetof(struct lvp_bvh_instance_node, sbt_offset_and_flags))), 0x1);
      nir_store_var(b, state->accept, nir_imm_false(b), 0x1);

      nir_store_var(b, state->terminate, nir_imm_false(b), 0x1);

      /* The verdict must ride this iteration's CONTINUE with every other lane's:
       * the RTU resolves a candidate batch only once all its lanes answer. So a
       * handler's accept-and-terminate break is contained by a one-trip loop
       * and becomes a TERMINATE verdict instead of an early exit. */
      nir_def *is_proc = nir_ieq_imm(b, status, VX_RT_STS_YIELD_PROC);
      nir_push_if(b, nir_inot(b, pending));
      nir_push_loop(b);
      nir_push_if(b, is_proc);
      {
         if (!skip_aabbs) {
            /* The RTU resolved the box's opacity (geometry, instance and ray
             * flags) and sends it with the candidate. */
            struct lvp_leaf_intersection isec = {
               .primitive_id = prim,
               .geometry_id_and_flags = nir_iand_imm(b, geom, VX_RT_HIT_GEOMETRY_MASK),
               .opaque = nir_test_mask(b, geom, VX_RT_HIT_OPAQUE),
            };
            lvp_handle_aabb_intersection(b, &isec, &args, &ray_flags);
         }
      }
      nir_push_else(b, NULL);
      {
         /* The RTU yields only the triangles its classifier found non-opaque. */
         struct lvp_triangle_intersection tri = {
            .base = {
               .primitive_id = prim,
               .geometry_id_and_flags = geom,
               .opaque = nir_imm_false(b),
            },
            .t = cand_t,
            .frontface = nir_ieq_imm(b, nir_iand_imm(b, geom, VX_RT_HIT_BACK_FACING), 0),
            .barycentrics = nir_vec2(b,
               nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_BARY_U),
               nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_BARY_V)),
         };
         lvp_handle_triangle_intersection(b, &tri, &args, &ray_flags);
      }
      nir_pop_if(b, NULL);
      nir_jump(b, nir_jump_break);
      nir_pop_loop(b, NULL);
      nir_pop_if(b, NULL);

      /* An accepted candidate commits at the distance the handler kept (the
       * intersection shader's for a procedural one). */
      nir_def *accept = nir_load_var(b, state->accept);
      nir_def *action = nir_bcsel(b, accept,
         nir_bcsel(b, nir_load_var(b, state->terminate),
                   nir_imm_int(b, VX_RT_CB_TERMINATE), nir_imm_int(b, VX_RT_CB_ACCEPT)),
         nir_imm_int(b, VX_RT_CB_IGNORE));
      nir_vortex_rt_continue(b, action,
         nir_bcsel(b, accept, nir_load_var(b, state->tmax), cand_t),
         nir_imm_int(b, 0));
      nir_store_var(b, status_var, nir_vortex_rt_wait(b, 32, handle), 0x1);
   }
   nir_pop_loop(b, NULL);

   /* A committed hit the handlers did not produce is an opaque triangle the RTU
    * resolved on its own: take its record. One they did produce is already in
    * the closest-hit state, attributes included; the record says which. */
   nir_def *status = nir_load_var(b, status_var);
   nir_def *is_hit = nir_ieq_imm(b, status, VX_RT_STS_DONE_HIT);
   nir_def *t = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_T);
   nir_def *rec_geom = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_GEOMETRY_INDEX);
   nir_def *by_handler = nir_test_mask(b, rec_geom, VX_RT_HIT_COMMITTED_CB);
   nir_push_if(b, nir_iand(b, is_hit, nir_inot(b, by_handler)));
   {
      nir_def *geom = nir_iand_imm(b, rec_geom,
                                   VX_RT_HIT_GEOMETRY_MASK | VX_RT_HIT_BACK_FACING);
      nir_def *inst = nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_INSTANCE_ID);
      nir_def *inst_addr = lvp_rtu_instance_addr(b, scene64, inst);
      nir_store_var(b, state->tmax, t, 0x1);
      nir_store_var(b, state->primitive_id,
                    nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_PRIMITIVE_ID), 0x1);
      nir_store_var(b, state->geometry_id_and_flags, geom, 0x1);
      nir_store_var(b, state->instance_addr, inst_addr, 0x1);
      nir_store_var(b, state->hit_kind,
                    nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, geom, VX_RT_HIT_BACK_FACING), 0),
                              nir_imm_int(b, 0xFE), nir_imm_int(b, 0xFF)), 0x1);
      /* Barycentrics live at the base of the hit shaders' stack frame -- the
       * slot the triangle handler uses, so hitAttributeEXT reads unchanged. */
      nir_store_scratch(b,
         nir_vec2(b, nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_BARY_U),
                     nir_vortex_rt_get(b, 32, status, .base = VX_RT_HIT_BARY_V)),
         nir_imm_int(b, 0));
      nir_def *sf = nir_build_load_global(b, 1, 32,
         nir_iadd_imm(b, inst_addr, offsetof(struct lvp_bvh_instance_node, sbt_offset_and_flags)));
      nir_store_var(b, state->sbt_index,
         nir_iadd(b, nir_iadd(b, nir_load_var(b, state->sbt_offset), nir_iand_imm(b, sf, 0xffffff)),
                  nir_imul(b, nir_load_var(b, state->sbt_stride), nir_iand_imm(b, geom, 0xfffffff))),
         0x1);
   }
   nir_pop_if(b, NULL);
   nir_store_var(b, state->traversal.hit, is_hit, 0x1);
}

static void
lvp_trace_ray(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
              nir_intrinsic_instr *instr)
{
   struct lvp_ray_tracing_state *state = &compiler->state;

   nir_def *accel_struct = instr->src[0].ssa;
   nir_def *flags = instr->src[1].ssa;
   nir_def *cull_mask = instr->src[2].ssa;
   nir_def *sbt_offset = nir_iand_imm(b, instr->src[3].ssa, 0xF);
   nir_def *sbt_stride = nir_iand_imm(b, instr->src[4].ssa, 0xF);
   nir_def *miss_index = nir_iand_imm(b, instr->src[5].ssa, 0xFFFF);
   nir_def *origin = instr->src[6].ssa;
   nir_def *tmin = instr->src[7].ssa;
   nir_def *dir = instr->src[8].ssa;
   nir_def *tmax = instr->src[9].ssa;
   nir_def *payload = instr->src[10].ssa;

   uint32_t stack_size =
      lvp_ray_tracing_pipeline_compiler_get_stack_size(compiler, b->impl->function);
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);

   nir_store_var(b, state->shader_call_data_offset, nir_iadd_imm(b, payload, -stack_size), 0x1);

   lvp_ray_traversal_state_init(b->impl, &state->traversal);

   nir_store_var(b, state->bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->flags, flags, 0x1);
   nir_store_var(b, state->cull_mask, cull_mask, 0x1);
   nir_store_var(b, state->sbt_offset, sbt_offset, 0x1);
   nir_store_var(b, state->sbt_stride, sbt_stride, 0x1);
   nir_store_var(b, state->miss_index, miss_index, 0x1);
   nir_store_var(b, state->origin, origin, 0x7);
   nir_store_var(b, state->tmin, tmin, 0x1);
   nir_store_var(b, state->dir, dir, 0x7);
   nir_store_var(b, state->tmax, tmax, 0x1);

   nir_store_var(b, state->traversal.hit, nir_imm_false(b), 0x1);

   {
      nir_store_var(b, state->traversal.bvh_base, accel_struct, 0x1);
      nir_store_var(b, state->traversal.origin, origin, 0x7);
      nir_store_var(b, state->traversal.dir, dir, 0x7);
      nir_store_var(b, state->traversal.inv_dir, nir_frcp(b, dir), 0x7);
      nir_store_var(b, state->traversal.current_node, nir_imm_int(b, LVP_BVH_ROOT_NODE), 0x1);
      nir_store_var(b, state->traversal.stack_base, nir_imm_int(b, -1), 0x1);
      nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);

      struct lvp_ray_traversal_vars vars = {
         .tmax = nir_build_deref_var(b, state->tmax),
         .origin = nir_build_deref_var(b, state->traversal.origin),
         .dir = nir_build_deref_var(b, state->traversal.dir),
         .inv_dir = nir_build_deref_var(b, state->traversal.inv_dir),
         .bvh_base = nir_build_deref_var(b, state->traversal.bvh_base),
         .current_node = nir_build_deref_var(b, state->traversal.current_node),
         .stack_base = nir_build_deref_var(b, state->traversal.stack_base),
         .stack_ptr = nir_build_deref_var(b, state->traversal.stack_ptr),
         .stack = nir_build_deref_var(b, state->traversal.stack),
         .instance_addr = nir_build_deref_var(b, state->traversal.instance_addr),
         .sbt_offset_and_flags = nir_build_deref_var(b, state->traversal.sbt_offset_and_flags),
      };

      struct lvp_ray_traversal_args args = {
         .root_bvh_base = accel_struct,
         .flags = flags,
         .cull_mask = nir_ishl_imm(b, cull_mask, 24),
         .origin = origin,
         .tmin = tmin,
         .dir = dir,
         .vars = vars,
         .aabb_cb = (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR) ?
                    NULL : lvp_handle_aabb_intersection,
         .triangle_cb = (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR) ?
                        NULL : lvp_handle_triangle_intersection,
         .data = compiler,
      };

      nir_push_if(b, nir_ine_imm(b, accel_struct, 0));
      lvp_build_ray_traversal(b, &args);
      nir_pop_if(b, NULL);
   }

   nir_push_if(b, nir_load_var(b, state->traversal.hit));
   {
      nir_def *skip_chit = nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
      nir_push_if(b, nir_inot(b, skip_chit));

      struct lvp_sbt_entry chit_entry = lvp_load_sbt_entry(
         b,
         nir_load_var(b, state->sbt_index),
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, chit_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
         struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->rt.stages[group->recursive_index]->nir;
         if (stage->info.stage != MESA_SHADER_CLOSEST_HIT)
            continue;

         nir_push_if(b, nir_ieq_imm(b, chit_entry.value, group->handle.index));
         lvp_call_ray_tracing_stage(b, compiler, stage);
         nir_pop_if(b, NULL);
      }

      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      struct lvp_sbt_entry miss_entry = lvp_load_sbt_entry(
         b,
         miss_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, miss_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->rt.group_count; i++) {
         struct lvp_ray_tracing_group *group = compiler->pipeline->rt.groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->rt.stages[group->recursive_index]->nir;
         if (stage->info.stage != MESA_SHADER_MISS)
            continue;

         nir_push_if(b, nir_ieq_imm(b, miss_entry.value, group->handle.index));
         lvp_call_ray_tracing_stage(b, compiler, stage);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);

   nir_store_var(b, state->stack_ptr, stack_ptr, 0x1);
}

static bool
lvp_lower_ray_tracing_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct lvp_ray_tracing_pipeline_compiler *compiler = data;
   struct lvp_ray_tracing_state *state = &compiler->state;

   if (instr->type == nir_instr_type_jump) {
      nir_jump_instr *jump = nir_instr_as_jump(instr);
      if (jump->type == nir_jump_halt) {
         jump->type = nir_jump_return;
         return true;
      }
      return false;
   } else if (instr->type != nir_instr_type_intrinsic) {
      return false;
   }

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   nir_def *def = NULL;

   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   /* Ray tracing instructions */
   case nir_intrinsic_execute_callable:
      lvp_execute_callable(b, compiler, intr);
      break;
   case nir_intrinsic_trace_ray:
      lvp_trace_ray(b, compiler, intr);
      break;
   case nir_intrinsic_ignore_ray_intersection: {
      nir_store_var(b, state->accept, nir_imm_false(b), 0x1);

      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   }
   case nir_intrinsic_terminate_ray: {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
      nir_store_var(b, state->terminate, nir_imm_true(b), 0x1);

      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   }
   /* Ray tracing system values */
   case nir_intrinsic_load_ray_launch_id:
      def = nir_load_global_invocation_id(b, 32);
      break;
   case nir_intrinsic_load_ray_launch_size:
      def = lvp_load_trace_ray_command_field(
         b, offsetof(VkTraceRaysIndirectCommand2KHR, width), 3, 32);
      break;
   case nir_intrinsic_load_shader_record_ptr:
      def = nir_load_var(b, state->shader_record_ptr);
      break;
   case nir_intrinsic_load_ray_t_min:
      def = nir_load_var(b, state->tmin);
      break;
   case nir_intrinsic_load_ray_t_max:
      def = nir_load_var(b, state->tmax);
      break;
   case nir_intrinsic_load_ray_world_origin:
      def = nir_load_var(b, state->origin);
      break;
   case nir_intrinsic_load_ray_world_direction:
      def = nir_load_var(b, state->dir);
      break;
   case nir_intrinsic_load_ray_instance_custom_index: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *custom_instance_and_mask = nir_build_load_global(
         b, 1, 32,
         nir_iadd_imm(b, instance_node_addr, offsetof(struct lvp_bvh_instance_node, custom_instance_and_mask)));
      def = nir_iand_imm(b, custom_instance_and_mask, 0xFFFFFF);
      break;
   }
   case nir_intrinsic_load_primitive_id:
      def = nir_load_var(b, state->primitive_id);
      break;
   case nir_intrinsic_load_ray_geometry_index:
      def = nir_load_var(b, state->geometry_id_and_flags);
      def = nir_iand_imm(b, def, 0xFFFFFFF);
      break;
   case nir_intrinsic_load_instance_id: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      def = nir_build_load_global(
         b, 1, 32, nir_iadd_imm(b, instance_node_addr, offsetof(struct lvp_bvh_instance_node, instance_id)));
      break;
   }
   case nir_intrinsic_load_ray_flags:
      def = nir_load_var(b, state->flags);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      def = nir_load_var(b, state->hit_kind);
      break;
   case nir_intrinsic_load_ray_world_to_object: {
      unsigned c = nir_intrinsic_column(intr);
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      lvp_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);

      nir_def *vals[3];
      for (unsigned i = 0; i < 3; ++i)
         vals[i] = nir_channel(b, wto_matrix[i], c);

      def = nir_vec(b, vals, 3);
      break;
   }
   case nir_intrinsic_load_ray_object_to_world: {
      unsigned c = nir_intrinsic_column(intr);
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_build_load_global(
            b, 4, 32,
            nir_iadd_imm(b, instance_node_addr, offsetof(struct lvp_bvh_instance_node, otw_matrix) + r * 16));
      def = nir_vec3(b, nir_channel(b, rows[0], c), nir_channel(b, rows[1], c), nir_channel(b, rows[2], c));
      break;
   }
   case nir_intrinsic_load_ray_object_origin: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      lvp_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      def = lvp_mul_vec3_mat(b, nir_load_var(b, state->origin), wto_matrix, true);
      break;
   }
   case nir_intrinsic_load_ray_object_direction: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      lvp_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      def = lvp_mul_vec3_mat(b, nir_load_var(b, state->dir), wto_matrix, false);
      break;
   }
   case nir_intrinsic_load_cull_mask:
      def = nir_iand_imm(b, nir_load_var(b, state->cull_mask), 0xFF);
      break;
   /* Ray tracing stack lowering */
   case nir_intrinsic_load_scratch: {
      nir_src_rewrite(&intr->src[0], nir_iadd(b, nir_load_var(b, state->stack_ptr), intr->src[0].ssa));
      return true;
   }
   case nir_intrinsic_store_scratch: {
      nir_src_rewrite(&intr->src[1], nir_iadd(b, nir_load_var(b, state->stack_ptr), intr->src[1].ssa));
      return true;
   }
   case nir_intrinsic_load_ray_triangle_vertex_positions: {
      def = lvp_load_vertex_position(
         b, nir_load_var(b, state->instance_addr), nir_load_var(b, state->primitive_id),
         nir_intrinsic_column(intr));
      break;
   }
   /* Internal system values */
   case nir_intrinsic_load_shader_call_data_offset_lvp:
      def = nir_load_var(b, state->shader_call_data_offset);
      break;
   default:
      return false;
   }

   if (def)
      nir_def_rewrite_uses(&intr->def, def);
   nir_instr_remove(instr);

   return true;
}

static bool
lvp_lower_ray_tracing_stack_base(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_load_ray_tracing_stack_base_lvp)
      return false;

   b->cursor = nir_after_instr(&instr->instr);

   nir_def_replace(&instr->def, nir_imm_int(b, b->shader->scratch_size));

   return true;
}

/* ── Device ray-tracing pipelines: a continuation dispatch loop ──────────
 *
 * On the RTU the pipeline is not a tree of function calls. Raygen, closest-hit,
 * miss and callable shaders are split at every traceRayEXT / executeCallableEXT
 * (nir_lower_shader_calls): the code after a call becomes a resume function and
 * the values live across it are spilled to a per-invocation ray-tracing stack.
 * The entry shader is then one loop over a "next function" id,
 *
 *    while (next != END) { run function[next]; if (next == TRAVERSE) trace; }
 *
 * so every stage is emitted once whatever the recursion depth, the warp
 * reconverges every iteration, and only one traversal site exists: a call
 * pushes its resume id on the stack and sets next to TRAVERSE (or to the
 * callable), the traversal picks the closest-hit or miss shader from the
 * shader binding table, and a finished shader pops its caller's resume id.
 * Any-hit and intersection shaders still run inline in the traversal's
 * candidate loop. The stack lives in device memory, sized per invocation from
 * the pipeline stack size.
 */

#define LVP_RT_FN_END       0u
#define LVP_RT_FN_TRAVERSE  1u
#define LVP_RT_FN_FIRST     2u
/* A caller's resume id sits between its frame and its callee's. */
#define LVP_RT_RETURN_SLOT  16u
#define LVP_RT_STACK_ALIGN  16u

struct lvp_rt_fn {
   nir_shader *nir;
   gl_shader_stage stage;
   uint32_t id;
   /* id of the stage's own function; resume k is base_id + 1 + k */
   uint32_t base_id;
};

/* A recursive stage split at its shader calls. */
struct lvp_rt_split {
   nir_shader *base;
   nir_shader **resumes;
   uint32_t num_resumes;
};

struct lvp_rt_cont {
   struct lvp_rt_fn *fns;
   uint32_t num_fns;
   /* per pipeline stage: the function a shader-group dispatch enters */
   uint32_t *stage_fn;
   struct hash_table *by_function;   /* nir_function * -> struct lvp_rt_fn * */
   nir_variable *next;
};

/* Every value a hit or miss shader reads about its ray is loaded on entry, so
 * one it reads after tracing again is its own ray's, not the inner ray's: the
 * loads become values the shader-call lowering keeps across the call. */
static bool
lvp_rt_move_ray_value(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_ray_instance_custom_index:
   case nir_intrinsic_load_ray_geometry_index:
   case nir_intrinsic_load_ray_hit_kind:
   case nir_intrinsic_load_ray_world_to_object:
   case nir_intrinsic_load_ray_object_to_world:
   case nir_intrinsic_load_ray_triangle_vertex_positions:
   case nir_intrinsic_load_cull_mask:
      nir_instr_move(nir_before_impl(b->impl), &instr->instr);
      return true;
   default:
      return lvp_move_ray_tracing_intrinsic(b, instr, data);
   }
}

/* Split one recursive stage at its shader calls. Returns the stage's own
 * function and its resume functions; *frame is the stack the stage adds to its
 * caller's: its largest frame plus the slot its own calls push. */
static nir_shader *
lvp_rt_split_stage(const nir_shader *stage, void *mem, nir_shader ***resumes,
                   uint32_t *num_resumes, uint32_t *frame)
{
   nir_shader *nir = nir_shader_clone(mem, stage);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lvp_rt_move_ray_value,
            nir_metadata_control_flow, NULL);

   const nir_lower_shader_calls_options opts = {
      .address_format = nir_address_format_32bit_offset,
      .stack_alignment = LVP_RT_STACK_ALIGN,
      .localized_loads = true,
   };
   *num_resumes = 0;
   *resumes = NULL;
   nir_lower_shader_calls(nir, &opts, resumes, num_resumes, mem);

   uint32_t size = nir->scratch_size;
   for (uint32_t i = 0; i < *num_resumes; i++)
      size = MAX2(size, (*resumes)[i]->scratch_size);
   *frame = ALIGN(size, LVP_RT_STACK_ALIGN) + (*num_resumes ? LVP_RT_RETURN_SLOT : 0);
   return nir;
}

static bool
lvp_rt_stage_is_recursive(gl_shader_stage stage)
{
   return stage == MESA_SHADER_RAYGEN || stage == MESA_SHADER_CLOSEST_HIT ||
          stage == MESA_SHADER_MISS || stage == MESA_SHADER_CALLABLE;
}

/* Split every recursive stage at its shader calls into split[] (allocated from
 * mem, kept for the pipeline's compile), and size the stack each stage adds and
 * the pipeline default (the Vulkan formula). */
static void
lvp_rt_stack_sizes(struct lvp_pipeline *pipeline, uint32_t max_recursion, void *mem,
                   struct lvp_rt_split *split)
{
   uint32_t n = pipeline->rt.stage_count;
   free(pipeline->rt.stage_stack_size);
   pipeline->rt.stage_stack_size = calloc(MAX2(n, 1), sizeof(uint32_t));
   if (!pipeline->rt.stage_stack_size)
      return;

   uint32_t rgen = 0, chit = 0, miss = 0, isec = 0, ahit = 0, call = 0;
   for (uint32_t i = 0; i < n; i++) {
      const nir_shader *stage = pipeline->rt.stages[i]->nir;
      uint32_t size;
      if (lvp_rt_stage_is_recursive(stage->info.stage)) {
         split[i].base = lvp_rt_split_stage(stage, mem, &split[i].resumes,
                                            &split[i].num_resumes, &size);
      } else {
         size = ALIGN(stage->scratch_size, LVP_RT_STACK_ALIGN);
      }
      pipeline->rt.stage_stack_size[i] = size;
      switch (stage->info.stage) {
      case MESA_SHADER_RAYGEN:       rgen = MAX2(rgen, size); break;
      case MESA_SHADER_CLOSEST_HIT:  chit = MAX2(chit, size); break;
      case MESA_SHADER_MISS:         miss = MAX2(miss, size); break;
      case MESA_SHADER_INTERSECTION: isec = MAX2(isec, size); break;
      case MESA_SHADER_ANY_HIT:      ahit = MAX2(ahit, size); break;
      case MESA_SHADER_CALLABLE:     call = MAX2(call, size); break;
      default: break;
      }
   }

   pipeline->rt.stack_size =
      rgen + MIN2(max_recursion, 1) * MAX3(chit, miss, isec + ahit) +
      MAX2((int)max_recursion - 1, 0) * MAX2(chit, miss) + 2 * call;
}

static struct lvp_rt_fn *
lvp_rt_fn_of(struct lvp_rt_cont *cont, nir_function_impl *impl)
{
   struct hash_entry *e = _mesa_hash_table_search(cont->by_function, impl->function);
   return e ? e->data : NULL;
}

/* next = the function the group with this handle enters for `stage`, or
 * `fallback` when no group of the pipeline matches. TRAVERSE never follows a
 * dispatch, so it stands for "no shader" there. */
static void
lvp_rt_dispatch_group(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
                      nir_def *handle, gl_shader_stage stage, nir_def *fallback)
{
   struct lvp_rt_cont *cont = compiler->cont;
   struct lvp_pipeline *pipeline = compiler->pipeline;
   nir_def *next = fallback;
   for (uint32_t i = 0; i < pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;
      if (pipeline->rt.stages[group->recursive_index]->nir->info.stage != stage)
         continue;
      next = nir_bcsel(b, nir_ieq_imm(b, handle, group->handle.index),
                       nir_imm_int(b, cont->stage_fn[group->recursive_index]), next);
   }
   nir_store_var(b, cont->next, next, 0x1);
}

/* Return to the caller: pop its resume id. `absolute` code is emitted after the
 * stage scratch accesses were rebased on the stack pointer, the rest before. */
static nir_def *
lvp_rt_pop(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler, bool absolute)
{
   nir_def *sp = nir_iadd_imm(b, nir_load_var(b, compiler->state.stack_ptr),
                              -(int)LVP_RT_RETURN_SLOT);
   nir_store_var(b, compiler->state.stack_ptr, sp, 0x1);
   return nir_load_scratch(b, 1, 32, absolute ? sp : nir_imm_int(b, 0),
                           .align_mul = LVP_RT_STACK_ALIGN);
}

/* A call from function `fn`: push its resume id above its frame and give the
 * callee the frame after it. The payload is addressed from the callee's frame. */
static void
lvp_rt_push(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler,
            const struct lvp_rt_fn *fn, nir_intrinsic_instr *call, nir_def *payload)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   uint32_t frame = ALIGN(nir_intrinsic_stack_size(call), LVP_RT_STACK_ALIGN);
   nir_def *sp = nir_load_var(b, state->stack_ptr);
   nir_store_scratch(b, nir_imm_int(b, fn->base_id + 1 + nir_intrinsic_call_idx(call)),
                     nir_iadd_imm(b, sp, frame), .align_mul = LVP_RT_STACK_ALIGN);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, sp, frame + LVP_RT_RETURN_SLOT), 0x1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int)(frame + LVP_RT_RETURN_SLOT)), 0x1);
}

struct lvp_rt_lower_state {
   struct lvp_ray_tracing_pipeline_compiler *compiler;
   const struct lvp_rt_fn *fn;
};

static bool
lvp_rt_lower_calls_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lvp_rt_lower_state *ls = data;
   struct lvp_ray_tracing_pipeline_compiler *compiler = ls->compiler;
   struct lvp_ray_tracing_state *state = &compiler->state;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_rt_trace_ray: {
      lvp_rt_push(b, compiler, ls->fn, intr, intr->src[10].ssa);
      nir_store_var(b, state->bvh_base, nir_u2u64(b, intr->src[0].ssa), 0x1);
      nir_store_var(b, state->flags, intr->src[1].ssa, 0x1);
      nir_store_var(b, state->cull_mask, intr->src[2].ssa, 0x1);
      nir_store_var(b, state->sbt_offset, nir_iand_imm(b, intr->src[3].ssa, 0xF), 0x1);
      nir_store_var(b, state->sbt_stride, nir_iand_imm(b, intr->src[4].ssa, 0xF), 0x1);
      nir_store_var(b, state->miss_index, nir_iand_imm(b, intr->src[5].ssa, 0xFFFF), 0x1);
      nir_store_var(b, state->origin, intr->src[6].ssa, 0x7);
      nir_store_var(b, state->tmin, intr->src[7].ssa, 0x1);
      nir_store_var(b, state->dir, intr->src[8].ssa, 0x7);
      nir_store_var(b, state->tmax, intr->src[9].ssa, 0x1);
      nir_store_var(b, compiler->cont->next, nir_imm_int(b, LVP_RT_FN_TRAVERSE), 0x1);
      break;
   }
   case nir_intrinsic_rt_execute_callable: {
      lvp_rt_push(b, compiler, ls->fn, intr, intr->src[1].ssa);
      struct lvp_sbt_entry entry = lvp_load_sbt_entry(
         b, intr->src[0].ssa,
         offsetof(VkTraceRaysIndirectCommand2KHR, callableShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 0x1);
      lvp_rt_dispatch_group(b, compiler, entry.value, MESA_SHADER_CALLABLE,
                            nir_imm_int(b, LVP_RT_FN_TRAVERSE));
      /* A record no callable answers returns at once. */
      nir_push_if(b, nir_ieq_imm(b, nir_load_var(b, compiler->cont->next), LVP_RT_FN_TRAVERSE));
      nir_store_var(b, compiler->cont->next, lvp_rt_pop(b, compiler, true), 0x1);
      nir_pop_if(b, NULL);
      break;
   }
   case nir_intrinsic_rt_resume:
      nir_store_var(b, state->stack_ptr,
                    nir_iadd_imm(b, nir_load_var(b, state->stack_ptr),
                                 -(int)ALIGN(nir_intrinsic_stack_size(intr), LVP_RT_STACK_ALIGN)),
                    0x1);
      break;
   default:
      return false;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/* Lower the shader calls of every loop function and end each one: raygen ends
 * the invocation, any other stage returns to its caller. */
static void
lvp_rt_lower_calls(struct lvp_ray_tracing_pipeline_compiler *compiler, nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      const struct lvp_rt_fn *fn = lvp_rt_fn_of(compiler->cont, impl);
      if (!fn)
         continue;
      struct lvp_rt_lower_state ls = { .compiler = compiler, .fn = fn };
      nir_function_intrinsics_pass(impl, lvp_rt_lower_calls_instr, nir_metadata_none, &ls);

      /* Only a fall-through end needs it: a function that ends in a jump left
       * through a shader call, which already chose the next function. */
      nir_instr *last = nir_block_last_instr(nir_impl_last_block(impl));
      if (last && last->type == nir_instr_type_jump) {
         nir_progress(true, impl, nir_metadata_none);
         continue;
      }
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      if (fn->stage == MESA_SHADER_RAYGEN)
         nir_store_var(&b, compiler->cont->next, nir_imm_int(&b, LVP_RT_FN_END), 0x1);
      else
         nir_store_var(&b, compiler->cont->next, lvp_rt_pop(&b, compiler, true), 0x1);
      nir_progress(true, impl, nir_metadata_none);
   }
}

/* The one traversal site: trace the ray the last call staged, then enter the
 * closest-hit or miss shader its shader-binding-table record names, or return
 * to the caller when there is none. Lanes whose ray configuration differs are
 * traced one configuration at a time: the RTU takes flags, cull mask and scene
 * once per trace. */
static void
lvp_rt_traverse(nir_builder *b, struct lvp_ray_tracing_pipeline_compiler *compiler)
{
   struct lvp_ray_tracing_state *state = &compiler->state;
   struct lvp_rt_cont *cont = compiler->cont;

   lvp_ray_traversal_state_init(b->impl, &state->traversal);
   nir_store_var(b, state->traversal.hit, nir_imm_false(b), 0x1);

   nir_def *accel = nir_load_var(b, state->bvh_base);
   uint32_t skip = 0;
   if (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
      skip |= SpvRayFlagsSkipTrianglesKHRMask;
   if (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
      skip |= SpvRayFlagsSkipAABBsKHRMask;
   nir_def *flags = nir_ior_imm(b, nir_load_var(b, state->flags), skip);
   nir_def *cull = nir_load_var(b, state->cull_mask);
   nir_def *scene = nir_u2u32(b, accel);

   /* The loop's exit is warp-uniform (no lane left to trace); each pass traces
    * the lanes sharing the first remaining lane's configuration. */
   nir_variable *todo = nir_local_variable_create(b->impl, glsl_bool_type(), "rt_todo");
   nir_store_var(b, todo, nir_ine_imm(b, accel, 0), 0x1);
   nir_push_loop(b);
   {
      nir_break_if(b, nir_inot(b, nir_vote_any(b, 1, nir_load_var(b, todo))));
      nir_push_if(b, nir_load_var(b, todo));
      {
         nir_def *same = nir_iand(b,
            nir_ieq(b, flags, nir_read_first_invocation(b, flags)),
            nir_iand(b, nir_ieq(b, cull, nir_read_first_invocation(b, cull)),
                        nir_ieq(b, scene, nir_read_first_invocation(b, scene))));
         nir_push_if(b, same);
         {
            lvp_trace_ray_rtu(b, compiler, accel, flags, cull,
                              nir_load_var(b, state->origin), nir_load_var(b, state->tmin),
                              nir_load_var(b, state->dir), nir_load_var(b, state->tmax));
            nir_store_var(b, todo, nir_imm_false(b), 0x1);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   nir_def *hit = nir_load_var(b, state->traversal.hit);
   nir_def *skip_chit = nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
   nir_push_if(b, nir_iand(b, hit, nir_inot(b, skip_chit)));
   {
      struct lvp_sbt_entry entry = lvp_load_sbt_entry(
         b, nir_load_var(b, state->sbt_index),
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct lvp_ray_tracing_group_handle, index));
      nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 0x1);
      lvp_rt_dispatch_group(b, compiler, entry.value, MESA_SHADER_CLOSEST_HIT,
                            nir_imm_int(b, LVP_RT_FN_TRAVERSE));
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, nir_inot(b, hit));
      {
         struct lvp_sbt_entry entry = lvp_load_sbt_entry(
            b, nir_load_var(b, state->miss_index),
            offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
            offsetof(struct lvp_ray_tracing_group_handle, index));
         nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 0x1);
         lvp_rt_dispatch_group(b, compiler, entry.value, MESA_SHADER_MISS,
                               nir_imm_int(b, LVP_RT_FN_TRAVERSE));
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, cont->next, nir_imm_int(b, LVP_RT_FN_TRAVERSE), 0x1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   /* No shader to enter (TRAVERSE stands for "none" here): back to the caller. */
   nir_push_if(b, nir_ieq_imm(b, nir_load_var(b, cont->next), LVP_RT_FN_TRAVERSE));
   nir_store_var(b, cont->next, lvp_rt_pop(b, compiler, false), 0x1);
   nir_pop_if(b, NULL);
}

static nir_shader *
lvp_build_ray_tracing_pipeline(struct lvp_pipeline *pipeline,
                               const VkRayTracingPipelineCreateInfoKHR *create_info,
                               const uint16_t workgroup_size[3]);

static void
lvp_compile_ray_tracing_pipeline_rtu(struct lvp_pipeline *pipeline,
                                     const VkRayTracingPipelineCreateInfoKHR *create_info,
                                     const struct lvp_rt_split *split)
{
   struct pipe_screen *pscreen = pipeline->device->pscreen;
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE,
      pscreen->get_compiler_options(pscreen, PIPE_SHADER_IR_NIR, MESA_SHADER_COMPUTE),
      "ray tracing pipeline");
   nir_builder *b = &_b;

   /* A two-dimensional tile of one warp: neighbouring launch cells trace
    * neighbouring rays together. */
   unsigned warp = MAX2(pscreen->compute_caps.subgroup_sizes, 1);
   b->shader->info.workgroup_size[0] = MIN2(warp, 8);
   b->shader->info.workgroup_size[1] = MAX2(warp / 8, 1);

   void *mem = ralloc_context(NULL);
   struct lvp_rt_cont cont = { 0 };
   struct lvp_ray_tracing_pipeline_compiler compiler = {
      .pipeline = pipeline,
      .flags = vk_rt_pipeline_create_flags(create_info),
      .cont = &cont,
   };
   lvp_ray_tracing_state_init(b->shader, &compiler.state);
   compiler.functions = _mesa_pointer_hash_table_create(mem);
   cont.by_function = _mesa_pointer_hash_table_create(mem);
   cont.next = nir_variable_create(b->shader, nir_var_shader_temp, glsl_uint_type(), "next");
   cont.stage_fn = rzalloc_array(mem, uint32_t, MAX2(pipeline->rt.stage_count, 1));

   /* The loop functions of every recursive stage a group uses (the stages were
    * split when the pipeline's stack was sized). */
   uint32_t max_fns = LVP_RT_FN_FIRST;
   bool *used = rzalloc_array(mem, bool, MAX2(pipeline->rt.stage_count, 1));
   for (uint32_t i = 0; i < pipeline->rt.group_count; i++) {
      uint32_t s = pipeline->rt.groups[i].recursive_index;
      if (s == VK_SHADER_UNUSED_KHR || used[s] || !split[s].base)
         continue;
      used[s] = true;
      max_fns += 1 + split[s].num_resumes;
   }
   cont.fns = rzalloc_array(mem, struct lvp_rt_fn, max_fns);
   uint32_t id = LVP_RT_FN_FIRST;
   for (uint32_t s = 0; s < pipeline->rt.stage_count; s++) {
      if (!used[s])
         continue;
      cont.stage_fn[s] = id;
      gl_shader_stage stage = split[s].base->info.stage;
      uint32_t base_id = id;
      for (uint32_t r = 0; r <= split[s].num_resumes; r++) {
         struct lvp_rt_fn *fn = &cont.fns[cont.num_fns++];
         fn->nir = r == 0 ? split[s].base : split[s].resumes[r - 1];
         fn->stage = stage;
         fn->id = id++;
         fn->base_id = base_id;
      }
   }

   nir_def *launch_id = nir_load_ray_launch_id(b);
   nir_def *launch_size = nir_load_ray_launch_size(b);
   nir_def *oob = nir_ige(b, nir_channel(b, launch_id, 0), nir_channel(b, launch_size, 0));
   oob = nir_ior(b, oob, nir_ige(b, nir_channel(b, launch_id, 1), nir_channel(b, launch_size, 1)));
   oob = nir_ior(b, oob, nir_ige(b, nir_channel(b, launch_id, 2), nir_channel(b, launch_size, 2)));
   nir_push_if(b, oob);
   nir_jump(b, nir_jump_return);
   nir_pop_if(b, NULL);

   nir_store_var(b, compiler.state.stack_ptr, nir_load_ray_tracing_stack_base_lvp(b), 0x1);

   struct lvp_sbt_entry raygen_entry = lvp_load_sbt_entry(
      b, NULL, offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, compiler.state.shader_record_ptr, raygen_entry.shader_record_ptr, 0x1);
   lvp_rt_dispatch_group(b, &compiler, raygen_entry.value, MESA_SHADER_RAYGEN,
                         nir_imm_int(b, LVP_RT_FN_END));

   nir_push_loop(b);
   {
      nir_def *next = nir_load_var(b, cont.next);
      nir_break_if(b, nir_ieq_imm(b, next, LVP_RT_FN_END));
      for (uint32_t f = 0; f < cont.num_fns; f++) {
         nir_push_if(b, nir_ieq_imm(b, next, cont.fns[f].id));
         lvp_call_ray_tracing_stage(b, &compiler, cont.fns[f].nir);
         nir_pop_if(b, NULL);
      }
      nir_push_if(b, nir_ieq_imm(b, nir_load_var(b, cont.next), LVP_RT_FN_TRAVERSE));
      lvp_rt_traverse(b, &compiler);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   for (uint32_t f = 0; f < cont.num_fns; f++) {
      struct hash_entry *e = _mesa_hash_table_search(compiler.functions, cont.fns[f].nir);
      assert(e);
      _mesa_hash_table_insert(cont.by_function, e->data, &cont.fns[f]);
   }

   /* Stage intrinsics and frame-relative stack accesses first, then the calls,
    * whose stack accesses are absolute. */
   nir_shader_instructions_pass(b->shader, lvp_lower_ray_tracing_instr, nir_metadata_none, &compiler);
   lvp_rt_lower_calls(&compiler, b->shader);

   NIR_PASS(_, b->shader, nir_lower_returns);

   const struct nir_lower_compute_system_values_options compute_system_values = {0};
   NIR_PASS(_, b->shader, nir_lower_compute_system_values, &compute_system_values);
   NIR_PASS(_, b->shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);

   lvp_shader_optimize(b->shader);

   NIR_PASS(_, b->shader, nir_lower_vars_to_explicit_types,
            nir_var_shader_temp, glsl_get_natural_size_align_bytes);
   NIR_PASS(_, b->shader, nir_lower_explicit_io, nir_var_shader_temp,
            nir_address_format_32bit_offset);

   /* The stack starts after the entry shader's own variables. */
   b->shader->scratch_size = ALIGN(b->shader->scratch_size, LVP_RT_STACK_ALIGN);
   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lvp_lower_ray_tracing_stack_base,
            nir_metadata_control_flow, NULL);
   pipeline->rt.scratch_base = b->shader->scratch_size;
   b->shader->scratch_size += pipeline->rt.stack_size;

   lvp_shader_optimize(b->shader);

   /* The driver's software fallback runs the same launch -- same workgroup,
    * same trace-rays command -- through lavapipe's own traversal. */
   struct lvp_shader *shader = &pipeline->shaders[MESA_SHADER_RAYGEN];
   lvp_shader_init(shader, b->shader);
   shader->ray_tracing_launch = true;
   nir_shader *fallback = lvp_build_ray_tracing_pipeline(pipeline, create_info,
                                                         b->shader->info.workgroup_size);
   shader->shader_cso = lvp_shader_compile_with_fallback(
      pipeline->device, shader, nir_shader_clone(NULL, shader->pipeline_nir->nir), fallback, false);
   ralloc_free(mem);
}

/* The pipeline as one compute shader walking lavapipe's BVH in software. */
static nir_shader *
lvp_build_ray_tracing_pipeline(struct lvp_pipeline *pipeline,
                               const VkRayTracingPipelineCreateInfoKHR *create_info,
                               const uint16_t workgroup_size[3])
{
   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE,
      pipeline->device->pscreen->get_compiler_options(pipeline->device->pscreen, PIPE_SHADER_IR_NIR, MESA_SHADER_COMPUTE),
      "ray tracing pipeline");
   nir_builder *b = &_b;

   for (unsigned i = 0; i < 3; i++)
      b->shader->info.workgroup_size[i] = workgroup_size[i];

   struct lvp_ray_tracing_pipeline_compiler compiler = {
      .pipeline = pipeline,
      .flags = vk_rt_pipeline_create_flags(create_info),
   };
   lvp_ray_tracing_state_init(b->shader, &compiler.state);
   compiler.functions = _mesa_pointer_hash_table_create(NULL);

   nir_def *launch_id = nir_load_ray_launch_id(b);
   nir_def *launch_size = nir_load_ray_launch_size(b);
   nir_def *oob = nir_ige(b, nir_channel(b, launch_id, 0), nir_channel(b, launch_size, 0));
   oob = nir_ior(b, oob, nir_ige(b, nir_channel(b, launch_id, 1), nir_channel(b, launch_size, 1)));
   oob = nir_ior(b, oob, nir_ige(b, nir_channel(b, launch_id, 2), nir_channel(b, launch_size, 2)));

   nir_push_if(b, oob);
   nir_jump(b, nir_jump_return);
   nir_pop_if(b, NULL);

   nir_store_var(b, compiler.state.stack_ptr, nir_load_ray_tracing_stack_base_lvp(b), 0x1);

   struct lvp_sbt_entry raygen_entry = lvp_load_sbt_entry(
      b,
      NULL,
      offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress),
      offsetof(struct lvp_ray_tracing_group_handle, index));
   nir_store_var(b, compiler.state.shader_record_ptr, raygen_entry.shader_record_ptr, 0x1);

   for (uint32_t i = 0; i < pipeline->rt.group_count; i++) {
      struct lvp_ray_tracing_group *group = pipeline->rt.groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;

      nir_shader *stage = pipeline->rt.stages[group->recursive_index]->nir;

      if (stage->info.stage != MESA_SHADER_RAYGEN)
         continue;

      nir_push_if(b, nir_ieq_imm(b, raygen_entry.value, group->handle.index));
      lvp_call_ray_tracing_stage(b, &compiler, stage);
      nir_pop_if(b, NULL);
   }

   nir_shader_instructions_pass(b->shader, lvp_lower_ray_tracing_instr, nir_metadata_none, &compiler);
   /* Ray queries a driver kept for itself (the stages were compiled for it)
    * walk in software here too; elsewhere the stages already lowered them. */
   NIR_PASS(_, b->shader, lvp_nir_lower_ray_queries);

   NIR_PASS(_, b->shader, nir_lower_returns);

   const struct nir_lower_compute_system_values_options compute_system_values = {0};
   NIR_PASS(_, b->shader, nir_lower_compute_system_values, &compute_system_values);
   NIR_PASS(_, b->shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);

   lvp_shader_optimize(b->shader);

   NIR_PASS(_, b->shader, nir_lower_vars_to_explicit_types,
            nir_var_shader_temp,
            glsl_get_natural_size_align_bytes);

   NIR_PASS(_, b->shader, nir_lower_explicit_io, nir_var_shader_temp,
            nir_address_format_32bit_offset);

   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lvp_lower_ray_tracing_stack_base,
            nir_metadata_control_flow, NULL);

   /* We can not support dynamic stack sizes, assume the worst. */
   b->shader->scratch_size +=
      compiler.raygen_size +
      MIN2(create_info->maxPipelineRayRecursionDepth, 1) * MAX3(compiler.chit_size, compiler.miss_size, compiler.isec_size + compiler.ahit_size) +
      MAX2(0, (int)create_info->maxPipelineRayRecursionDepth - 1) * MAX2(compiler.chit_size, compiler.miss_size) + 31 * compiler.callable_size;

   lvp_shader_optimize(b->shader);

   _mesa_hash_table_destroy(compiler.functions, NULL);
   return b->shader;
}

static void
lvp_compile_ray_tracing_pipeline(struct lvp_pipeline *pipeline,
                                 const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   static const uint16_t workgroup_size[3] = { 8, 1, 1 };
   nir_shader *nir = lvp_build_ray_tracing_pipeline(pipeline, create_info, workgroup_size);
   struct lvp_shader *shader = &pipeline->shaders[MESA_SHADER_RAYGEN];
   lvp_shader_init(shader, nir);
   shader->shader_cso = lvp_shader_compile(pipeline->device, shader,
                                           nir_shader_clone(NULL, shader->pipeline_nir->nir), false);
}

static VkResult
lvp_create_ray_tracing_pipeline(VkDevice _device, const VkAllocationCallbacks *allocator,
                                const VkRayTracingPipelineCreateInfoKHR *create_info,
                                VkPipeline *out_pipeline)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   VK_FROM_HANDLE(lvp_pipeline_layout, layout, create_info->layout);

   VkResult result = VK_SUCCESS;

   struct lvp_pipeline *pipeline = vk_zalloc2(&device->vk.alloc, allocator, sizeof(struct lvp_pipeline), 8,
                                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pipeline)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   vk_object_base_init(&device->vk, &pipeline->base,
                       VK_OBJECT_TYPE_PIPELINE);

   vk_pipeline_layout_ref(&layout->vk);

   pipeline->device = device;
   pipeline->layout = layout;
   pipeline->type = LVP_PIPELINE_RAY_TRACING;
   pipeline->flags = vk_rt_pipeline_create_flags(create_info);

   pipeline->rt.stage_count = create_info->stageCount;
   pipeline->rt.group_count = create_info->groupCount;
   if (create_info->pLibraryInfo) {
      for (uint32_t i = 0; i < create_info->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(lvp_pipeline, library, create_info->pLibraryInfo->pLibraries[i]);
         pipeline->rt.stage_count += library->rt.stage_count;
         pipeline->rt.group_count += library->rt.group_count;
      }
   }

   pipeline->rt.stages = calloc(pipeline->rt.stage_count, sizeof(struct lvp_pipeline_nir *));
   pipeline->rt.groups = calloc(pipeline->rt.group_count, sizeof(struct lvp_ray_tracing_group));
   if (!pipeline->rt.stages || !pipeline->rt.groups) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   result = lvp_compile_ray_tracing_stages(pipeline, create_info);
   if (result != VK_SUCCESS)
      goto fail;

   lvp_init_ray_tracing_groups(pipeline, create_info);

   if (lvp_driver_ray_queries(device->pscreen, MESA_SHADER_RAYGEN)) {
      if (create_info->pDynamicState) {
         for (uint32_t i = 0; i < create_info->pDynamicState->dynamicStateCount; i++)
            if (create_info->pDynamicState->pDynamicStates[i] ==
                VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR)
               pipeline->rt.dynamic_stack_size = true;
      }
      void *split_mem = ralloc_context(NULL);
      struct lvp_rt_split *split =
         rzalloc_array(split_mem, struct lvp_rt_split, MAX2(pipeline->rt.stage_count, 1));
      lvp_rt_stack_sizes(pipeline, create_info->maxPipelineRayRecursionDepth, split_mem, split);
      if (!pipeline->rt.stage_stack_size) {
         ralloc_free(split_mem);
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }
      if (!(pipeline->flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR))
         lvp_compile_ray_tracing_pipeline_rtu(pipeline, create_info, split);
      ralloc_free(split_mem);
   } else if (!(pipeline->flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)) {
      lvp_compile_ray_tracing_pipeline(pipeline, create_info);
   }

   *out_pipeline = lvp_pipeline_to_handle(pipeline);

   return VK_SUCCESS;

fail:
   lvp_pipeline_destroy(device, pipeline, false);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_CreateRayTracingPipelinesKHR(
   VkDevice device,
   VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      VkResult tmp_result = lvp_create_ray_tracing_pipeline(
         device, pAllocator, pCreateInfos + i, pPipelines + i);

      if (tmp_result != VK_SUCCESS) {
         result = tmp_result;
         pPipelines[i] = VK_NULL_HANDLE;

         if (vk_rt_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR)
            break;
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}


VKAPI_ATTR VkResult VKAPI_CALL
lvp_GetRayTracingShaderGroupHandlesKHR(
    VkDevice _device,
    VkPipeline _pipeline,
    uint32_t firstGroup,
    uint32_t groupCount,
    size_t dataSize,
    void *pData)
{
   VK_FROM_HANDLE(lvp_pipeline, pipeline, _pipeline);

   uint8_t *data = pData;
   memset(data, 0, dataSize);

   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(data + i * LVP_RAY_TRACING_GROUP_HANDLE_SIZE,
             pipeline->rt.groups + firstGroup + i,
             sizeof(struct lvp_ray_tracing_group_handle));
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
lvp_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice device,
   VkPipeline pipeline,
   uint32_t firstGroup,
   uint32_t groupCount,
   size_t dataSize,
   void *pData)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
lvp_GetRayTracingShaderGroupStackSizeKHR(
   VkDevice device,
   VkPipeline _pipeline,
   uint32_t group,
   VkShaderGroupShaderKHR groupShader)
{
   VK_FROM_HANDLE(lvp_pipeline, pipeline, _pipeline);
   if (!pipeline->rt.stage_stack_size || group >= pipeline->rt.group_count)
      return 4;

   const struct lvp_ray_tracing_group *g = pipeline->rt.groups + group;
   uint32_t stage = VK_SHADER_UNUSED_KHR;
   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      stage = g->recursive_index;
      break;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      stage = g->ahit_index;
      break;
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      stage = g->isec_index;
      break;
   default:
      break;
   }
   return stage < pipeline->rt.stage_count ? pipeline->rt.stage_stack_size[stage] : 0;
}
