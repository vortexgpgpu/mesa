/*
 * Copyright © 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "lvp_nir.h"
#include "lvp_private.h"

#include "vk_pipeline.h"

#include "nir.h"
#include "nir_builder.h"

struct state {
   struct lvp_device *device;
   struct vk_pipeline_robustness_state *robustness;
};

/* Mark a buffer access in bounds when the pipeline does not ask it to be
 * robust, and as possibly through a null descriptor when those exist. */
static void
mark(nir_intrinsic_instr *instr, VkPipelineRobustnessBufferBehaviorEXT behavior,
     bool null_descriptors)
{
   enum gl_access_qualifier access = nir_intrinsic_access(instr);
   if (behavior == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED)
      access |= ACCESS_IN_BOUNDS;
   if (null_descriptors)
      access |= ACCESS_MAY_BE_NULL;
   nir_intrinsic_set_access(instr, access);
}

static bool
pass(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   struct state *state = data;
   const struct vk_pipeline_robustness_state *rs = state->robustness;

   switch (instr->intrinsic) {
   case nir_intrinsic_load_ubo:
      mark(instr, rs->uniform_buffers, rs->null_uniform_buffer_descriptor);
      break;

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_store_ssbo:
      mark(instr, rs->storage_buffers, rs->null_storage_buffer_descriptor);
      break;

   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      /* A texel buffer is a buffer: its bounds follow buffer robustness. An
       * image store is never in bounds by assumption: Vulkan discards a write
       * whose coordinates are outside the image ("Image Writes") whatever
       * robustness the pipeline asks for, which governs only reads, and
       * shaders rely on it (a 16x16 grid storing past an 80x60 image). */
      const bool buf = nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_BUF;
      const bool store = instr->intrinsic == nir_intrinsic_bindless_image_store ||
                         instr->intrinsic == nir_intrinsic_image_deref_store;
      const bool robust = buf
         ? rs->storage_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED
         : store || rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED;
      enum gl_access_qualifier access = nir_intrinsic_access(instr);
      if (!robust)
         access |= ACCESS_IN_BOUNDS;
      if (state->device->vk.enabled_features.nullDescriptor)
         access |= ACCESS_MAY_BE_NULL;
      nir_intrinsic_set_access(instr, access);
      break;
   }

   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      if (state->device->vk.enabled_features.nullDescriptor)
         nir_intrinsic_set_access(instr, nir_intrinsic_access(instr) | ACCESS_MAY_BE_NULL);
      break;

   default:
      break;
   }

   return false;
}

bool
lvp_nir_opt_robustness(struct nir_shader *shader, struct lvp_device *device,
                       struct vk_pipeline_robustness_state *robustness)
{
   struct state state = {
      .device = device,
      .robustness = robustness,
   };

   return nir_shader_intrinsics_pass(shader, pass, nir_metadata_all, &state);
}
