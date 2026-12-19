#include "core/registration.h"
#include "flash_kda.h"

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY(_flashkda_C, m) {
  m.def("get_workspace_size(int T_total, int H, int N=1) -> int");
  m.def(
      "fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, "
      "Tensor(a!) out, Tensor(c!) workspace, Tensor A_log, Tensor dt_bias, "
      "float lower_bound, Tensor cu_seqlens, "
      "Tensor? initial_state=None, Tensor(b!)? final_state=None, "
      "Tensor(d!)? checkpoint_state=None, "
      "Tensor? checkpoint_offsets=None) -> ()");
#ifdef FLASHKDA_HAS_FUSED_CONV1D
  m.def(
      "fwd_fused_conv1d(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "float scale, Tensor(a!) out, Tensor(f!) v_conv_out, "
      "Tensor(c!) workspace, Tensor A_log, Tensor dt_bias, "
      "float lower_bound, Tensor cu_seqlens, "
      "Tensor conv_weight, Tensor(e!) conv_state, Tensor conv_state_indices, "
      "Tensor? conv_bias=None, Tensor? has_initial_state=None, "
      "int null_block_id=-1, "
      "Tensor? initial_state=None, Tensor(b!)? final_state=None, "
      "Tensor(d!)? checkpoint_state=None, "
      "Tensor? checkpoint_offsets=None) -> ()");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(_flashkda_C, CompositeExplicitAutograd, m) {
  m.impl("get_workspace_size", TORCH_BOX(&get_workspace_size));
}

STABLE_TORCH_LIBRARY_IMPL(_flashkda_C, CUDA, m) {
  m.impl("fwd", TORCH_BOX(&fwd));
#ifdef FLASHKDA_HAS_FUSED_CONV1D
  m.impl("fwd_fused_conv1d", TORCH_BOX(&fwd_fused_conv1d));
#endif
}

REGISTER_EXTENSION(_flashkda_C)
