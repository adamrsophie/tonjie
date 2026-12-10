// Full fit: validation, reference point, proposal, target, and accept passes (spec 3, 6 to 12).
#ifndef TONJIE_FIT_HPP
#define TONJIE_FIT_HPP

#include "status.hpp"
#include "tonjie_abi.h"

namespace tonjie {

/// Implements tj_engine::fit. Validates model, config, and output in the order of spec
/// section 3, then runs the four timed passes of spec section 11.
tj_status fit(const tj_model* model, const tj_sampler_config* config, tj_fit_output* output,
              Error& err);

}  // namespace tonjie

#endif  // TONJIE_FIT_HPP
