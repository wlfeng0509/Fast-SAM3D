import torch


def faster_init(num_steps):
    """
    Initialize Faster state for the slat generator.
    """
    faster_dic = {}
    faster_state = {
        "k": None,
        "prev_x": None,
        "prev_v": None,
        "prev_prev_x": None,
        "error": None,
        "feature": None,
        "easy": None,
    }

    faster_dic["thresh"] = 1.0
    faster_dic["dir_weight"] = 0.5
    faster_dic["faster_counter"] = 0
    faster_dic["cache"] = faster_state
    faster_dic["faster_enabled"] = True

    faster_dic["max_order"] = 2
    faster_dic["first_enhance"] = 1

    current = {}
    current["type"] = None
    current["activated_steps"] = []
    current["step"] = 0
    current["num_steps"] = num_steps
    current["use_token"] = True
    current["is_token_active"] = False
    current["num_to_skip"] = 0
    current["cache_indices"] = None
    current["fast_update_indices"] = None

    return faster_dic, current


def faster_cal_type(faster_dic, current, input):
    faster_state = faster_dic["cache"]
    x_t = input
    is_first_steps = current["step"] < faster_dic["first_enhance"]
    should_calc = True
    reason = "warmup_full"
    current_error = None
    accumulated_error = faster_state["error"]

    if not is_first_steps:
        has_history = (
            faster_state["prev_x"] is not None
            and faster_state["prev_v"] is not None
            and faster_state["prev_prev_x"] is not None
        )
        if has_history:
            delta_x = x_t - faster_state["prev_x"]
            input_change_mag = delta_x.abs().mean()

            if faster_state["k"] is not None:
                output_norm = faster_state["prev_v"].abs().mean() + 1e-6
                mag_error = faster_state["k"] * (input_change_mag / output_norm)
                current_step_error = mag_error
                faster_state["error"] += current_step_error
                # Read the two trace scalars and exact device comparison together.
                reached = faster_state["error"] >= faster_dic["thresh"]
                current_error, accumulated_error, flag = (
                    torch.stack((current_step_error, faster_state["error"], reached))
                    .detach()
                    .cpu()
                    .flatten()
                    .tolist()
                )
                should_calc = bool(flag)
                if should_calc:
                    reason = "accumulated_error_reached_threshold"
                else:
                    reason = "accumulated_error_below_threshold"
            else:
                should_calc = True
                reason = "missing_sensitivity_k"
        else:
            should_calc = True
            reason = "missing_history"

    if should_calc:
        faster_state["error"] = 0
        current["type"] = "full"
        faster_dic["faster_counter"] = 0
        current["activated_steps"].append(current["step"])
    else:
        current["type"] = "faster"
        faster_dic["faster_counter"] += 1

    current["reason"] = reason
    current["current_error"] = current_error
    current["accumulated_error"] = accumulated_error
    return should_calc
