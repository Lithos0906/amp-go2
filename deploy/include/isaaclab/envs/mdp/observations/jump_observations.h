#pragma once
#include "isaaclab/envs/mdp/observations/observations.h"

namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(base_pos_z)
{
    auto & asset = env->robot;
    std::vector<float> obs(1);
    obs[0] = asset->data.root_pos_w[2];
    return obs;
}

REGISTER_OBSERVATION(contact_state)
{
    auto & asset = env->robot;
    float threshold = 1.0f;
    try { threshold = params["threshold"].as<float>(); } catch(...) {}
    std::vector<int> body_ids;
    try { body_ids = params["sensor_cfg"]["body_ids"].as<std::vector<int>>(); } catch(...) {}
    std::vector<float> obs(body_ids.size());
    for(size_t i = 0; i < body_ids.size(); ++i) {
        obs[i] = (asset->data.contact_forces[body_ids[i]] > threshold) ? 1.0f : 0.0f;
    }
    return obs;
}

}
}
