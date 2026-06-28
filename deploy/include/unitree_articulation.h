// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "isaaclab/assets/articulation/articulation.h"

namespace unitree
{

template <typename LowStatePtr>
class BaseArticulation : public isaaclab::Articulation
{
public:
    BaseArticulation(LowStatePtr lowstate_)
    : lowstate(lowstate_)
    {
        data.joystick = &lowstate->joystick;
    }

    void update() override
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        // base_angular_velocity
        for(int i(0); i<3; i++) {
            data.root_ang_vel_b[i] = lowstate->msg_.imu_state().gyroscope()[i];
        }
        // project_gravity_body
        data.root_quat_w = Eigen::Quaternionf(
            lowstate->msg_.imu_state().quaternion()[0],
            lowstate->msg_.imu_state().quaternion()[1],
            lowstate->msg_.imu_state().quaternion()[2],
            lowstate->msg_.imu_state().quaternion()[3]
        );
        data.projected_gravity_b = data.root_quat_w.conjugate() * data.GRAVITY_VEC_W;
        // joint positions and velocities
        for(int i(0); i< data.joint_ids_map.size(); i++) {
            data.joint_pos[i] = lowstate->msg_.motor_state()[data.joint_ids_map[i]].q();
            data.joint_vel[i] = lowstate->msg_.motor_state()[data.joint_ids_map[i]].dq();
        }
        // base height (estimated from foot contact)
        data.root_pos_w[2] = 0.28f; // 暂时用这个估算
        // const float L1 = 0.213f;
        // const float L2 = 0.213f;
        // const float HIP_OFFSET = 0.08f;

        // int thigh_ids[4] = {5, 4, 6, 7};
        // int calf_ids[4]  = {9, 8, 10, 11};

        // float height_sum = 0.0f;
        // for(int leg = 0; leg < 4; leg++) {
        //     float thigh = data.joint_pos[thigh_ids[leg]];
        //     float calf  = data.joint_pos[calf_ids[leg]];
        //     float h = HIP_OFFSET + L1 * std::cos(thigh) + L2 * std::cos(thigh + calf);
        //     height_sum += h;
        // }
        // float raw_height = height_sum / 4.0f;

        // // 低通滤波，alpha越小越平滑
        // static float filtered_height = 0.28f;
        // const float alpha = 0.1f;
        // filtered_height = alpha * raw_height + (1.0f - alpha) * filtered_height;

        // data.root_pos_w[2] = filtered_height;
        // contact forces from foot force sensors
        if(data.contact_forces.size() != 4) data.contact_forces.resize(4);
        for(int i(0); i < 4; i++) {
            data.contact_forces[i] = lowstate->msg_.foot_force()[i];
        }
    }

    LowStatePtr lowstate;
};

}
