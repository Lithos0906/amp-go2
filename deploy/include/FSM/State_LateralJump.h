// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.
#pragma once
#include "FSM/State_RLBase.h"

class State_LateralJump : public State_RLBase
{
public:
    State_LateralJump(int state_mode, std::string state_string)
    : State_RLBase(state_mode, state_string) {}

    void run()
    {
        // LB pressed once → enable in-place jump mode (zero velocity command)
        if (lowstate->joystick.LB.on_pressed) {
            env->in_place_mode = true;
        }
        // RB pressed once → disable in-place jump mode (restore joystick control)
        if (lowstate->joystick.RB.on_pressed) {
            env->in_place_mode = false;
        }
        // Call parent run()
        State_RLBase::run();
    }
};
REGISTER_FSM(State_LateralJump)