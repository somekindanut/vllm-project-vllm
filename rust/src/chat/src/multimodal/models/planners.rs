// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image planners for specs `llm-multimodal` provides whose processors keep
//! their layout arithmetic private.
//!
//! Each planner ports its processor's layout from image sizes and the
//! checkpoint's configs, and hands it to the spec's replacements through
//! `PlannerParts::plan_layout`.
//! The registry parity test checks every planner against full preprocessing,
//! so a dependency bump that changes a processor's layout fails there. Drop a
//! port once `llm-multimodal` exposes the layout it computes.

pub(super) mod llama4;
pub(super) mod llava;
pub(super) mod nemotron_vl;
