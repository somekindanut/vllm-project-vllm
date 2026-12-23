// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Nemotron VL at dynamic resolution: a request's images share the token
//! budget, each resized to an even patch grid that keeps its aspect ratio,
//! and an image's replacement holds a token per four patches.

use std::collections::HashMap;

use llm_multimodal::TransformError;
use llm_multimodal::vision::processors::nemotron_omni::NemotronGeometry;

use crate::error::Result;
use crate::multimodal::plan::{
    BatchLayout, ImagePlanner, ItemPlan, MediaInfo, PlannerParts, unsupported,
};

/// Tokens the engine keeps back from a request's image budget.
const BUDGET_RESERVED_TOKENS: usize = 4;
/// Rounds the engine takes to fit a request's images in their budget before
/// it gives up.
const MAX_BUDGET_ROUNDS: usize = 10;

/// Plans Nemotron VL images on the patch grids the processor's dynamic
/// resolution picks under the request's token budget.
pub(in crate::multimodal::models) struct NemotronVlPlanner {
    parts: PlannerParts,
    /// `None` for a checkpoint that tiles its images instead.
    grids: Option<DynamicGrids>,
}

/// The checkpoint's dynamic-resolution geometry.
struct DynamicGrids {
    patch_size: usize,
    /// Patches per side the pixel shuffle merges; grids keep multiples of it.
    shuffle: usize,
    min_patches: usize,
    max_patches: usize,
}

impl NemotronVlPlanner {
    /// Reads the geometry as the spec builds the processor, which already
    /// refused a model whose geometry fails to read.
    pub(in crate::multimodal::models) fn build(parts: PlannerParts) -> Box<dyn ImagePlanner> {
        let grids = NemotronGeometry::from_model_config(&parts.context.config)
            .and_then(|geometry| geometry.with_preprocessor_config(&parts.preprocessor_config))
            .ok()
            .and_then(|geometry| {
                let (min_patches, max_patches) = geometry.dynamic?;
                Some(DynamicGrids {
                    patch_size: geometry.patch_size,
                    shuffle: geometry.shuffle(),
                    min_patches,
                    max_patches,
                })
            });
        Box::new(Self { parts, grids })
    }
}

impl DynamicGrids {
    /// The `(rows, columns)` patch grid of an image of `width` x `height`
    /// within `budget` patches; `None` for a strip too thin for one patch.
    /// The minimum holds only above it: an image whose budget is the minimum
    /// keeps the grid the budget scales it to.
    fn grid_within(&self, width: u32, height: u32, budget: usize) -> Option<(usize, usize)> {
        let divisor = self.shuffle;
        let patch = self.patch_size as f64;
        // Python's round() of `x + 0.5`: ties go to even.
        let closest_h = (f64::from(height) / patch + 0.5).round_ties_even() as usize;
        let closest_w = (f64::from(width) / patch + 0.5).round_ties_even() as usize;
        let factor = (budget as f64 / (closest_h * closest_w) as f64).sqrt().min(1.0);
        let mut rows = (factor * closest_h as f64).floor() as usize;
        let mut cols = (factor * closest_w as f64).floor() as usize;
        if rows * cols == 0 {
            return None;
        }
        if budget > self.min_patches && rows * cols < self.min_patches {
            let up = (self.min_patches as f64 / (rows * cols) as f64).sqrt();
            rows = (up * rows as f64).ceil() as usize;
            cols = (up * cols as f64).ceil() as usize;
        }
        if !rows.is_multiple_of(divisor) {
            let rem = rows % divisor;
            rows = if (rows + divisor - rem) * cols <= budget {
                rows + divisor - rem
            } else {
                divisor.max(rows - rem)
            };
        }
        if !cols.is_multiple_of(divisor) {
            let rem = cols % divisor;
            cols = if rows * (cols + divisor - rem) <= budget {
                cols + divisor - rem
            } else {
                divisor.max(cols - rem)
            };
        }
        Some((rows, cols))
    }

    /// The grids of a request's images: each at the per-image maximum
    /// without a token budget; with one, sharing `shuffle^2 * (budget - 4)`
    /// patches, each image's share shrunk in proportion to its patches until
    /// the grids fit.
    fn grids(
        &self,
        images: &[MediaInfo],
        token_budget: Option<usize>,
    ) -> std::result::Result<Vec<(usize, usize)>, TransformError> {
        let (min, max) = (self.min_patches, self.max_patches);
        let grid = |image: &MediaInfo, budget| {
            let (width, height) = (image.width, image.height);
            self.grid_within(width, height, budget).ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "a {width}x{height} image is too thin for Nemotron-H Omni's patch grid"
                ))
            })
        };
        let Some(token_budget) = token_budget else {
            return images.iter().map(|image| grid(image, max)).collect();
        };
        let available = token_budget
            .saturating_sub(BUDGET_RESERVED_TOKENS)
            .saturating_mul(self.shuffle.pow(2))
            .max(min * images.len());
        let mut budgets = vec![available.clamp(min, max.max(min)); images.len()];
        for _ in 0..MAX_BUDGET_ROUNDS {
            let grids = images
                .iter()
                .zip(&budgets)
                .map(|(image, &budget)| grid(image, budget))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let used: usize = grids.iter().map(|(rows, cols)| rows * cols).sum();
            if used <= available {
                return Ok(grids);
            }
            let scale = available as f64 / used as f64;
            let scaled: Vec<usize> = grids
                .iter()
                .map(|(rows, cols)| (((rows * cols) as f64 * scale) as usize).max(min))
                .collect();
            // Shares that no longer shrink are stuck at the minimum.
            budgets = if scaled.iter().zip(&budgets).any(|(new, old)| new < old) {
                scaled
            } else {
                vec![min; images.len()]
            };
        }
        Err(TransformError::ShapeError(format!(
            "Nemotron-H Omni's images did not fit a {token_budget}-token budget in \
             {MAX_BUDGET_ROUNDS} rounds"
        )))
    }
}

impl ImagePlanner for NemotronVlPlanner {
    fn plan(&self, images: &[MediaInfo], budget: Option<usize>) -> Result<Vec<ItemPlan>> {
        let grids = self.grids.as_ref().ok_or_else(unsupported)?;
        let feature_token_counts = grids
            .grids(images, budget)?
            .into_iter()
            .map(|(rows, cols)| rows * cols / grids.shuffle.pow(2))
            .collect();
        self.parts.plan_layout(BatchLayout {
            feature_token_counts,
            item_sizes: images.iter().map(|image| (image.width, image.height)).collect(),
            model_specific: HashMap::new(),
        })
    }
}
