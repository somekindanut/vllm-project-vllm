// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! LLaVA: the checkpoint's vision tower decides the layout. A CLIP-style
//! tower repeats the placeholder once per feature token; the Pixtral tower
//! lays an image out in rows of patches of its resized size, which the
//! replacement reads as `image_sizes`.

use std::collections::HashMap;

use llm_multimodal::{ModelSpecificValue, PreProcessorConfig};
use serde_json::Value;

use crate::error::Result;
use crate::multimodal::models::PreProcessorConfigExt;
use crate::multimodal::plan::{
    BatchLayout, ImagePlanner, ItemPlan, MediaInfo, PlannerParts, TokenCountPlanner,
};

/// The Pixtral processor's box side when the config names none.
const PIXTRAL_LONGEST_EDGE: u32 = 1024;
/// The Pixtral processor's patch side when the config names none.
const PIXTRAL_PATCH_SIZE: usize = 16;

/// The planner of a LLaVA checkpoint's vision tower
/// (`vision_config.model_type`).
pub(in crate::multimodal::models) fn build(parts: PlannerParts) -> Box<dyn ImagePlanner> {
    let tower = parts
        .context
        .config
        .pointer("/vision_config/model_type")
        .and_then(Value::as_str);
    if tower == Some("pixtral") {
        PixtralPlanner::build(parts)
    } else {
        TokenCountPlanner::height_width(parts)
    }
}

/// Plans images on the Pixtral tower: each fitted into the box of the
/// processor's `size`, then rounded up to whole patches.
struct PixtralPlanner {
    parts: PlannerParts,
    /// The `(height, width)` box an image is fitted into.
    max_size: (u32, u32),
    patch_size: u32,
}

impl PixtralPlanner {
    fn build(parts: PlannerParts) -> Box<dyn ImagePlanner> {
        let max_size = pixtral_box(&parts.preprocessor_config);
        let patch_size = parts.preprocessor_config.get_patch_size(PIXTRAL_PATCH_SIZE) as u32;
        Box::new(Self {
            parts,
            max_size,
            patch_size,
        })
    }

    /// The `(height, width)` an image is resized to: scaled down into the
    /// box if a side is over its bound, each side then rounded up to whole
    /// patches.
    fn resized(&self, width: u32, height: u32) -> (u32, u32) {
        let (max_height, max_width) = self.max_size;
        let ratio = f64::max(
            f64::from(height) / f64::from(max_height),
            f64::from(width) / f64::from(max_width),
        );
        let (height, width) = if ratio > 1.0 {
            (
                (f64::from(height) / ratio).floor() as u32,
                (f64::from(width) / ratio).floor() as u32,
            )
        } else {
            (height, width)
        };
        let patch = self.patch_size;
        let patches = |side: u32| (side.max(1) - 1) / patch + 1;
        (patches(height) * patch, patches(width) * patch)
    }
}

impl ImagePlanner for PixtralPlanner {
    /// The processor sizes every image on its own, whatever the budget.
    fn plan(&self, images: &[MediaInfo], _budget: Option<usize>) -> Result<Vec<ItemPlan>> {
        let mut image_sizes = Vec::with_capacity(images.len() * 2);
        let mut feature_token_counts = Vec::with_capacity(images.len());
        for image in images {
            let (height, width) = self.resized(image.width, image.height);
            image_sizes.extend([i64::from(height), i64::from(width)]);
            feature_token_counts
                .push(self.parts.processor.calculate_num_tokens(image.width, image.height)?);
        }
        self.parts.plan_layout(BatchLayout {
            feature_token_counts,
            item_sizes: images.iter().map(|image| (image.height, image.width)).collect(),
            model_specific: HashMap::from([(
                "image_sizes".to_string(),
                ModelSpecificValue::int_2d(image_sizes, images.len(), 2),
            )]),
        })
    }
}

/// The Pixtral processor's reading of `size`: `longest_edge` bounds both
/// sides, `height` and `width` each their own, a bare `shortest_edge` both,
/// and a zero side names no box.
fn pixtral_box(config: &PreProcessorConfig) -> (u32, u32) {
    let side = |key: &str| config.size.as_ref().and_then(|size| size.get(key).copied());
    let square = |edge: u32| (edge, edge);
    let stock = square(PIXTRAL_LONGEST_EDGE);
    let or_stock = |(height, width): (u32, u32)| {
        if height == 0 || width == 0 {
            stock
        } else {
            (height, width)
        }
    };
    side("longest_edge")
        .map(square)
        .or_else(|| side("height").zip(side("width")).map(or_stock))
        .or_else(|| side("shortest_edge").map(square).map(or_stock))
        .unwrap_or(stock)
}
