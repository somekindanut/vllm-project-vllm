// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Llama 4: each image is laid on the canvas of tiles that fits it best, and
//! its replacement reads the canvas as `aspect_ratios`.

use std::collections::HashMap;

use llm_multimodal::ModelSpecificValue;
use serde_json::Value;

use crate::error::Result;
use crate::multimodal::plan::{
    BatchLayout, ImagePlanner, ItemPlan, MediaInfo, PlannerParts, unsupported,
};

/// The processor's tile side when the config names none.
const TILE_SIZE: u32 = 336;
/// The processor's tile cap when the config names none.
const DEFAULT_MAX_PATCHES: usize = 16;

/// Plans Llama 4 images on the canvases the Llama 4 processor picks.
pub(in crate::multimodal::models) struct Llama4Planner {
    parts: PlannerParts,
    /// The side of a tile in pixels (`size.height`).
    tile_size: u32,
    /// The most tiles of a canvas (`max_patches`, else `max_image_tiles`).
    max_patches: usize,
    /// Whether an image is scaled up to fill the largest canvas it fits.
    resize_to_max_canvas: bool,
}

impl Llama4Planner {
    /// Reads the canvas keys as the processor does. A key the processor
    /// refuses leaves the model without an image lane, so no planner is
    /// built for it.
    pub(in crate::multimodal::models) fn build(parts: PlannerParts) -> Box<dyn ImagePlanner> {
        let config = &parts.preprocessor_config;
        let tile_size = config
            .size
            .as_ref()
            .and_then(|size| size.get("height").copied())
            .unwrap_or(TILE_SIZE);
        let max_patches = match config.extra.get("max_patches") {
            Some(value) => whole_number(value).unwrap_or(0),
            None => config.max_image_tiles.unwrap_or(DEFAULT_MAX_PATCHES),
        };
        let resize_to_max_canvas = config.extra.get("resize_to_max_canvas").is_some_and(truthy);
        Box::new(Self {
            parts,
            tile_size,
            max_patches,
            resize_to_max_canvas,
        })
    }

    /// The `(height, width)` in pixels of every canvas of 1 to
    /// `max_patches` tiles.
    fn canvases(&self) -> Vec<(u32, u32)> {
        let tile = self.tile_size;
        let mut canvases = Vec::new();
        for tiles in (1..=self.max_patches).rev() {
            for rows in (1..=tiles).filter(|rows| tiles.is_multiple_of(*rows)) {
                canvases.push((rows as u32 * tile, (tiles / rows) as u32 * tile));
            }
        }
        canvases
    }

    /// The `(rows, columns)` of tiles of the canvas an image of `width` x
    /// `height` is laid on: the canvas needing the least upscale if any
    /// needs none (the most if `resize_to_max_canvas`), else the least
    /// downscale, and among those the least area.
    fn grid(&self, width: u32, height: u32) -> Option<(usize, usize)> {
        let scaled: Vec<(f64, (u32, u32))> = self
            .canvases()
            .into_iter()
            .map(|(canvas_h, canvas_w)| {
                let scale = (f64::from(canvas_w) / f64::from(width))
                    .min(f64::from(canvas_h) / f64::from(height));
                (scale, (canvas_h, canvas_w))
            })
            .collect();
        let upscales = scaled.iter().map(|&(scale, _)| scale).filter(|&scale| scale >= 1.0);
        let selected = if scaled.iter().any(|&(scale, _)| scale >= 1.0) {
            if self.resize_to_max_canvas {
                upscales.fold(f64::NEG_INFINITY, f64::max)
            } else {
                upscales.fold(f64::INFINITY, f64::min)
            }
        } else {
            scaled.iter().map(|&(scale, _)| scale).fold(f64::NEG_INFINITY, f64::max)
        };
        let (canvas_h, canvas_w) = scaled
            .iter()
            .filter(|&&(scale, _)| (scale - selected).abs() < 1e-9)
            .map(|&(_, canvas)| canvas)
            .min_by_key(|&(canvas_h, canvas_w)| canvas_h * canvas_w)?;
        let tile = self.tile_size;
        Some(((canvas_h / tile) as usize, (canvas_w / tile) as usize))
    }
}

impl ImagePlanner for Llama4Planner {
    /// The processor sizes every image on its own, whatever the budget.
    fn plan(&self, images: &[MediaInfo], _budget: Option<usize>) -> Result<Vec<ItemPlan>> {
        let mut aspect_ratios = Vec::with_capacity(images.len() * 2);
        let mut feature_token_counts = Vec::with_capacity(images.len());
        for image in images {
            let (rows, columns) = self.grid(image.width, image.height).ok_or_else(unsupported)?;
            aspect_ratios.extend([rows as i64, columns as i64]);
            feature_token_counts
                .push(self.parts.processor.calculate_num_tokens(image.width, image.height)?);
        }
        self.parts.plan_layout(BatchLayout {
            feature_token_counts,
            item_sizes: images.iter().map(|image| (image.width, image.height)).collect(),
            model_specific: HashMap::from([(
                "aspect_ratios".to_string(),
                ModelSpecificValue::int_2d(aspect_ratios, images.len(), 2),
            )]),
        })
    }
}

/// A non-negative whole number as the processor reads a count from the
/// config's extra keys.
fn whole_number(value: &Value) -> Option<usize> {
    if let Some(count) = value.as_u64() {
        return Some(count as usize);
    }
    value
        .as_f64()
        .filter(|&count| count >= 0.0 && count.fract() == 0.0 && count <= f64::from(u32::MAX))
        .map(|count| count as usize)
}

/// Python's truth of a config value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}
