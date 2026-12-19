// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright © 2026 Gyroflow contributors

//! Temporal background fill.
//!
//! A stabilized frame is the source frame turned by the stabilization, so a part of the output shows nothing of it
//! (the "background": a solid colour, repeated or mirrored pixels, or hidden with zoom). But the camera knows its own
//! orientation at every moment, so that part of the scene was usually seen by the neighbouring frames. This fills it
//! from them: every neighbour is warped through the *current* stabilized camera
//! ([`FrameTransform::at_timestamp_with_view`]), with its own lens, rolling shutter and IBIS data, and each output
//! pixel the current frame doesn't cover takes the nearest neighbour in time that covers it.
//!
//! It runs after the regular render, on the CPU, on the output it made: pixels the current frame covers are left
//! as they are, except a narrow band along its edge that is cross-faded into the fill to hide the seam.
//! What is still uncovered (no neighbour saw it) falls back to mirrored pixels of the current frame.
//!
//! Known limits: the model is rotation only (like the stabilization itself), so things close to a moving camera
//! (parallax) and objects moving through the border can show seams; exposure changes between frames are matched with
//! one gain per neighbour.

use crate::gpu::{ Buffers, BufferSource };
use super::{ PixelType, Stabilization, FrameTransform, KernelParams, distortion_models::DistortionModel };
use nalgebra::{ Vector2, Vector4 };
use rayon::{ prelude::ParallelSliceMut, iter::{ ParallelIterator, IndexedParallelIterator, IntoParallelIterator } };

/// A neighbouring frame, already transformed into the current stabilized view
pub struct TemporalNeighbor<'a> {
    /// The decoded input frame, same layout (size, stride, pixel format, source rect) as the current input buffer
    pub input: &'a [u8],
    /// [`FrameTransform::at_timestamp_with_view`] of this frame, viewed through the current frame
    pub transform: &'a FrameTransform,
}

/// Settings of the fill
#[derive(Clone, Copy, Debug)]
pub struct TemporalFillSettings {
    /// Width in output pixels of the cross-fade between the current frame and the fill, along its edge
    pub feather_px: f32,
    /// Margin in source pixels kept from a frame's edge before its pixels count as covering (interpolation needs them)
    pub edge_margin: f32,
    /// Match each neighbour's brightness to the current frame (gain per channel, from the overlap)
    pub gain_compensation: bool,
}
impl Default for TemporalFillSettings {
    fn default() -> Self { Self { feather_px: 8.0, edge_margin: 1.5, gain_compensation: true } }
}

#[inline]
fn inside(uv: &Vector2<f32>, p: &KernelParams, margin: f32) -> bool {
    let (x0, y0) = (p.source_rect[0] as f32, p.source_rect[1] as f32);
    let (x1, y1) = (x0 + p.source_rect[2] as f32 - 1.0, y0 + p.source_rect[3] as f32 - 1.0);
    uv.x >= x0 + margin && uv.y >= y0 + margin && uv.x <= x1 - margin && uv.y <= y1 - margin
}

#[inline]
fn edge_distance(uv: &Vector2<f32>, p: &KernelParams) -> f32 {
    let (x0, y0) = (p.source_rect[0] as f32, p.source_rect[1] as f32);
    let (x1, y1) = (x0 + p.source_rect[2] as f32 - 1.0, y0 + p.source_rect[3] as f32 - 1.0);
    (uv.x - x0).min(uv.y - y0).min(x1 - uv.x).min(y1 - uv.y)
}

/// Bilinear sample of `input` at `uv` (source coordinates, inside the source rect)
#[inline]
fn sample_bilinear<T: PixelType>(uv: &Vector2<f32>, input: &[u8], p: &KernelParams) -> Vector4<f32> {
    let bpp = p.bytes_per_pixel as usize;
    let max_x = p.source_rect[0] + p.source_rect[2] - 1;
    let max_y = p.source_rect[1] + p.source_rect[3] - 1;
    let x0 = (uv.x.floor() as i32).clamp(p.source_rect[0], max_x);
    let y0 = (uv.y.floor() as i32).clamp(p.source_rect[1], max_y);
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
    let fx = (uv.x - x0 as f32).clamp(0.0, 1.0);
    let fy = (uv.y - y0 as f32).clamp(0.0, 1.0);
    let px = |x: i32, y: i32| -> Vector4<f32> {
        let i = y as usize * p.stride as usize + x as usize * bpp;
        let v: &T = bytemuck::from_bytes(&input[i..i + bpp]);
        PixelType::to_float(*v)
    };
    let top = px(x0, y0) * (1.0 - fx) + px(x1, y0) * fx;
    let bottom = px(x0, y1) * (1.0 - fx) + px(x1, y1) * fx;
    top * (1.0 - fy) + bottom * fy
}

impl Stabilization {
    /// Fills the part of `buffers.output` that the current frame doesn't cover, from `neighbors` (nearest in time
    /// first). `current` is the transform the output was rendered with, `buffers.input` the current frame.
    /// CPU buffers only; returns false if the buffers aren't on the CPU.
    pub fn temporal_fill_cpu<T: PixelType>(buffers: &mut Buffers, current: &FrameTransform, neighbors: &[TemporalNeighbor],
                                           distortion_model: &DistortionModel, digital_lens: Option<&DistortionModel>,
                                           settings: &TemporalFillSettings) -> bool {
        let (input, output) = match (&buffers.input.data, &mut buffers.output.data) {
            (BufferSource::Cpu { buffer: input }, BufferSource::Cpu { buffer: output }) => (&**input, output),
            _ => return false
        };
        let params = &current.kernel_params;
        if params.background_mode == 3 { return true; } // margin mode samples its own picture everywhere
        let out_stride = buffers.output.size.2;
        if out_stride == 0 { return false; }

        let stretch = if params.input_horizontal_stretch > 0.01 { 1.0 / params.input_horizontal_stretch } else { 1.0 };
        let out_c = Vector2::new(params.output_width as f32 / 2.0, params.output_height as f32 / 2.0);
        let out_f = Vector2::new(params.f[0] * stretch / params.fov, params.f[1] * stretch / params.fov);
        let cur_mesh = current.mesh_data.iter().map(|x| *x as f64).collect::<Vec<f64>>();
        // The kernel params to look the source coordinates up with: no repeat/mirror, the plain coordinate
        let mut plain = params.clone();
        plain.background_mode = 0;
        let mut mirror = params.clone();
        mirror.background_mode = 2;

        struct Nb<'a> { input: &'a [u8], matrices: &'a [[f32; 16]], params: KernelParams, mesh: Vec<f64>, gain: Vector4<f32> }
        let mut nbs: Vec<Nb> = neighbors.iter().map(|n| {
            let mut p = n.transform.kernel_params.clone();
            // Same buffers as the current frame: same layout and output plane
            p.background_mode = 0;
            p.width = params.width; p.height = params.height; p.stride = params.stride;
            p.output_width = params.output_width; p.output_height = params.output_height;
            p.source_rect = params.source_rect; p.output_rect = params.output_rect;
            p.bytes_per_pixel = params.bytes_per_pixel; p.input_rotation = params.input_rotation; p.flags = params.flags;
            Nb { input: n.input, matrices: &n.transform.matrices, params: p, mesh: n.transform.mesh_data.iter().map(|x| *x as f64).collect(), gain: Vector4::from_element(1.0) }
        }).collect();

        let lookup = |pos: Vector2<f32>, p: &KernelParams, m: &[[f32; 16]], mesh: &[f64]| -> Option<Vector2<f32>> {
            Self::undistort_coord(pos, p, m, distortion_model, digital_lens, mesh, &out_c, &out_f)
        };

        // Gain per neighbour from a sparse grid over the overlap. Only for the luma/RGB plane: chroma isn't scaled
        if settings.gain_compensation && params.plane_index == 0 {
            let step = ((params.output_width.max(params.output_height) / 96).max(4)) as usize; // ~100x50 samples
            for nb in nbs.iter_mut() {
                let (mut a, mut b, mut n) = (Vector4::<f32>::zeros(), Vector4::<f32>::zeros(), 0usize);
                for y in (0..params.output_height as usize).step_by(step) {
                    for x in (0..params.output_width as usize).step_by(step) {
                        let pos = Vector2::new(x as f32, y as f32);
                        if let (Some(uc), Some(un)) = (lookup(pos, &plain, &current.matrices, &cur_mesh), lookup(pos, &nb.params, nb.matrices, &nb.mesh)) {
                            if inside(&uc, params, 2.0) && inside(&un, params, 2.0) {
                                a += sample_bilinear::<T>(&uc, input, params);
                                b += sample_bilinear::<T>(&un, nb.input, params);
                                n += 1;
                            }
                        }
                    }
                }
                if n > 50 {
                    for c in 0..3 { // alpha (if any) untouched
                        if b[c] > 1e-6 { nb.gain[c] = (a[c] / b[c]).clamp(0.7, 1.4); }
                    }
                }
            }
        }

        let feather = settings.feather_px.max(0.0);
        let margin = settings.edge_margin;
        let bpp = params.bytes_per_pixel as usize;
        let max_value = params.pixel_value_limit;

        // Most of the output is well inside the current frame: find those blocks first from their corners, and leave
        // them alone. A block is skipped when all its corners are covered, further from the edge than the seam band
        // plus the block's own size (the edge can't come into a block from between its corners)
        const B: usize = 16;
        let (bw, bh) = ((params.output_width as usize + B - 1) / B, (params.output_height as usize + B - 1) / B);
        let corner_ok: Vec<bool> = (0..(bw + 1) * (bh + 1)).into_par_iter().map(|i| {
            let (cx, cy) = ((i % (bw + 1)) * B, (i / (bw + 1)) * B);
            let pos = Vector2::new((cx as f32).min(params.output_width as f32 - 1.0), (cy as f32).min(params.output_height as f32 - 1.0));
            match lookup(pos, &plain, &current.matrices, &cur_mesh) {
                Some(uv) => inside(&uv, params, margin) && edge_distance(&uv, params) / params.fov.max(1e-3) > feather + 2.0 * B as f32,
                None => false
            }
        }).collect();
        let skip = |x: usize, y: usize| -> bool {
            let (bx, by) = (x / B, y / B);
            corner_ok[by * (bw + 1) + bx] && corner_ok[by * (bw + 1) + bx + 1] && corner_ok[(by + 1) * (bw + 1) + bx] && corner_ok[(by + 1) * (bw + 1) + bx + 1]
        };

        output.par_chunks_mut(out_stride).enumerate().for_each(|(y, row)| {
            if y as i32 >= params.output_height { return; }
            row.chunks_mut(bpp).enumerate().for_each(|(x, pix)| {
                if x as i32 >= params.output_width { return; }
                if skip(x, y) { return; }
                let pos = Vector2::new(x as f32, y as f32);
                let uc = lookup(pos, &plain, &current.matrices, &cur_mesh);
                let (covered, dist) = match &uc { Some(uv) => (inside(uv, params, margin), edge_distance(uv, params)), None => (false, -1.0) };
                // Converted from source pixels to output pixels roughly: the zoom between them is `fov`
                let dist_out = dist / params.fov.max(1e-3);
                if covered && dist_out >= feather { return; } // the current frame, as rendered

                // Nearest neighbour in time that covers this pixel
                let mut fill = None;
                for nb in &nbs {
                    if let Some(un) = lookup(pos, &nb.params, nb.matrices, &nb.mesh) {
                        if inside(&un, params, margin) {
                            fill = Some(sample_bilinear::<T>(&un, nb.input, params).component_mul(&nb.gain));
                            break;
                        }
                    }
                }
                let out: &mut T = bytemuck::from_bytes_mut(pix);
                match (covered, fill) {
                    (true, Some(f)) => { // seam band: cross-fade
                        let a = (dist_out / feather.max(1e-3)).clamp(0.0, 1.0);
                        let c = PixelType::to_float(*out);
                        let v = c * a + f * (1.0 - a);
                        *out = PixelType::from_float(v.map(|x| x.min(max_value)));
                    }
                    (true, None) => { }
                    (false, Some(f)) => { *out = PixelType::from_float(f.map(|x| x.min(max_value))); }
                    (false, None) => { // nobody saw it: mirror the current frame, like the MirrorPixels mode
                        if let Some(um) = lookup(pos, &mirror, &current.matrices, &cur_mesh) {
                            if inside(&um, params, 0.0) {
                                *out = PixelType::from_float(sample_bilinear::<T>(&um, input, params).map(|x| x.min(max_value)));
                            }
                        }
                    }
                }
            });
        });
        true
    }
}

impl Stabilization {
    /// The fill for the frame at `timestamp_us` (already rendered into `buffers.output`), from `neighbors`:
    /// (timestamp in µs, frame number, decoded input frame laid out like `buffers.input`), nearest first.
    /// Timestamps and frame numbers are the stabilization's own (after the frame offset and speed scaling).
    /// `plane_index`: the plane of a planar format the buffers are (0 for luma or RGB), `max_value`: the largest pixel
    /// value of the buffers (the pixel type's own if None)
    pub fn process_temporal_fill<T: PixelType>(&self, timestamp_us: i64, frame: Option<usize>, buffers: &mut Buffers,
                                               neighbors: &[(i64, Option<usize>, &[u8])], settings: &TemporalFillSettings,
                                               plane_index: i32, max_value: Option<f32>) -> bool {
        let frame_of = |ts: i64, f: Option<usize>| -> usize {
            match f {
                Some(f) if self.compute_params.frame_times.is_none() => f,
                _ => self.compute_params.frame_at_timestamp(ts as f64 / 1000.0).max(0) as usize,
            }
        };
        let frame_t = frame_of(timestamp_us, frame);
        let mut current = self.get_frame_transform_at::<T>(timestamp_us, Some(frame_t), buffers);
        // The fill works on the raw pixel values on the CPU, whatever the backend that rendered the frame normalizes to
        let max_value = max_value.or(T::default_max_value()).unwrap_or(f32::MAX);
        current.kernel_params.pixel_value_limit = max_value;
        current.kernel_params.max_pixel_value = max_value;
        current.kernel_params.plane_index = plane_index;
        let transforms = neighbors.iter().map(|(ts, f, _)| {
            self.get_frame_transform_with_view::<T>(*ts, Some(frame_of(*ts, *f)), buffers, Some((timestamp_us, frame_t)))
        }).collect::<Vec<_>>();
        let nbs = neighbors.iter().zip(transforms.iter()).map(|((_, _, data), tr)| TemporalNeighbor { input: data, transform: tr }).collect::<Vec<_>>();
        Self::temporal_fill_cpu::<T>(buffers, &current, &nbs, &self.compute_params.distortion_model, self.compute_params.digital_lens.as_ref(), settings)
    }
}
