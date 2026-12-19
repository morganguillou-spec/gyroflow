// SPDX-License-Identifier: GPL-3.0-or-later
//! Test harness for the temporal background fill, without the app: loads a video's motion data and lens with
//! gyroflow-core, takes its frames decoded to raw RGBA (by ffmpeg), and writes the stabilized frames as raw RGBA.
//!
//! cargo run --release --example temporal_fill_test -- <video> <frames.rgba> <width> <height> <out.rgba> <background_mode> [radius]
//! (decode with: ffmpeg -i video -vf scale=W:H -pix_fmt rgba -f rawvideo frames.rgba)

use std::sync::{ Arc, atomic::AtomicBool };
use std::io::{ Read, Write };
use gyroflow_core::{ StabilizationManager, stabilization::{ RGBA8, temporal_fill::TemporalFillSettings }, gpu::{ Buffers, BufferDescription, BufferSource } };

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (video, frames_path, w, h, out_path, mode) = (&a[1], &a[2], a[3].parse::<usize>().unwrap(), a[4].parse::<usize>().unwrap(), &a[5], a[6].parse::<i32>().unwrap());
    let radius: usize = a.get(7).map(|x| x.parse().unwrap()).unwrap_or(12);

    let stab = StabilizationManager::default();
    let mut f = std::fs::File::open(video).unwrap();
    let size = f.metadata().unwrap().len();
    let url = gyroflow_core::filesystem::path_to_url(video);
    let md = stab.load_video_file(&mut f, size, &url, None, false).unwrap();
    let fps = md.fps;
    eprintln!("video {}x{} {} fps", md.width, md.height, fps);

    stab.set_size(w, h);
    stab.set_output_size(w, h);
    stab.set_adaptive_zoom(0.0); // no zoom: show the border
    stab.set_background_mode(mode);
    stab.set_background_color(nalgebra::Vector4::new(0.0, 0.0, 0.0, 1.0));
    stab.recompute_blocking();
    {
        let p = stab.params.read();
        eprintln!("size {:?} out {:?} fov {} zoom {} bg {:?} readout {} smoothing {}", p.size, p.output_size, p.fov, p.adaptive_zoom_window, p.background_mode, p.frame_readout_time, stab.smoothing.read().current().get_name());
        let l = stab.lens.read();
        eprintln!("lens: {} {} model {:?} K {:?} dims {:?}", l.camera_brand, l.lens_model, l.distortion_model, l.fisheye_params.camera_matrix, l.calib_dimension);
    }

    let mut raw = Vec::new();
    std::fs::File::open(frames_path).unwrap().read_to_end(&mut raw).unwrap();
    let fsz = w * h * 4;
    let n = raw.len() / fsz;
    let only: Vec<usize> = std::env::var("ONLY").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();
    let frames: Vec<&[u8]> = (0..n).map(|i| &raw[i * fsz..(i + 1) * fsz]).collect();
    let first: usize = std::env::var("FIRST").ok().map(|v| v.parse().unwrap()).unwrap_or(0);
    let ts_of = |i: usize| ((i + first) as f64 * 1_000_000.0 / fps).round() as i64;
    let settings = TemporalFillSettings::default();
    let mut out_file = std::fs::File::create(out_path).unwrap();
    let t0 = std::time::Instant::now();
    for t in 0..n {
        if !only.is_empty() && !only.contains(&t) { continue; }
        let mut input = frames[t].to_vec();
        let mut output = vec![0u8; fsz];
        let mut buffers = Buffers {
            input:  BufferDescription { size: (w, h, w * 4), rect: None, rotation: None, data: BufferSource::Cpu { buffer: &mut input  }, texture_copy: false },
            output: BufferDescription { size: (w, h, w * 4), rect: None, rotation: None, data: BufferSource::Cpu { buffer: &mut output }, texture_copy: false },
        };
        let mut nbs = Vec::new();
        for k in 1..=radius {
            if t >= k { nbs.push((ts_of(t - k), first + t - k, frames[t - k])); }
            if t + k < n { nbs.push((ts_of(t + k), first + t + k, frames[t + k])); }
        }
        let res = stab.process_pixels_with_temporal_fill::<RGBA8>(ts_of(t), Some(first + t), &mut buffers, &nbs, &settings);
        match &res { Err(e) => eprintln!("frame {t}: {e:?}"), Ok(r) => if t == 0 || !only.is_empty() { eprintln!("frame {t}: backend {} fov {:.3} nonzero {}", r.backend, r.fov, output.iter().filter(|x| **x != 0).count()) } }
        out_file.write_all(&output).unwrap();
        if t % 25 == 0 { eprintln!("{t}/{n} {:.1}s", t0.elapsed().as_secs_f64()); }
    }
    let _ = Arc::new(AtomicBool::new(false));
    eprintln!("done in {:.1}s ({:.0} ms/frame)", t0.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64() * 1000.0 / n as f64);
}
