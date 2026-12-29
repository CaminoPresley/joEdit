//! fx: GPU effects, LUTs, the agent's own GLSL, transitions and galleries.
//! Run with: cargo test --test fx

mod common;

use common::*;
use joedit::areas::fx;
use joedit::strings;
use std::fs;
use std::sync::LazyLock;

// A 2 s clip of one color with a tone, another without sound, and a still, to check colors exactly.
static FX_FILES: LazyLock<()> = LazyLock::new(|| {
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x204080:s=320x180:r=30:d=2", "-f", "lavfi", "-i", "sine=f=440:d=2",
        "-shortest", "-pix_fmt", "yuv420p", &file("fx-a.mp4"),
    ]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0xE0C020:s=320x180:r=30:d=2", "-pix_fmt", "yuv420p", &file("fx-b.mp4")]);
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0x204080:s=64x64", "-frames:v", "1", &file("fx-still.png")]);
});

fn fx_files() -> bool {
    if !has_gpu() {
        skip("no graphics chip");
        return false;
    }
    LazyLock::force(&FX_FILES);
    true
}

// The red, green and blue of a "srgb(r,g,b)" text.
fn channels(color: &str) -> Vec<i32> {
    regex::Regex::new(r"\d+").unwrap().find_iter(color).map(|m| m.as_str().parse().unwrap()).collect()
}

// A color within 6 of r, g, b.
fn near_color(actual: &str, r: i32, g: i32, b: i32) {
    let c = channels(actual);
    assert!((c[0] - r).abs() <= 6 && (c[1] - g).abs() <= 6 && (c[2] - b).abs() <= 6, "{actual} is not near {r},{g},{b}");
}

#[test]
fn raylib_is_included_for_every_system() {
    for (platform, arch) in [("darwin", "arm64"), ("win32", "x64"), ("linux", "x64"), ("linux", "arm64")] {
        assert!(fx::raylib_file(platform, arch).exists(), "{platform} {arch}");
    }
}

#[test]
fn list_names_the_effects_and_about_80_transitions() {
    let all = ok_json(&["fx", "list"]);
    let (effects, transitions) = (all["count"]["effects"].as_u64().unwrap(), all["count"]["transitions"].as_u64().unwrap());
    assert!(effects >= 40 && transitions >= 70, "{}", all["count"]);
    assert!(all["looks"]["bloom"].is_string() && all["particles"]["snow"].is_string());
    assert!(all["transitions"]["cross-zoom"].is_string() && all["transitions"]["whip-left"].is_string());
    // Settings read like the TypeScript catalog (whole numbers without ".0", lists with spaces).
    assert_eq!(all["looks"]["bloom"], "bright parts glow (bright footage: lower strength or raise threshold) (threshold=0.7, radius=16, strength=0.8)");
    assert_eq!(all["transitions"]["bounce"], "shadow_colour=0 0 0 0.6, shadow_height=0.075, bounces=3");
}

#[test]
fn apply_changes_every_frame_and_keeps_the_length_and_sound() {
    if !fx_files() {
        return;
    }
    let result = ok_json(&["fx", "apply", &file("fx-a.mp4"), &file("fx-inverted.mp4"), "--effect", "invert"]);
    assert_eq!(result["frames"], 60);
    assert!((result["made"]["duration"].as_f64().unwrap() - 2.0).abs() < 0.1 && result["made"]["hasAudio"] == true, "{result}");
    frame_at(&file("fx-inverted.mp4"), 1.0, &file("fx-inverted.png"));
    near_color(&pixel(&file("fx-inverted.png"), 100, 100), 0xdf, 0xbf, 0x7f);
    // amount 0.5 is halfway between the original and the effect
    ok(&["fx", "apply", &file("fx-still.png"), &file("fx-half.png"), "--effect", "invert", "--amount", "0.5"]);
    near_color(&pixel(&file("fx-half.png"), 10, 10), 128, 128, 128);
}

#[test]
fn apply_chains_effects_takes_settings_and_turns_a_picture_into_a_clip() {
    if !fx_files() {
        return;
    }
    ok(&["fx", "apply", &file("fx-still.png"), &file("fx-tinted.png"), "--effect", "bw,duotone", "--set", "dark=#000000,light=#FF0000"]);
    let c = channels(&pixel(&file("fx-tinted.png"), 10, 10));
    assert!(c[0] > 20 && c[0] < 40 && c[1] < 5 && c[2] < 5, "{c:?}"); // dark blue -> gray 0.21 -> red 0.11
    let clip = ok_json(&["fx", "apply", &file("fx-still.png"), &file("fx-snow.mp4"), "--effect", "snow", "--duration", "1.5"]);
    assert!((clip["made"]["duration"].as_f64().unwrap() - 1.5).abs() < 0.1, "{clip}");
    let wrong_setting = cli(&["fx", "apply", &file("fx-still.png"), &file("x.png"), "--effect", "bloom", "--set", "speed=2"]);
    assert!(wrong_setting.stderr.contains("bloom.radius"), "{}", wrong_setting.stderr);
    let unknown = cli(&["fx", "apply", &file("fx-still.png"), &file("x.png"), "--effect", "sparkle"]);
    assert!(unknown.stderr.contains("Unknown effect"), "{}", unknown.stderr);
}

#[test]
fn apply_runs_a_cube_lut_and_the_agents_own_glsl_with_line_numbers_on_errors() {
    if !fx_files() {
        return;
    }
    // A 2x2x2 LUT that swaps red and blue.
    fs::write(file("swap.cube"), "LUT_3D_SIZE 2\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n").unwrap();
    ok(&["fx", "apply", &file("fx-still.png"), &file("fx-lut.png"), "--effect", "lut", "--lut", &file("swap.cube")]);
    near_color(&pixel(&file("fx-lut.png"), 10, 10), 0x80, 0x40, 0x20);
    fs::write(file("green.glsl"), "vec4 effect(vec2 uv) {\n  return vec4(0.0, 1.0, 0.0, 1.0);\n}\n").unwrap();
    ok(&["fx", "apply", &file("fx-still.png"), &file("fx-green.png"), "--effect", &file("green.glsl")]);
    near_color(&pixel(&file("fx-green.png"), 10, 10), 0, 255, 0);
    fs::write(file("broken.glsl"), "vec4 effect(vec2 uv) {\n  return pixel(uv) * nope;\n}\n").unwrap();
    let broken = cli(&["fx", "apply", &file("fx-still.png"), &file("x.png"), "--effect", &file("broken.glsl")]);
    assert!(regex::Regex::new(r"line 2.*nope").unwrap().is_match(&broken.stderr), "{}", broken.stderr);
}

#[test]
fn transition_overlaps_two_clips_and_crossfades_the_sound() {
    if !fx_files() {
        return;
    }
    let result = ok_json(&["fx", "transition", &file("fx-a.mp4"), &file("fx-b.mp4"), &file("fx-ab.mp4"), "--name", "fade", "--duration", "1"]);
    assert!((result["made"]["duration"].as_f64().unwrap() - 3.0).abs() < 0.1 && result["made"]["hasAudio"] == true, "{result}");
    for (time, [r, g, b]) in [(0.5, [0x20, 0x40, 0x80]), (2.5, [0xe0, 0xc0, 0x20])] {
        frame_at(&file("fx-ab.mp4"), time, &file("fx-ab.png"));
        near_color(&pixel(&file("fx-ab.png"), 100, 100), r, g, b);
    }
    frame_at(&file("fx-ab.mp4"), 1.5, &file("fx-ab.png")); // halfway: a blend of both
    near_color(&pixel(&file("fx-ab.png"), 100, 100), 0x80, 0x80, 0x50);
    let wrong = cli(&["fx", "transition", &file("fx-a.mp4"), &file("fx-b.mp4"), &file("x.mp4"), "--name", "fade", "--set", "nope=1"]);
    assert!(wrong.stderr.contains("no setting nope"), "{}", wrong.stderr);
}

#[test]
fn gallery_shows_every_effect_and_every_transition() {
    if !fx_files() {
        return;
    }
    assert!(ok_json(&["fx", "gallery", &file("fx-effects.png")])["count"].as_u64().unwrap() >= 40);
    let transitions = ok_json(&["fx", "gallery", &file("fx-transitions.png"), "--kind", "transitions", "--input", &file("fx-a.mp4")]);
    assert!(transitions["count"].as_u64().unwrap() >= 70 && transitions["made"]["width"].as_u64().unwrap() > 1000, "{transitions}");
    // Each transition's three moments sit in a light frame, so the groups stand apart: going down the first tile's
    // left edge, the first thing below the title is the frame, not a picture.
    let height = transitions["made"]["height"].as_u64().unwrap() as u32;
    let edge = rgba(&file("fx-transitions.png"), Some(&format!("1x{height}+9+0")));
    let below_title = edge.chunks(4).find(|p| p[..3] != [0x20, 0x20, 0x20]).unwrap().to_vec();
    assert_eq!(below_title, [0x70, 0x70, 0x78, 255]);
}

#[test]
fn transitions_refuse_no_length_and_report_the_real_length() {
    if !fx_files() {
        return;
    }
    // The agent's own: the second clip comes in from the left, up to `edge`.
    fs::write(file("own-wipe.glsl"), "uniform float edge = 1.0;\nvec4 transition(vec2 p) {\n  return p.x < edge * progress ? getToColor(p) : getFromColor(p);\n}\n").unwrap();
    let own = |set: &str| cli(&["fx", "transition", &file("fx-a.mp4"), &file("fx-b.mp4"), &file("fx-own.mp4"), "--name", &file("own-wipe.glsl"), "--duration", "1", "--set", set]);
    assert_eq!(own("edge=0.5").code, 0);
    assert!(own("nope=1").stderr.contains("Its settings: edge"));
    fs::write(file("own-wipe.glsl"), "vec4 effect(vec2 uv) { return pixel(uv); }").unwrap();
    assert!(own("").stderr.contains("vec4 transition(vec2 p)"));
    let zero = cli(&["fx", "transition", &file("fx-a.mp4"), &file("fx-b.mp4"), &file("x.mp4"), "--name", "fade", "--duration", "0"]);
    assert!(zero.code == 1 && zero.stderr.contains("more than 0"), "{}", zero.stderr);
    let result = ok_json(&["fx", "transition", &file("fx-still.png"), &file("fx-a.mp4"), &file("fx-still-a.mp4"), "--name", "cube", "--duration", "0.5"]);
    near(result["length"].as_f64().unwrap(), result["made"]["duration"].as_f64().unwrap(), 0.1);
}

#[test]
fn particles_over_a_see_through_picture_make_an_overlay() {
    if !fx_files() {
        return;
    }
    paint(&file("fx-clear.png"), 320, 180, |_, _| CLEAR);
    ok(&["fx", "apply", &file("fx-clear.png"), &file("fx-snow.png"), "--effect", "snow"]);
    let pixels = rgba(&file("fx-snow.png"), None);
    let flakes = pixels.chunks(4).filter(|p| p[3] > 200 && p[0] > 200).count();
    let clear = pixels.chunks(4).filter(|p| p[3] == 0).count();
    assert!(flakes > 20 && clear > pixels.len() / 8, "flakes {flakes}, clear {clear}");
    // As video, a .mov keeps the transparency.
    ok(&["fx", "apply", &file("fx-clear.png"), &file("fx-snow.mov"), "--effect", "snow", "--duration", "0.5"]);
    let format = joedit::core::shared::probe(&file("fx-snow.mov")).unwrap().streams[0].pix_fmt.clone().unwrap_or_default();
    assert!(format.starts_with("yuva"), "{format}");
    // On an opaque picture nothing turns see-through.
    ok(&["fx", "apply", &file("fx-still.png"), &file("fx-snow-still.png"), "--effect", "snow"]);
    assert!(rgba(&file("fx-snow-still.png"), None).chunks(4).all(|p| p[3] == 255));
}

#[test]
fn svg_pictures_go_through_effects() {
    if !fx_files() {
        return;
    }
    fs::write(file("fx-square.svg"), r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="#204080"/></svg>"##).unwrap();
    ok(&["fx", "apply", &file("fx-square.svg"), &file("fx-svg.png"), "--effect", "invert"]);
    near_color(&pixel(&file("fx-svg.png"), 10, 10), 0xdf, 0xbf, 0x7f);
}

#[test]
fn a_clip_goes_through_the_gpu_without_losing_or_reordering_frames() {
    if !fx_files() {
        return;
    }
    // A clip that gets brighter every frame: frames read ahead, drawn, read back late and written on another
    // thread must stay in order, and none may be lost.
    run_ffmpeg(&[
        "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=160x90:r=30:d=3,geq=lum='N*2':cb=128:cr=128", "-pix_fmt", "yuv420p",
        &file("fx-ramp.mp4"),
    ]);
    let result = ok_json(&["fx", "apply", &file("fx-ramp.mp4"), &file("fx-ramp-out.mkv"), "--effect", "invert"]);
    assert_eq!(result["frames"], 90);
    let mut last = 300.0;
    for time in [0.5, 1.5, 2.5] {
        frame_at(&file("fx-ramp-out.mkv"), time, &file("fx-ramp.png"));
        let level = mean(&file("fx-ramp.png"), None) * 255.0;
        assert!(level < last - 20.0, "frames out of order at {time} s: {level} after {last}");
        last = level;
    }
}

// Run effects on a small picture of one color; answers the middle pixel.
fn after(names: &str, set: &str, time: f64, color: [u8; 4]) -> [u8; 4] {
    let names: Vec<String> = names.split(',').map(String::from).collect();
    let steps = fx::prepare_effects(&names, &fx::parse_set(set).unwrap(), None).unwrap();
    let pixels = fx::effect_frame(color.repeat(32 * 32), 32, 32, &steps, fx::Moment { time, ..Default::default() }).unwrap();
    pixels[(16 * 32 + 16) * 4..][..4].try_into().unwrap()
}

#[test]
fn settings_move_between_their_keys() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let grey = [200, 200, 200, 255];
    // `amount` goes from the picture to the inverted picture.
    let at = |time| i32::from(after("invert", "invert.amount=0@1>1@3", time, grey)[0]);
    assert_eq!((at(0.0), at(1.0), at(3.0), at(9.0)), (200, 200, 55, 55));
    assert!((at(2.0) - 128).abs() <= 1 && (at(1.5) - 177).abs() <= 1, "{} {}", at(2.0), at(1.5)); // smooth: 0.156 of the way at a quarter
    let linear = i32::from(after("invert", "amount=0@1>1@3:linear", 1.5, grey)[0]);
    let hold = i32::from(after("invert", "amount=0@1>1@3:hold", 2.9, grey)[0]);
    assert!((linear - 164).abs() <= 1 && hold == 200, "{linear} {hold}");
    // Colors move too, and "duotone.dark" is only for duotone.
    assert_eq!(after("duotone", "duotone.dark=#000000@0>#FF0000@2,light=#000000@0>#FF0000@2", 2.0, grey), [255, 0, 0, 255]);
    let mistake = |set: &str| fx::prepare_effects(&["blur".to_string()], &fx::parse_set(set).unwrap(), None).err().unwrap().to_string();
    assert!(mistake("radius=0@0>5").contains("value@second"), "{}", mistake("radius=0@0>5"));
    assert!(mistake("radius=0@2>5@1").contains("forward in time"));
}

#[test]
fn settings_in_pixels_shrink_in_a_draft_with_their_keys() {
    let set = fx::parse_set("blur.radius=0@0>24@1.5,strength=2").unwrap();
    let small = fx::scaled_settings(&["blur".to_string(), "bloom".to_string()], &set, 0.5).unwrap();
    assert_eq!(small["blur.radius"], "0@0:smooth>12@1.5:smooth");
    assert_eq!((small["bloom.radius"].as_str(), small["strength"].as_str()), ("8", "2"));
}

#[test]
fn a_lut_reads_the_colors_its_domain_says() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let run = |cube: &str| {
        fs::write(file("domain.cube"), cube).unwrap();
        let steps = fx::prepare_effects(&["lut".to_string()], &Default::default(), Some(&file("domain.cube"))).unwrap();
        fx::effect_frame([200, 100, 50, 255].repeat(16), 4, 4, &steps, Default::default()).unwrap()[..3].to_vec()
    };
    // A table that changes nothing for colors 0..2: colors 0..1 lie in its first half.
    let rows = |most: f64| (0..8).map(|n| format!("{} {} {}\n", most * f64::from(n & 1), most * f64::from(n >> 1 & 1), most * f64::from(n >> 2))).collect::<String>();
    // Graphics chips round a little differently, so one step off is right too.
    let is = |found: Vec<u8>, wanted: [u8; 3]| assert!(found.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 1), "{found:?} is not {wanted:?}");
    is(run(&format!("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n{}", rows(2.0))), [200, 100, 50]);
    is(run(&format!("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0 2\n{}", rows(1.0))), [100, 50, 25]);
    fs::write(file("domain.cube"), format!("LUT_3D_SIZE 2\nDOMAIN_MIN 1 0 0\n{}", rows(1.0))).unwrap();
    let wrong = fx::prepare_effects(&["lut".to_string()], &Default::default(), Some(&file("domain.cube"))).err().unwrap().to_string();
    assert!(wrong.contains("DOMAIN_MIN"), "{wrong}");
}

#[test]
fn an_agents_glsl_declares_its_own_settings_and_can_work_in_light() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // A global made from a setting works too.
    fs::write(file("mine.glsl"), "uniform float strength = 0.5;\nuniform vec3 tone = vec3(1.0, 0.0, 0.0);\nfloat twice = strength * 2.0;\nvec4 effect(vec2 uv) { return vec4(tone * twice, 1.0); }\n").unwrap();
    assert_eq!(after(&file("mine.glsl"), "", 0.0, [9, 9, 9, 255]), [255, 0, 0, 255]);
    assert_eq!(after(&file("mine.glsl"), "mine.strength=0@0>0.4@1,tone=#00FF00", 1.0, [9, 9, 9, 255]), [0, 204, 0, 255]);
    // A quarter of the light of white is 137, not 64.
    fs::write(file("half.glsl"), "vec4 effectInLight(vec2 uv) { vec4 c = lightAt(uv); return vec4(c.rgb * 0.25, c.a); }\n").unwrap();
    assert_eq!(after(&file("half.glsl"), "", 0.0, [255, 255, 255, 255]), [137, 137, 137, 255]);
}

#[test]
fn every_transition_starts_and_ends_on_its_pictures_and_takes_its_settings() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let (from, to) = ([40, 90, 160, 255].repeat(64 * 36), [220, 180, 60, 255].repeat(64 * 36));
    let frame = |name: &str, set: &str, progress: f64| {
        let shader = fx::prepare_transition(name, &fx::parse_set(set).unwrap()).unwrap_or_else(|error| panic!("{name}: {error}"));
        let pixels = fx::transition_frame(&shader, &from, &to, 64, 36, progress).unwrap();
        <[u8; 4]>::try_from(&pixels[(10 * 64 + 40) * 4..][..4]).unwrap()
    };
    let near = |a: [u8; 4], b: &[u8]| a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 3);
    for name in fx::all_transitions().keys() {
        let (first, last) = (frame(name, "", 0.0), frame(name, "", 1.0));
        assert!(near(first, &from) && near(last, &to), "{name}: {first:?} {last:?}");
    }
    // These three keep their settings behind a note before the semicolon; 3.2 ignored them.
    assert!(near(frame("fadecolor", "color=#FF0000,colorPhase=0.5", 0.5), &[255, 0, 0, 255]));
    assert!(frame("burn", "color=#0000FF", 0.5)[2] > frame("burn", "color=#FF0000", 0.5)[2] + 60);
    assert!(near(frame("pixelize", "squaresMin=4 4,steps=0", 1.0), &to));
}

#[test]
fn a_see_through_webm_stays_see_through() {
    if !fx_files() {
        return;
    }
    // VP9 and VP8 keep transparency beside the picture; ffprobe calls both yuv420p.
    let alpha = |clip: &str| {
        let frame = joedit::core::shared::grab_frame(clip, 0.2, None).unwrap().unwrap();
        frame.pixels[(32 * 64 + 32) * 4..][..4].to_vec()
    };
    for (name, encoder) in [("vp9", strings!["-c:v", "libvpx-vp9"]), ("vp8", strings!["-c:v", "libvpx", "-auto-alt-ref", "0"])] {
        let clip = file(&format!("fx-clear-{name}.webm"));
        let mut args = strings!["-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=0xE0C020@0.2:s=64x64:r=10:d=0.5,format=yuva420p"];
        args.extend(encoder);
        args.extend(strings!["-pix_fmt", "yuva420p", "-b:v", "1M", clip]);
        run_ffmpeg(&args.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(joedit::core::shared::probe(&clip).unwrap().video().unwrap().pix_fmt.as_deref(), Some("yuva420p"), "{name}");
        assert!(alpha(&clip)[3].abs_diff(51) <= 2, "{name}: {:?}", alpha(&clip));
        for output in ["webm", "mov"] {
            let made = file(&format!("fx-clear-{name}-out.{output}"));
            ok(&["fx", "apply", &clip, &made, "--effect", "invert"]);
            let color = alpha(&made);
            assert!(color[3].abs_diff(51) <= 2 && color[2] > 180 && color[0] < 60, "{name} to {output}: {color:?}");
        }
        // As a layer on a video, the video shows through: 80% of dark blue, 20% of yellow.
        let over = file(&format!("fx-clear-{name}-over.mp4"));
        ok(&["video", "overlay", &file("fx-a.mp4"), &clip, &over, "--width", "1"]);
        frame_at(&over, 0.2, &file("fx-over.png"));
        near_color(&pixel(&file("fx-over.png"), 160, 90), 0x46, 0x5a, 0x6d);
    }
}

#[test]
fn an_agents_whole_shader_reads_and_writes_plain_values() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // White at half alpha, and a color where the picture covers nothing, come through as they are.
    let run = |code: &str, picture: &[u8]| {
        let source = format!("#version 330\nout vec4 finalColor;\nuniform sampler2D photo;\nuniform vec2 resolution;\nvoid main() {{ {code} }}\n");
        let pictures = [("photo", fx::Pixels { pixels: picture, width: 4, height: 4 })];
        fx::shader_frame(&source, 4, 4, &Default::default(), &pictures).unwrap()[..4].to_vec()
    };
    let hidden = [200, 100, 50, 0].repeat(16);
    assert_eq!(run("finalColor = vec4(1.0, 1.0, 1.0, 0.5) + texture(photo, vec2(0.5)) * 0.0;", &hidden), [255, 255, 255, 128]);
    assert_eq!(run("finalColor = texture(photo, gl_FragCoord.xy / resolution);", &hidden), hidden[..4]);
}

// How near a video's first 20 frames are to what it was made from (seen as `format`), in dB: brightness, blue and red.
fn likeness(source: &str, before: &str, made: &str, format: &str) -> [f64; 3] {
    let graph = format!("[0]{before}format={format},trim=end_frame=20,settb=1/1000,setpts=N*40[a];[1]format={format},trim=end_frame=20,settb=1/1000,setpts=N*40[b];[a][b]psnr");
    let compared = std::process::Command::new(joedit::core::shared::FFMPEG.as_str()).args(["-hide_banner", "-i", source, "-i", made, "-lavfi", &graph, "-f", "null", "-"]).output().unwrap();
    let text = String::from_utf8_lossy(&compared.stderr).into_owned();
    let said = text.split("PSNR y:").nth(1).unwrap_or_else(|| panic!("{text}")).replace("u:", "").replace("v:", "");
    let planes: Vec<f64> = said.split_whitespace().take(3).map(|number| number.parse().unwrap()).collect();
    planes.try_into().unwrap()
}

#[test]
fn an_effect_that_changes_nothing_gives_the_colours_back() {
    // Cards that are hard on the colour of 4:2:0 frames, and footage-like noise, changed by nothing (--amount 0). They
    // have to come back like x264 alone gives them back on this computer: at most this many dB less in brightness and in the
    // colours, which is nowhere more than joEdit 4.0 lost.
    let card = "testsrc2=s=640x360:r=24:d=1,format=gbrp";
    let lines = "color=black:s=640x360:r=24:d=1,format=gbrp,geq=r='if(lt(mod(X+Y,5),2),230,40)':g='if(lt(mod(X+Y,5),2),60,120)':b='if(lt(mod(X+Y,5),2),40,230)'";
    let ramps = "color=black:s=640x360:r=24:d=1,format=gbrp,geq=r='X*255/W':g='Y*255/H':b='255-X*255/W'";
    let plasma = "mandelbrot=s=640x360:r=24:end_pts=24,trim=end_frame=24,noise=alls=8:allf=t,format=gbrp";
    // Colour as fine as 4:2:0 holds it.
    let stripes = "nullsrc=s=640x360:r=24:d=1,format=yuv420p,geq=lum=110:cb='if(mod(X,2),175,81)':cr='if(mod(X,2),85,171)'";
    let words = file("words.png");
    ok(&["graphics", "title", &words, "--text", "Red words on blue", "--subtitle", "and some smaller ones below them", "--color", "#FF3020", "--width", "640", "--height", "360", "--transparent"]);
    let text = format!("color=0x1040A0:s=640x360:r=24:d=1,format=gbrp[blue];movie='{}'[words];[blue][words]overlay=format=gbrp", words.replace('\\', "/").replace(':', "\\:"));
    let clips = [
        ("card", card, "yuv420p", [5.0, 5.0]),
        ("card-10", card, "yuv420p10le", [4.5, 4.5]),
        ("lines", lines, "yuv420p", [0.5, 1.0]),
        ("lines-10", lines, "yuv420p10le", [0.5, 1.0]),
        ("text", &text, "yuv420p", [0.5, 1.0]),
        ("text-10", &text, "yuv420p10le", [2.0, 1.0]),
        ("ramps", ramps, "yuv420p", [0.5, 0.7]),
        ("ramps-10", ramps, "yuv420p10le", [0.5, 1.0]),
        ("stripes", stripes, "yuv420p", [0.5, 0.5]),
        ("plasma", plasma, "yuv420p", [0.5, 1.0]),
        ("plasma-10", plasma, "yuv420p10le", [0.5, 1.0]),
        ("card-444", card, "yuv444p10le", [1.5, 1.0]),
        ("lines-444", lines, "yuv444p10le", [0.9, 2.4]),
        ("lines-hdr", lines, "hdr", [0.5, 1.0]),
    ];
    let mut worse = Vec::new();
    for (name, source, format, [brightness, colour]) in clips {
        let (clip, made, joined) = (file(&format!("same-{name}.{}", if format == "hdr" { "mp4" } else { "mkv" })), file(&format!("same-{name}-fx.mp4")), file(&format!("same-{name}-joined.mp4")));
        let (to_yuv, tags) = if format == "hdr" {
            ("scale=out_color_matrix=bt709:out_range=tv,format=yuv444p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt2020:t=smpte2084:m=bt2020nc:r=tv:npl=203,format=yuv420p10le".to_string(), ["bt2020nc", "bt2020", "smpte2084"])
        } else {
            (format!("scale=out_color_matrix=bt709:out_range=tv:flags=area+accurate_rnd,format={format}"), ["bt709"; 3])
        };
        let encoder: &[&str] = if format == "hdr" { &["-c:v", "libx265", "-x265-params", "log-level=error", "-crf", "4"] } else { &["-c:v", "ffv1"] };
        let source = format!("{source},{to_yuv}");
        run_ffmpeg(&[&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &source], encoder, &["-colorspace", tags[0], "-color_primaries", tags[1], "-color_trc", tags[2],
            "-color_range", "tv", &clip,
        ]].concat());
        let before = if format == "hdr" { format!("{},", joedit::core::shared::HDR_TO_SDR) } else { "scale=flags=area+accurate_rnd,".to_string() };
        let seen = if format == "yuv420p10le" { format } else { "yuv420p" };
        // (x264 for both, whatever video hardware there is.)
        let plain = file(&format!("same-{name}-plain.mp4"));
        let written = joedit::core::shared::video_encoder(&plain, false, false);
        let written: Vec<&str> = written.iter().map(String::as_str).collect();
        run_ffmpeg(&[&["-loglevel", "error", "-y", "-i", &clip, "-vf", &format!("{before}format=yuv420p")][..], &written, &["-x264-params", "colorprim=bt709:transfer=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", &plain]].concat());
        let alone = likeness(&clip, &before, &plain, seen);
        let mut check = |what: &str, args: &[&str], made: &str| {
            let run = cli_with(args, &[("JOEDIT_VIDEO_CPU", "1")]);
            assert_eq!(run.code, 0, "{name}: {}", run.stderr);
            let like = likeness(&clip, &before, made, seen);
            if like.iter().zip(alone).zip([brightness, colour, colour]).any(|((like, alone), loss)| *like < alone - loss) {
                worse.push(format!("{name}, {what}: {like:.1?} dB, x264 alone {alone:.1?}"));
            }
        };
        if has_gpu() {
            check("fx apply", &["fx", "apply", &clip, &made, "--effect", "vignette", "--amount", "0"], &made);
            assert_eq!(frame_count(&made), 24, "{name}");
            check("fx sharpen", &["fx", "apply", &clip, &made, "--effect", "sharpen", "--amount", "0"], &made);
        }
        // Frames that go out of a video and into another.
        check("fx transition", &["fx", "transition", &clip, &clip, &joined, "--name", "fade", "--duration", "0.1"], &joined);
    }
    assert!(worse.is_empty(), "less like the source than x264 alone makes them:\n{}", worse.join("\n"));
}

#[test]
fn strong_colours_stay_what_they_are_when_a_video_is_edited_twice() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // A look makes them stronger than RGB can hold. What it cannot hold is cut off, not kept in the file, where the next edit
    // would bring it out again. (What joEdit 4.0 made of them: after the look as YUV, after both as RGB.)
    let mean = |video: &str, format: &str| -> Vec<f64> {
        let run = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
            .args(["-v", "error", "-ss", "0.5", "-i", video, "-frames:v", "1", "-vf", &format!("scale=16:16:in_color_matrix=bt709:flags=area+accurate_rnd,format={format}"), "-f", "rawvideo", "-"]).output().unwrap();
        run.stdout.chunks(256).map(|plane| plane.iter().map(|value| f64::from(*value)).sum::<f64>() / plane.len() as f64).collect()
    };
    for (name, look, both) in [
        ("red", [68.0, 105.0, 237.0], [188.0, 4.0, 7.0]),
        ("lime", [174.0, 47.0, 27.0], [2.0, 187.0, 6.0]),
        ("blue", [37.0, 237.0, 117.0], [2.0, 3.0, 187.0]),
        ("yellow", [220.0, 21.0, 138.0], [187.0, 188.0, 6.0]),
    ] {
        let [clip, hot, cold] = ["", "-hot", "-cold"].map(|step| file(&format!("strong-{name}{step}.mp4")));
        run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("color={name}:s=640x360:r=24:d=1,format=rgb24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"),
            "-c:v", "libx264", "-crf", "0", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", &clip]);
        ok(&["video", "grade", &clip, &hot, "--look", "teal-orange"]);
        ok(&["fx", "apply", &hot, &cold, "--effect", "grade", "--set", "exposure=-1"]);
        for (step, got, expected) in [("the look", mean(&hot, "yuv444p"), look), ("both", mean(&cold, "gbrp"), both)] {
            // (ffmpeg's RGB planes are green, blue, red.)
            let got = if step == "both" { vec![got[2], got[0], got[1]] } else { got };
            assert!(got.iter().zip(expected).all(|(got, expected)| (got - expected).abs() <= 3.0), "{name} after {step}: {got:.0?}, not {expected:?}");
        }
    }
}

#[test]
fn footage_with_more_colour_than_yuv420p_keeps_its_fine_colour() {
    // Coloured lines two pixels wide, as RGB, 4:4:4, 4:2:2 and a see-through picture: changed by nothing (--amount 0), they
    // have the colour that 4:2:0 can keep of them: the average of every block of 2x2 pixels.
    let lines = "color=black:s=320x180:r=10:d=0.5,format=gbrp,geq=r='if(lt(mod(X+Y,5),2),230,40)':g='90':b='if(lt(mod(X+Y,5),2),40,230)'";
    let small = "scale=out_color_matrix=bt709:out_range=tv:flags=area+accurate_rnd,format=yuv420p";
    let kinds = [("rgb.mkv", "libx264rgb", "rgb24"), ("full.mkv", "ffv1", "yuv444p"), ("half.mkv", "ffv1", "yuv422p"), ("clear.mov", "qtrle", "argb")];
    for (name, encoder, format) in kinds {
        let (clip, made) = (file(&format!("fine-{name}")), file(&format!("fine-{name}.mp4")));
        let mut args = strings!["-loglevel", "error", "-y", "-f", "lavfi", "-i", lines, "-c:v", encoder, "-pix_fmt", format];
        if format.starts_with("yuv") {
            args.extend(strings!["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]);
        }
        args.push(clip.clone());
        run_ffmpeg(&args.iter().map(String::as_str).collect::<Vec<_>>());
        ok(&["fx", "apply", &clip, &made, "--effect", "vignette", "--amount", "0"]);
        let compare = format!("[0]setpts=N[a];[1]{small},setpts=N[b];[a][b]psnr");
        let compared = std::process::Command::new(joedit::core::shared::FFMPEG.as_str()).args(["-hide_banner", "-i", &made, "-i", &clip, "-lavfi", &compare, "-f", "null", "-"]).output().unwrap();
        let text = String::from_utf8_lossy(&compared.stderr).into_owned();
        let colour = |name: &str| text.split(&format!(" {name}:")).nth(1).and_then(|rest| rest.split_whitespace().next()).and_then(|number| number.parse::<f64>().ok()).unwrap_or(0.0);
        assert!(colour("u") > 34.0 && colour("v") > 34.0, "{name}: u {} dB, v {} dB", colour("u"), colour("v"));
    }
}

// Effects ("shake+grain") on a picture that answers its color at x, y (0..1): the pixels.
fn drawn(names: &str, set: &str, width: u32, height: u32, color: impl Fn(f64, f64) -> [u8; 4]) -> Vec<u8> {
    let names: Vec<String> = names.split('+').map(String::from).collect();
    let steps = fx::prepare_effects(&names, &fx::parse_set(set).unwrap(), None).unwrap();
    let at = |n: u32, of: u32| (f64::from(n) + 0.5) / f64::from(of);
    let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).flat_map(|(x, y)| color(at(x, width), at(y, height))).collect();
    fx::effect_frame(pixels, width, height, &steps, fx::Moment { time: 1.5, ..Default::default() }).unwrap()
}

fn mean_green(pixels: &[u8]) -> f64 {
    pixels.chunks_exact(4).map(|p| f64::from(p[1])).sum::<f64>() / (pixels.len() / 4) as f64
}

#[test]
fn line_drawings_are_as_strong_on_4k_and_find_faint_edges_in_a_small_picture() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // Soft edges, as wide a part of the picture at both sizes (4.0 drew them half as strong on 4K).
    let hills = |x: f64, y: f64| {
        let v = (128.0 + 60.0 * (x * 60.0).sin() * (y * 70.0).sin()) as u8;
        [v, v, v, 255]
    };
    for name in ["sketch", "neon"] {
        let change = |side: u32| (mean_green(&drawn(name, "", side, side, hills)) - mean_green(&drawn(name, "", side, side, |_, _| [128, 128, 128, 255]))).abs();
        let (normal, big) = (change(1080), change(2160));
        assert!(normal > 3.0 && (big / normal - 1.0).abs() < 0.2, "{name}: {normal} and {big}");
    }
    // A slightly lighter box on grey, at 360p: its outline shines.
    let faint = |x: f64, y: f64| if (0.19..0.81).contains(&x) && (0.22..0.78).contains(&y) { [128, 128, 128, 255] } else { [112, 112, 112, 255] };
    let brightest = drawn("neon", "", 640, 360, faint).chunks_exact(4).map(|p| p[0]).max().unwrap();
    assert!(brightest > 150, "{brightest}");
}

#[test]
fn a_glow_around_letters_leaves_the_gaps_between_them_see_through() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // White bars 24 pixels wide on nothing, 16 apart.
    let bars = |x: f64, y: f64| if (0.2..0.8).contains(&y) && (x * 640.0) % 40.0 < 24.0 { [255; 4] } else { [0; 4] };
    for name in ["bloom", "neon"] {
        let made = drawn(name, "", 640, 360, bars);
        let gap = &made[(180 * 640 + 320 + 32) * 4..][..4];
        assert!((10..=100).contains(&gap[3]), "{name}: {gap:?}");
        assert_eq!(made[(180 * 640 + 320 + 12) * 4 + 3], 255, "{name}");
    }
}

#[test]
fn neon_draws_no_line_where_a_picture_fades_out() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // A white bar that fades in over 180 pixels.
    let fade = |x: f64, y: f64| {
        let at = x * 640.0 - 230.0;
        if (0.2..0.8).contains(&y) && (0.0..360.0).contains(&at) { [255, 255, 255, (at / 180.0 * 255.0).min(255.0) as u8] } else { [0; 4] }
    };
    let made = drawn("neon", "", 640, 360, fade);
    let most = (215..260).map(|x| made[(180 * 640 + x) * 4 + 3]).max().unwrap();
    assert!(most < 60, "{most}");
}

#[test]
fn thermal_is_calm_on_fine_stripes_at_4k() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let made = drawn("thermal", "", 2160, 2160, |x, _| {
        let v = if ((x * 2160.0) as u32).is_multiple_of(3) { 230 } else { 20 };
        [v, v, v, 255]
    });
    let (low, high) = made[(1000 * 2160 + 500) * 4..][..600 * 4].chunks_exact(4).fold((255, 0), |(low, high), p| (p[0].min(low), p[0].max(high)));
    assert!(high - low < 12, "{low} to {high}");
}

#[test]
fn cells_show_the_mean_of_what_they_cover_in_any_shape() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let (width, height) = (640u32, 360u32);
    let picture = |value: &dyn Fn(u32, u32) -> u8| -> Vec<u8> { (0..width * height).flat_map(|n| { let v = value(n % width, n / width); [v, v, v, 255] }).collect() };
    let half_way = |name: &str, set: &str, picture: &[u8]| fx::transition_frame(&fx::prepare_transition(name, &fx::parse_set(set).unwrap()).unwrap(), picture, picture, width, height, 0.5).unwrap();
    // Cells 80 wide and 2 high on stripes 4 high: they stay, and the other way round too.
    let spread = |pixels: &[u8]| { let mean = mean_green(pixels); pixels.chunks_exact(4).map(|p| (f64::from(p[1]) - mean).abs()).sum::<f64>() / f64::from(width * height) };
    for (set, stripes) in [("squaresMin=8 180", picture(&|_, y| if y / 4 % 2 == 0 { 220 } else { 30 })), ("squaresMin=320 6", picture(&|x, _| if x / 4 % 2 == 0 { 220 } else { 30 }))] {
        let made = half_way("pixelize", set, &stripes);
        assert!(spread(&made) > spread(&stripes) * 0.95, "{set}: {} became {}", spread(&stripes), spread(&made));
    }
    // Settings that move are rounded as the graphics chip rounds them: with 0.3 steps there are none, and the cells are tiny.
    let halves = picture(&|x, _| if x < width / 2 { 220 } else { 30 });
    let moving = fx::prepare_transition("pixelize", &fx::parse_set("steps=0@0>10@1").unwrap()).unwrap();
    let made = fx::transition_frame(&moving, &halves, &halves, width, height, 0.03).unwrap();
    assert!(spread(&made) > spread(&halves) * 0.95, "steps that begin: {} became {}", spread(&halves), spread(&made));
    // One white pixel in 16: every cell of 32 x 18 is as bright as they are together (in light: 1/16 of white).
    let dots = picture(&|x, y| if x % 4 == 0 && y % 4 == 0 { 255 } else { 0 });
    for name in ["pixelize", "hexagonalize"] {
        let made = half_way(name, "", &dots);
        let (low, high) = made.chunks_exact(4).fold((255, 0), |(low, high), p| (p[1].min(low), p[1].max(high)));
        assert!(low > 60 && high < 82, "{name}: {low} to {high}");
    }
}

#[test]
fn a_small_picture_on_the_crt_has_no_bands() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    let (width, height) = (640, 360);
    let pixels = drawn("crt", "", width, height, |_, _| [150, 150, 150, 255]);
    // The mean of every 6 rows, in the middle of the tube.
    let rows: Vec<f64> = pixels.chunks_exact(width as usize * 4 * 6).skip(20).take(20).map(|rows| mean_green(&rows.chunks_exact(4).enumerate().filter(|(n, _)| (200..440).contains(&(n % 640))).flat_map(|(_, p)| p.to_vec()).collect::<Vec<u8>>())).collect();
    let (low, high) = rows.iter().fold((f64::MAX, f64::MIN), |(low, high), v| (low.min(*v), high.max(*v)));
    assert!(high - low < 6.0, "{low} to {high}");
}

#[test]
fn a_picture_that_is_moved_stays_sharp() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // Lines 5 pixels apart, moved sideways by up to half a pixel.
    let (width, height) = (400u32, 400u32);
    let lines = |x: f64, _: f64| {
        let v = (128.0 + 80.0 * (x * f64::from(width) * std::f64::consts::TAU / 5.0).sin()) as u8;
        [v, v, v, 255]
    };
    let contrast = |pixels: &[u8]| {
        let mean = mean_green(pixels);
        (pixels.chunks_exact(4).map(|p| (f64::from(p[1]) - mean).powi(2)).sum::<f64>() / (pixels.len() / 4) as f64).sqrt()
    };
    let (before, after) = (contrast(&drawn("wave", "strength=0", width, height, lines)), contrast(&drawn("wave", "strength=0.5", width, height, lines)));
    assert!(after > before * 0.93, "{before} became {after}"); // 4.0: 0.85
}

#[test]
fn grain_leaves_black_black_and_a_glow_reaches_beyond_a_cutout() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    assert!(drawn("grain", "strength=0.3", 64, 64, |_, _| [0, 0, 0, 255]).chunks_exact(4).all(|p| p[..3].iter().all(|v| *v <= 1)));
    assert!(drawn("grain", "strength=0.3", 64, 64, |_, _| [90, 90, 90, 255]).chunks_exact(4).any(|p| p[1].abs_diff(90) > 20));
    // A white bar on nothing: beside it there is light now.
    let glow = drawn("bloom", "", 128, 64, |x, _| if x < 0.5 { [255; 4] } else { [0; 4] });
    let beside = &glow[(32 * 128 + 70) * 4..][..4];
    let far = &glow[(32 * 128 + 127) * 4..][..4];
    assert!((20..=100).contains(&beside[3]) && beside[0] > 200 && far[3] < beside[3], "{beside:?} {far:?}");
}

#[test]
fn transitions_have_smooth_edges_and_sharp_pictures() {
    if !has_gpu() {
        return skip("no graphics chip");
    }
    // Single pixels of detail in both pictures; the second is much brighter.
    let (width, height) = (320u32, 180u32);
    let picture = |base: u8| -> Vec<u8> { (0..width * height).flat_map(|n| [base + ((n % width + n / width) % 2) as u8 * 40, base, base, 255]).collect() };
    let (from, to) = (picture(10), picture(200));
    for name in ["angular", "circle-crop", "heart", "pinwheel", "polar-function", "wipe-left"] {
        let shader = fx::prepare_transition(name, &Default::default()).unwrap();
        // (circle-crop goes over black: its middle is the first picture, small, a little before half way.)
        let made = fx::transition_frame(&shader, &from, &to, width, height, 0.33).unwrap();
        let same = |n: usize, picture: &[u8]| made[n * 4..][..3].iter().zip(&picture[n * 4..]).all(|(a, b)| a.abs_diff(*b) <= 1);
        let kept = (0..(width * height) as usize).filter(|n| same(*n, &from) || same(*n, &to) || made[n * 4..][..3] == [0, 0, 0]).count() as f64 / f64::from(width * height);
        let between = made.chunks_exact(4).filter(|p| (70..180).contains(&p[1]) || name == "circle-crop" && (3..9).contains(&p[1])).count();
        assert!(kept > 0.93, "{name}: only {kept} of the pixels are the pictures'");
        assert!(between > 30, "{name}: {between} pixels on the edge are in between");
    }
}
