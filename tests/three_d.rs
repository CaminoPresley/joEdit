//! The 3d area: scene scripts, 3D titles and turntables rendered by headless Blender, and finding Blender.
//! (The file is three_d.rs, as a test name cannot start with a digit.) Run with: cargo test --test three_d

mod common;

use common::*;
use joedit::areas::{picture, three_d, video};
use std::fs;
use std::path::Path;

#[test]
fn title_renders_3d_letters_at_the_asked_size() {
    if !has_blender() {
        return skip("Blender not found");
    }
    let result = ok_json(&["3d", "title", &file("title3d.png"), "--text", "HELLO", "--width", "320", "--height", "180"]);
    assert_eq!(result["output"], file("title3d.png"));
    let info = picture::info(&file("title3d.png")).unwrap();
    assert_eq!((info.width, info.height, info.format.as_str()), (320, 180, "PNG"));
    // The letters in the middle are brighter than the dark background in the corner.
    assert!(mean(&file("title3d.png"), Some("120x40+100+50")) > mean(&file("title3d.png"), Some("40x30+0+0")) + 0.05);
    assert_eq!(cli(&["3d", "title", &file("x.png")]).code, 1); // no --text
}

#[test]
fn render_runs_a_scene_script_and_animates_it() {
    if !has_blender() {
        return skip("Blender not found");
    }
    fs::write(file("scene.py"), "ball = shape(\"sphere\", size=1, material=material(\"#FF3B30\"))\nkeyframe(ball, \"location\", {1: (-2, 0, 0.5), FRAMES: (2, 0, 0.5)})").unwrap();
    let result = ok_json(&["3d", "render", &file("scene.py"), &file("scene.mp4"), "--duration", "0.5", "--width", "320", "--height", "180", "--draft"]);
    assert_eq!(result["frames"], 15);
    let details = video::info(&file("scene.mp4")).unwrap();
    assert_eq!((details.width, details.height), (160, 90)); // draft = half size
    frame_at(&file("scene.mp4"), 0.0, &file("scene-start.png"));
    frame_at(&file("scene.mp4"), 0.45, &file("scene-end.png"));
    assert!(region_diff(&file("scene-start.png"), &file("scene-end.png"), "160x90+0+0") > 0.02);
}

#[test]
fn frame_renders_one_moment_of_the_full_length_scene_and_print_output_comes_back() {
    if !has_blender() {
        return skip("Blender not found");
    }
    fs::write(file("frames.py"), "shape(\"cube\")\nprint(\"frames\", FRAMES)\n").unwrap();
    let result = ok_json(&[
        "3d", "render", &file("frames.py"), &file("frame30.png"), "--duration", "2", "--frame", "30", "--fps", "30", "--width", "160", "--height", "90", "--draft",
    ]);
    assert_eq!(result["printed"], serde_json::json!(["frames 60"]));
}

#[test]
fn blender_is_found_in_the_windows_install_folders_newest_version_first() {
    let root = file("Blender Foundation");
    for version in ["Blender 4.2", "Blender 4.10", "Blender 5.0", "Blender 3.6"] {
        fs::create_dir_all(Path::new(&root).join(version)).unwrap();
        if version != "Blender 5.0" {
            fs::write(Path::new(&root).join(version).join("blender.exe"), "").unwrap(); // 5.0 is half-uninstalled
        }
    }
    let found: Vec<String> = three_d::windows_blenders(&root)
        .iter()
        .map(|p| Path::new(p).parent().unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(found, ["Blender 4.10", "Blender 4.2", "Blender 3.6"]);
}

#[test]
fn a_broken_scene_script_reports_its_own_line() {
    if !has_blender() {
        return skip("Blender not found");
    }
    fs::write(file("broken.py"), "shape(\"pyramid\")\n").unwrap();
    let result = cli(&["3d", "render", &file("broken.py"), &file("x.png")]);
    assert_eq!(result.code, 1);
    assert!(result.stderr.contains("broken.py\", line 1"), "{}", result.stderr);
    assert!(result.stderr.contains("Unknown shape 'pyramid'"), "{}", result.stderr);
}

// The picture's corner has this color, to the two levels in 255 that Cycles' denoiser may round it by at the edges.
fn corner_is(picture: &str, color: [u8; 3]) {
    let found = image::open(picture).unwrap().to_rgb8().get_pixel(2, 2).0;
    assert!(found.iter().zip(color).all(|(a, b)| a.abs_diff(b) <= 2), "{found:?} is not {color:?}");
}

#[test]
fn title_colors_are_exact_and_follow_the_brand() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // White is white (not 197 grey), and the brand's background is exactly its color, like in 2D graphics.
    ok(&["3d", "title", &file("white3d.png"), "--text", "HI", "--background=#FFFFFF", "--width", "160", "--height", "90"]);
    corner_is(&file("white3d.png"), [255, 255, 255]);
    fs::write(file("brand3d.json"), r##"{"colors": {"background": "#101820", "primary": "#FF5A36", "text": "#F2E9DC"}, "fonts": {"heading": "Bebas Neue", "body": "Inter"}}"##).unwrap();
    ok(&["3d", "title", &file("brand3d.png"), "--text", "HI", "--brand", &file("brand3d.json"), "--width", "160", "--height", "90"]);
    corner_is(&file("brand3d.png"), [16, 24, 32]);
}

#[test]
fn title_fonts_by_name_and_long_subtitles_fit() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // "Bebas Neue" (the name used everywhere else) and "BebasNeue" are the same font.
    ok(&["3d", "title", &file("bebas1.png"), "--text", "HI", "--font", "Bebas Neue", "--width", "160", "--height", "90"]);
    ok(&["3d", "title", &file("bebas2.png"), "--text", "HI", "--font", "BebasNeue", "--width", "160", "--height", "90"]);
    assert!(region_diff(&file("bebas1.png"), &file("bebas2.png"), "160x90+0+0") < 0.01);
    let unknown = cli(&["3d", "title", &file("x.png"), "--text", "HI", "--font", "Comic Sansz"]);
    assert!(unknown.code == 1 && unknown.stderr.contains("Unknown font"), "{}", unknown.stderr);
    let emoji = cli(&["3d", "title", &file("x.png"), "--text", "Hi 🎉"]);
    assert!(emoji.code == 1 && emoji.stderr.contains("no letters"), "{}", emoji.stderr);
    // A long subtitle is made smaller to fit: the frame's left and right edges look the same as with none.
    let long = "Built for every day, in every kind of weather, by people who care about the details";
    ok(&["3d", "title", &file("sub-none.png"), "--text", "AERO", "--width", "320", "--height", "180"]);
    ok(&["3d", "title", &file("sub-long.png"), "--text", "AERO", "--subtitle", long, "--width", "320", "--height", "180"]);
    assert!(region_diff(&file("sub-none.png"), &file("sub-long.png"), "8x60+0+100") < 0.02, "the subtitle runs off the left edge");
    assert!(region_diff(&file("sub-none.png"), &file("sub-long.png"), "8x60+312+100") < 0.02, "the subtitle runs off the right edge");
    assert!(region_diff(&file("sub-none.png"), &file("sub-long.png"), "200x40+60+110") > 0.01, "no subtitle");
}

#[test]
fn render_checks_its_settings_and_scripts_use_font_names() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // (3.2's order of arguments, and a frame rate that is not whole.)
    fs::write(file("words3d.py"), "text3d(\"HI\", 1, 0.15, 0.02, \"Bebas Neue\", material(\"#FF0000\"))\n").unwrap();
    ok(&["3d", "render", &file("words3d.py"), &file("words3d.png"), "--width", "160", "--height", "90", "--draft", "--fps", "29.97"]);
    fs::write(file("badfont.py"), "text3d(\"HI\", font=\"Nope Sans\")\n").unwrap();
    let bad = cli(&["3d", "render", &file("badfont.py"), &file("x.png"), "--width", "160", "--height", "90", "--draft"]);
    assert!(bad.code == 1 && bad.stderr.contains("Unknown font \"Nope Sans\""), "{}", bad.stderr);
    let jpg = cli(&["3d", "render", &file("words3d.py"), &file("x.jpg"), "--transparent"]);
    assert!(jpg.code == 1 && jpg.stderr.contains("--transparent"), "{}", jpg.stderr);
    assert_eq!(cli(&["3d", "render", &file("words3d.py"), &file("x.png"), "--width", "0"]).code, 1);
    assert_eq!(cli(&["3d", "render", &file("words3d.py"), &file("x.mp4"), "--fps", "0"]).code, 1);
}

#[test]
fn a_file_kind_3d_cannot_write_is_refused_before_blender_starts() {
    for name in ["kinds.py", "kinds.stl"] {
        fs::write(file(name), "").unwrap();
    }
    // A Blender that is only a file: the refusal must come before it is started.
    let refused = |args: &[&str]| {
        let run = cli_with(args, &[("JOEDIT_BLENDER", &file("kinds.py"))]);
        assert!(run.code == 1 && !run.stderr.contains("Blender could not start"), "{args:?}: {}", run.stderr);
        run.stderr
    };
    for kind in ["txt", "mp3", "json", "avif", "tif"] {
        let output = file(&format!("kinds-out.{kind}"));
        for args in [vec!["3d", "render", &file("kinds.py"), &output], vec!["3d", "turntable", &file("kinds.stl"), &output], vec!["3d", "title", &output, "--text", "A"]] {
            let said = refused(&args);
            assert!(said.contains(&format!("3D cannot be written as .{kind}")) && said.contains(".mp4") && said.contains(".png"), "{args:?}: {said}");
        }
        assert!(refused(&["3d", "check", &file("kinds.py"), &output]).contains("The check sheet is a picture"));
        assert!(!Path::new(&output).exists());
    }
}

#[test]
fn blender_ends_with_a_joedit_that_is_stopped_by_force() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // One long frame, and a temporary folder of its own, to see what is left in it.
    let scene = "import os\nshape(\"cube\")\nscene = bpy.context.scene.cycles\nscene.samples, scene.use_adaptive_sampling = 1000000, False\nopen(\"PID\", \"w\").write(str(os.getpid()))\n";
    fs::write(file("endless.py"), scene.replace("PID", &file("endless.pid").replace('\\', "/"))).unwrap();
    fs::write(file("quick.py"), "shape(\"cube\")\n").unwrap();
    let temporary = file("temporary");
    fs::create_dir_all(&temporary).unwrap();
    let places = ["TEMP", "TMP", "TMPDIR"].map(|name| (name, temporary.as_str()));
    let left = |start: &str| fs::read_dir(&temporary).unwrap().flatten().filter(|entry| entry.file_name().to_string_lossy().starts_with(start)).count();
    let wait = |what: &str, seconds: u64, done: &dyn Fn() -> bool| {
        let started = std::time::Instant::now();
        while !done() {
            assert!(started.elapsed().as_secs() < seconds, "{what}");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    };

    let mut joedit = std::process::Command::new(env!("CARGO_BIN_EXE_joedit"))
        .args(["3d", "render", &file("endless.py"), &file("endless.png"), "--width", "1920", "--height", "1080"])
        .env("JOEDIT_HOME", lib())
        .envs(places)
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    // (Other tests of this file may be rendering: it waits for its turn.)
    wait("Blender did not start", 600, &|| fs::read_to_string(file("endless.pid")).is_ok_and(|pid| !pid.is_empty()));
    std::thread::sleep(std::time::Duration::from_secs(4)); // now it renders
    let blender: serde_json::Value = fs::read_to_string(file("endless.pid")).unwrap().parse::<u64>().unwrap().into();
    let is_running = joedit::core::shared::is_running;
    assert!(is_running(&blender) && left("joedit-3d-") == 1);
    joedit.kill().unwrap();
    joedit.wait().unwrap();
    wait("Blender still runs", 10, &|| !is_running(&blender));

    // The next render gets its turn, and clears what the stopped one left.
    let next = cli_with(&["3d", "render", &file("quick.py"), &file("quick.png"), "--width", "64", "--height", "36", "--samples", "1"], &places);
    assert_eq!(next.code, 0, "{}", next.stderr);
    assert_eq!((left("joedit"), left("blender")), (0, 0), "{:?}", fs::read_dir(&temporary).unwrap().flatten().collect::<Vec<_>>());
}

#[test]
fn turntable_spins_a_model() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // A small pyramid written by hand as an .obj model.
    fs::write(file("pyramid.obj"), ["v -1 -1 0", "v 1 -1 0", "v 1 1 0", "v -1 1 0", "v 0 0 1.5", "f 1 2 5", "f 2 3 5", "f 3 4 5", "f 4 1 5", "f 1 4 3 2"].join("\n")).unwrap();
    let result = ok_json(&["3d", "turntable", &file("pyramid.obj"), &file("turn.mp4"), "--duration", "1", "--width", "320", "--height", "180", "--draft"]);
    assert_eq!(result["frames"], 30);
    near(video::info(&file("turn.mp4")).unwrap().duration, 1.0, 0.1);
}

// How many pixels of each row (top to bottom) are the title's purple.
fn purple_rows(path: &str) -> Vec<usize> {
    let picture = image::open(path).unwrap().to_rgb8();
    let purple = |[r, g, b]: [u8; 3]| b > 120 && b > g.saturating_add(50) && r < 210;
    (0..picture.height()).map(|y| (0..picture.width()).filter(|&x| purple(picture.get_pixel(x, y).0)).count()).collect()
}

// The rows where the letters are (more than a fifth of the widest row is purple), and the first and last rows with
// any purple at all.
fn letter_rows(rows: &[usize]) -> (usize, usize, usize, usize) {
    let widest = *rows.iter().max().unwrap();
    assert!(widest > 50, "no title ({widest} purple pixels in the widest row)");
    let full = |count: &usize| *count > widest / 5;
    let any = |count: &usize| *count > 0;
    (rows.iter().position(full).unwrap(), rows.iter().rposition(full).unwrap(), rows.iter().position(any).unwrap(), rows.iter().rposition(any).unwrap())
}

#[test]
fn title_letters_have_no_spikes() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // Bebas Neue's "A" has a tiny back-and-forth step in its outline, which a bevel turned into a spike hanging
    // below the letter. Now there is no purple below the letters' last full row, only the white backdrop.
    ok(&["3d", "title", &file("ava.png"), "--text", "AVA", "--color", "#7C5CFF", "--background", "#FFFFFF", "--width", "640", "--height", "360"]);
    let (_, bottom, _, last) = letter_rows(&purple_rows(&file("ava.png")));
    assert!(last - bottom <= 4, "purple reaches {} rows below the letters (a spike)", last - bottom);
    // A rough hand-drawn font (thousands of tiny wiggles) stays inside its letters too.
    let rough = ["/System/Library/Fonts/Supplemental/Chalkduster.ttf", "C:\\Windows\\Fonts\\CHILLER.TTF"].into_iter().find(|f| Path::new(f).exists());
    if let Some(font) = rough {
        ok(&["3d", "title", &file("rough.png"), "--text", "BRAND", "--color", "#7C5CFF", "--font", font, "--background", "#FFFFFF", "--width", "640", "--height", "360"]);
        let (top, bottom, first, last) = letter_rows(&purple_rows(&file("rough.png")));
        assert!(top - first <= 12 && last - bottom <= 12, "spikes: purple from row {first} to {last}, the letters from {top} to {bottom}");
    }
}

#[test]
fn a_white_backdrop_keeps_a_white_model_visible() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // A white world lit the scene so brightly that a white cube on white was pure white.
    let cube = ["v -1 -1 -1", "v 1 -1 -1", "v 1 1 -1", "v -1 1 -1", "v -1 -1 1", "v 1 -1 1", "v 1 1 1", "v -1 1 1"];
    let faces = ["f 1 2 3 4", "f 5 8 7 6", "f 1 5 6 2", "f 2 6 7 3", "f 3 7 8 4", "f 4 8 5 1"];
    fs::write(file("cube.obj"), [&cube[..], &faces[..]].concat().join("\n")).unwrap();
    ok(&["3d", "turntable", &file("cube.obj"), &file("white-cube.png"), "--background", "#FFFFFF", "--width", "320", "--height", "180"]);
    corner_is(&file("white-cube.png"), [255, 255, 255]); // the backdrop is exactly white
    let middle = mean(&file("white-cube.png"), Some("100x100+110+50"));
    assert!(middle < 0.9, "the white cube disappears into the white backdrop (brightness {middle})");
    assert!(mean(&file("white-cube.png"), Some("20x170+0+5")) > 0.97, "the backdrop is not white at the sides");
}

#[test]
fn the_forecast_leaves_out_the_wait_for_another_render() {
    if !has_blender() {
        return skip("Blender not found");
    }
    fs::write(file("wait.py"), "shape(\"cube\")\n").unwrap();
    let folder = &*joedit::core::shared::PACK_ENVIRONMENTS;
    fs::create_dir_all(folder).unwrap();
    let other = fs::OpenOptions::new().create(true).truncate(false).write(true).open(folder.join("blender.lock")).unwrap();
    other.lock().unwrap();
    let started = std::time::Instant::now();
    let checking = std::thread::spawn(|| ok_json(&["3d", "check", &file("wait.py"), &file("wait.png"), "--duration", "0.1", "--width", "64", "--height", "36"]));
    std::thread::sleep(std::time::Duration::from_secs(8));
    drop(other);
    let forecast = checking.join().unwrap()["secondsToRenderAll"].as_f64().unwrap();
    let took = started.elapsed().as_secs_f64();
    assert!(forecast < took - 6.0, "a forecast of {forecast} s, after a check that took {took:.1} s with 8 s of waiting");
}

#[test]
fn the_answer_names_the_engine_and_device_that_a_script_chose() {
    if !has_blender() {
        return skip("Blender not found");
    }
    let run = |line: &str| {
        fs::write(file("chosen.py"), format!("shape(\"cube\")\n{line}\n")).unwrap();
        ok_json(&["3d", "render", &file("chosen.py"), &file("chosen.png"), "--width", "64", "--height", "36", "--samples", "4"])
    };
    let processor = run("bpy.context.scene.cycles.device = \"CPU\"");
    assert_eq!((&processor["engine"], &processor["device"]), (&serde_json::json!("cycles"), &serde_json::json!("CPU")));
    let eevee = run("bpy.context.scene.render.engine = kit._engine_name(\"eevee\")");
    assert_eq!((&eevee["engine"], &eevee["device"]), (&serde_json::json!("eevee"), &serde_json::Value::Null));
}

// How wide and tall an outline is, and how much ink it holds (holes and all: the shoelace sum).
fn measure(lines: &[Vec<[f32; 2]>]) -> (f32, f32, f32) {
    let span = |i: usize| {
        let all = || lines.iter().flatten().map(|p| p[i]);
        all().fold(f32::MIN, f32::max) - all().fold(f32::MAX, f32::min)
    };
    let area = |line: &Vec<[f32; 2]>| (0..line.len()).map(|i| (line[i], line[(i + 1) % line.len()])).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum::<f32>() / 2.0;
    (span(0), span(1), lines.iter().map(area).sum::<f32>().abs())
}

#[test]
fn letters_have_weights_and_every_script() {
    let thin = measure(&three_d::letter_outlines("SOLENNE", "Montserrat", 200).unwrap());
    let bold = measure(&three_d::letter_outlines("SOLENNE", "Montserrat", 800).unwrap());
    assert!(bold.2 > 2.0 * thin.2, "weight 800 has {} ink, weight 200 {}", bold.2, thin.2);
    // A second line makes it taller, and it stays centered on 0, 0.
    let two = three_d::letter_outlines("SO\nLENNE", "Montserrat", 700).unwrap();
    assert!(measure(&two).1 > 1.5 * bold.1);
    let highest = two.iter().flatten().map(|p| p[1]).fold(f32::MIN, f32::max);
    near(f64::from(highest), f64::from(measure(&two).1) / 2.0, 0.001);
    // Arabic letters join (fewer outlines than letters), when this computer has a font for them.
    if let Ok(joined) = three_d::letter_outlines("سسسس", "Inter", 700) {
        assert_eq!(joined.len(), 1, "four joined letters are one outline");
    }
    assert!(three_d::letter_outlines("🎉", "Inter", 700).unwrap_err().to_string().contains("no letters"));
    assert!(three_d::letter_outlines("Hi", "Comic Sansz", 700).unwrap_err().to_string().contains("Unknown font"));
}

#[test]
fn an_orbit_ends_where_it_says_and_a_whole_turn_loops() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // 3.2 never keyed the last frame, so an orbit stopped short of its end.
    fs::write(
        file("orbit.py"),
        r#"shape("cube")
import math
def angle(cam, frame):
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    at = cam.matrix_world.translation
    return round(math.degrees(math.atan2(at.y, at.x))) % 360
part = orbit_camera(turns=0.25, start=-90)
print(angle(part, 1), angle(part, FRAMES))
whole = orbit_camera(turns=1, start=0)
print(angle(whole, 1), angle(whole, FRAMES), round(360 - 360 / FRAMES))
"#,
    )
    .unwrap();
    let result = ok_json(&["3d", "render", &file("orbit.py"), &file("orbit.png"), "--duration", "1", "--width", "64", "--height", "36", "--draft"]);
    assert_eq!(result["printed"], serde_json::json!(["270 0", "0 348 348"]));
}

#[test]
fn passes_are_written_beside_the_picture_and_line_up_with_it() {
    if !has_blender() {
        return skip("Blender not found");
    }
    fs::write(
        file("passes.py"),
        "near = shape(\"cube\", size=1, location=(-1, -1, 0.5))\nfar = shape(\"cube\", size=1, location=(1.2, 2, 0.5))\nground()\nsubject(near)\ncamera((0, -7, 1.2), (0, 0, 0.5))\n",
    )
    .unwrap();
    let size = ["--width", "320", "--height", "180", "--samples", "8"];
    let (scene, picture, moving) = (file("passes.py"), file("passes.png"), file("moving.mp4"));
    let result = ok_json(&[&["3d", "render", &scene, &picture, "--passes", "clay,depth,normal,mask"][..], &size].concat());
    for pass in ["clay", "depth", "normal", "mask"] {
        let made = file(&format!("passes-{pass}.png"));
        assert_eq!(result["passes"][pass], made);
        let info = picture::info(&made).unwrap();
        assert_eq!((info.width, info.height), (320, 180), "{pass}");
    }
    // The near cube is the subject (white in the mask, the far one black), and nearer is whiter in the depth.
    let (front, behind) = (Some("20x20+105+90"), Some("16x16+200+72"));
    assert!(mean(&file("passes-mask.png"), front) > 0.98 && mean(&file("passes-mask.png"), behind) < 0.02);
    assert!(mean(&file("passes-depth.png"), front) > mean(&file("passes-depth.png"), behind) + 0.1);
    let camera: serde_json::Value = serde_json::from_str(&fs::read_to_string(file("passes-camera.json")).unwrap()).unwrap();
    assert_eq!((&camera["width"], camera["frames"].as_array().unwrap().len()), (&serde_json::json!(320), 1));
    // A video gets a video of each pass, as long as itself.
    ok_json(&[&["3d", "render", &scene, &moving, "--passes", "depth", "--duration", "0.2"][..], &size].concat());
    near(video::info(&file("moving-depth.mp4")).unwrap().duration, 0.2, 0.02);
    let bad = cli(&["3d", "render", &file("passes.py"), &file("x.png"), "--passes", "dept"]);
    assert!(bad.code == 1 && bad.stderr.contains("Passes: clay, depth"), "{}", bad.stderr);
}

#[test]
fn check_reports_what_looks_wrong_and_stays_quiet_when_nothing_is() {
    if !has_blender() {
        return skip("Blender not found");
    }
    let small = ["--duration", "0.2", "--width", "160", "--height", "90", "--samples", "4"];
    let check = |name: &str, script: &str| {
        let (scene, sheet) = (file(&format!("{name}.py")), file(&format!("{name}.png")));
        fs::write(&scene, script).unwrap();
        let result = ok_json(&[&["3d", "check", &scene, &sheet][..], &small].concat());
        assert!(Path::new(&file(&format!("{name}-frame.png"))).exists());
        assert!(result["secondsToRenderAll"].as_f64().unwrap() > 0.0);
        let codes: Vec<String> = result["scene"]["faults"].as_array().unwrap().iter().map(|f| f["code"].as_str().unwrap().to_string()).collect();
        codes
    };
    let mug = "mug = lathe([(0, 0), (0.04, 0), (0.04, 0), (0.04, 0.1)], surface(\"ceramic\"), wall=0.004)\ntable = shape(\"cube\", size=(1, 0.6, 0.04), location=(0, 0, 0.7))\nground()\n";
    let four = "legs = [shape(\"cube\", size=(0.04, 0.04, 0.68), location=(x, y, 0.34)) for x in (-0.45, 0.45) for y in (-0.25, 0.25)]\n";
    let codes = check("standing", &format!("{mug}{four}place(mug, on=table, at=(0.1, 0))\nshoot([mug, table])\nrig(\"soft_product\")\n"));
    assert!(codes.is_empty(), "a mug on a table is fine, but: {codes:?}");
    let codes = check("floating", &format!("{mug}{four}mug.location = (0, 0, 0.9)\nshoot(table)\n"));
    assert_eq!(codes, ["floating"]);
    let codes = check("away", "shape(\"cube\", location=(0, 0, 0.5))\nground()\ncamera((0, -5, 1), (0, -20, 1))\n");
    assert_eq!(codes, ["behind-camera"]);
    // (Starting with the mark that Windows' editors put before UTF-8.)
    let codes = check("unlit", "\u{feff}shape(\"cube\")\nshoot()\nsky(\"#000000\")\nfor light in [o for o in bpy.context.scene.objects if o.type == \"LIGHT\"]:\n    bpy.data.objects.remove(light)\nsoftbox((0, -5, 3), (0, 0, 0), 0)\n");
    assert_eq!(codes, ["black"]);
    // A black thing on nothing is there: with --transparent the alpha counts.
    let black = "shape(\"cube\", material=material(\"#000000\", rough=1))\nshoot()\nsky(\"#000000\")\nsoftbox((0, -5, 3), (0, 0, 0), 0)\n";
    for (more, faults) in [(&[][..], 1), (&["--transparent"], 0)] {
        fs::write(file("black.py"), black).unwrap();
        let result = ok_json(&[&["3d", "check", &file("black.py"), &file("black.png")][..], &small, more].concat());
        assert_eq!(result["scene"]["faults"].as_array().unwrap().len(), faults, "{more:?}: {}", result["scene"]["faults"]);
    }
}

#[test]
fn every_rig_and_every_surface_works_and_mistakes_name_the_choices() {
    if !has_blender() {
        return skip("Blender not found");
    }
    let script = "balls = [shape(\"sphere\", size=0.1, location=(0.12 * (i % 8), 0, 0.05 + 0.12 * (i // 8)), material=surface(name)) for i, name in enumerate(SURFACES)]\nfor name in RIGS:\n    rig(name)\nfor move in MOVES:\n    shoot(move=move)\nprint(len(SURFACES) > 30, len(RIGS))\n";
    fs::write(file("all3d.py"), script).unwrap();
    let small = ["--duration", "0.2", "--width", "160", "--height", "90", "--samples", "4"];
    let (scene, picture) = (file("all3d.py"), file("all3d.png"));
    let result = ok_json(&[&["3d", "render", &scene, &picture][..], &small].concat());
    assert_eq!(result["printed"], serde_json::json!(["True 13"]));
    for (line, says) in [("rig(\"disco\")", "dark_product"), ("shape(\"cube\", material=surface(\"plush\"))", "velvet"), ("asset(\"chair_that_is_not\")", "3d assets"), ("load(\"nope.glb\")", "There is no model at"), ("shape(\"cube\")\nshoot(move=\"zoom\")", "push_in")] {
        fs::write(file("wrong3d.py"), format!("shape(\"sphere\")\n{line}\n")).unwrap();
        let wrong = cli(&["3d", "render", &file("wrong3d.py"), &file("x.png")]);
        assert!(wrong.code == 1 && wrong.stderr.contains(says), "{line}: {}", wrong.stderr);
    }
}

#[test]
fn a_dark_studio_gets_its_own_samples_and_chosen_ones_are_kept() {
    if !has_blender() {
        return skip("Blender not found");
    }
    let samples = |name: &str, command: &str, script: &str, more: &[&str]| {
        let (scene, picture) = (file(&format!("{name}.py")), file(&format!("{name}.png")));
        fs::write(&scene, format!("shape(\"sphere\", size=0.1, location=(0, 0, 0.05))\nshoot()\n{script}\n")).unwrap();
        let result = ok_json(&[&["3d", command, &scene, &picture, "--duration", "0.1", "--width", "64", "--height", "36"][..], more].concat());
        result["samples"].as_f64().unwrap()
    };
    assert_eq!(samples("dark", "render", "rig(\"glass\")", &[]), 160.0);
    assert_eq!(samples("darkfilm", "check", "rig(\"glass\")", &[]), 80.0);
    assert_eq!(samples("asked", "render", "rig(\"glass\")", &["--samples", "70"]), 70.0);
    assert_eq!(samples("lighter", "render", "rig(\"glass\")\nrig(\"overcast\")", &[]), 128.0);
    assert_eq!(samples("own", "check", "bpy.context.scene.cycles.samples = 20\nrig(\"glass\")", &[]), 20.0);
    assert_eq!(samples("quick", "check", "rig(\"glass\")", &["--engine", "eevee"]), 64.0);
    // Chosen is chosen, also when it is what joEdit would take, and in whatever order.
    let settings = "cycles = bpy.context.scene.cycles\nprint(cycles.samples, cycles.use_adaptive_sampling, cycles.adaptive_min_samples)";
    assert_eq!(samples("same", "check", "bpy.context.scene.cycles.samples = 64\nrig(\"glass\")", &[]), 64.0);
    assert_eq!(samples("after", "check", "rig(\"glass\")\nbpy.context.scene.cycles.samples = 64", &[]), 64.0);
    assert_eq!(samples("uniform", "check", "bpy.context.scene.cycles.use_adaptive_sampling = False\nrig(\"glass\")", &[]), 64.0);
    // And a script sees the usual values after rig(), as it always did.
    let scene = file("seen.py");
    fs::write(&scene, format!("shape(\"sphere\")\nshoot()\nrig(\"glass\")\n{settings}\n")).unwrap();
    let seen = ok_json(&["3d", "check", &scene, &file("seen.png"), "--duration", "0.1", "--width", "64", "--height", "36"]);
    assert_eq!((&seen["printed"], &seen["samples"]), (&serde_json::json!(["64 True 0"]), &serde_json::json!(80)));
}

// How alike two pictures are in what changes across them: 1 = the same, 0 = nothing in common.
fn correlation(a: &[u8], b: &[u8]) -> f64 {
    let flat = |values: &[u8]| {
        // (Each colour around its own mean.)
        let means: Vec<f64> = (0..3).map(|c| values.iter().skip(c).step_by(3).map(|v| f64::from(*v)).sum::<f64>() / (values.len() / 3) as f64).collect();
        values.iter().enumerate().map(|(i, v)| f64::from(*v) - means[i % 3]).collect::<Vec<_>>()
    };
    let (a, b) = (flat(a), flat(b));
    let sum = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    sum(&a, &b) / (sum(&a, &a) * sum(&b, &b)).sqrt()
}

#[test]
fn every_thing_gets_its_own_piece_of_the_pattern() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // Two tiles side by side, seen from straight above. The pattern is shown as light, so only it counts.
    for (name, socket) in [("marble", "Base Color"), ("brushed_steel", "Roughness"), ("fabric", "Roughness")] {
        let script = format!(
            r##"
mat = surface("{name}", scale=25 if "{name}" != "marble" else 1)
links, shader = mat.node_tree.links, mat.node_tree.nodes["Principled BSDF"]
glow = mat.node_tree.nodes.new("ShaderNodeEmission")
links.new(shader.inputs["{socket}"].links[0].from_socket, glow.inputs["Color"])
links.new(glow.outputs[0], mat.node_tree.nodes["Material Output"].inputs["Surface"])
for x in (-0.55, 0.55):
    shape("cube", size=(1, 1, 0.1), location=(x, 0, 0), material=mat)
camera((0, -0.01, 50), (0, 0, 0), lens=500)
"##
        );
        fs::write(file("tiles.py"), script).unwrap();
        ok(&["3d", "render", &file("tiles.py"), &file("tiles.png"), "--width", "320", "--height", "180", "--samples", "16"]);
        let tiles = image::open(file("tiles.png")).unwrap().to_rgb8();
        let part = |x: u32| image::imageops::crop_imm(&tiles, x, 60, 60, 60).to_image();
        // (The same place of both tiles: they are 98 pixels apart.)
        let alike = correlation(part(81).as_raw(), part(179).as_raw());
        assert!(alike < 0.5, "the {name} tiles have the same pattern (correlation {alike:.3})");
    }
}

#[test]
fn brushed_round_things_have_no_seams() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // The pattern itself, drawn as light and so large that it is smooth: a sudden step can only be a seam.
    // (Woven things have a line where two sides meet, along the edges of their stitches: see the next test.)
    let script = r##"
mat = surface("brushed_steel")
nodes, links = mat.node_tree.nodes, mat.node_tree.links
shader = nodes["Principled BSDF"]
for node in nodes:
    if "Scale" in node.inputs and node.type in ("TEX_NOISE", "TEX_WAVE"):
        node.inputs["Scale"].default_value = 3 if node.type == "TEX_NOISE" else 0.3
        node.inputs["Detail"].default_value = 0
    if node.type == "VALTORGB":
        for element, light in zip(node.color_ramp.elements, (0, 1)):
            element.position, element.color = 0.2 + 0.6 * light, (light, light, light, 1)
glow = nodes.new("ShaderNodeEmission")
links.new(shader.inputs['Roughness'].links[0].from_socket, glow.inputs["Color"])
links.new(glow.outputs[0], nodes["Material Output"].inputs["Surface"])
shape("sphere", size=1, material=mat)
camera((2, -4, 4), (0, 0, 0), lens=180)
"##;
    fs::write(file("round.py"), script).unwrap();
    ok(&["3d", "render", &file("round.py"), &file("round.png"), "--width", "400", "--height", "400", "--samples", "64"]);
    let ball = image::open(file("round.png")).unwrap().to_luma8();
    let inside = |x: u32, y: u32| (f64::from(x) - 200.0).hypot(f64::from(y) - 200.0) < 125.0;
    // How much more the light changes over a pixel than right before and right after it, across and down.
    let step = |x: u32, y: u32, (right, down): (u32, u32)| {
        let light = |i: u32| i32::from(ball.get_pixel(x + right * i - right * 3, y + down * i - down * 3).0[0]);
        (light(4) - light(2)).abs() - (light(2) - light(0)).abs() - (light(6) - light(4)).abs()
    };
    let places = (70..330).flat_map(|y| (70..330).map(move |x| (x, y))).filter(|&(x, y)| inside(x, y));
    let seam = places.map(|(x, y)| step(x, y, (1, 0)).max(step(x, y, (0, 1)))).max().unwrap();
    assert!(seam <= 6, "a sudden step of {seam}");
}

#[test]
fn woven_round_things_keep_their_stitches_where_two_sides_meet() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // The height of the weave, drawn as light. The camera looks at the line where the side along x meets the one along y.
    let script = r##"
mat = surface("fabric")
nodes, links = mat.node_tree.nodes, mat.node_tree.links
shader = nodes["Principled BSDF"]
for node in nodes:
    if node.type == "TEX_WAVE":
        node.inputs["Scale"].default_value = 6
glow = nodes.new("ShaderNodeEmission")
links.new(shader.inputs["Normal"].links[0].from_node.inputs["Height"].links[0].from_socket, glow.inputs["Color"])
links.new(glow.outputs[0], nodes["Material Output"].inputs["Surface"])
shape("sphere", size=1, material=mat)
camera((4, -4, 0), (0, 0, 0), lens=180)
"##;
    fs::write(file("woven.py"), script).unwrap();
    ok(&["3d", "render", &file("woven.py"), &file("woven.png"), "--width", "400", "--height", "400", "--samples", "32"]);
    let ball = image::open(file("woven.png")).unwrap().to_luma8();
    // How much the light changes from one pixel to the next across a strip 40 pixels wide.
    let stitches = |left: u32| {
        let light = |x: u32, y: u32| f64::from(ball.get_pixel(x, y).0[0]);
        let places = (130..270).flat_map(|y| (left..left + 40).map(move |x| (x, y)));
        places.map(|(x, y)| (light(x + 1, y) - light(x, y)).abs()).sum::<f64>() / (140.0 * 40.0)
    };
    let (middle, sides) = (stitches(180), (stitches(110) + stitches(250)) / 2.0);
    assert!(middle > 0.6 * sides, "the stitches run together in the middle: {middle:.2} there, {sides:.2} beside it");
}

#[test]
fn the_asset_catalogue_is_pinned_and_searchable() {
    let mut starters = 0;
    for (name, asset) in joedit::core::shared::CATALOGUE_3D.iter() {
        assert!(["model", "texture", "hdri", "person", "motion"].contains(&asset.kind.as_str()), "{name}");
        assert!(!asset.files.is_empty(), "{name}");
        for (path, address, bytes, sha256) in &asset.files {
            assert!(sha256.len() == 64 && sha256.chars().all(|c| c.is_ascii_hexdigit()) && *bytes > 0, "{name}: {path}");
            assert!((address.starts_with("ph:") || address.starts_with("rb:")) && !path.contains("..") && !path.starts_with('/'), "{name}: {path}");
        }
        starters += usize::from(asset.starter);
    }
    assert!(starters > 20);
    let chairs = ok_json(&["3d", "assets", "arm", "chair"]);
    let names: Vec<&str> = chairs["assets"].as_array().unwrap().iter().map(|a| a["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"modern_arm_chair_01"), "{names:?}");
    assert_eq!(ok_json(&["3d", "assets", "xylophone"])["found"], 0);
    let unknown = cli(&["install", "3d:not_a_thing"]);
    assert!(unknown.code == 1 && unknown.stderr.contains("not_a_thing"), "{}", unknown.stderr);
}

#[test]
fn dropped_things_tip_over_and_stay_down() {
    if !has_blender() {
        return skip("Blender not found");
    }
    // Its origin is at its foot, like the catalogue's things: it must not stand up again like a roly-poly.
    let script = r#"
floor = ground()
post = shape("cylinder", size=(0.1, 0.1, 0.3), location=(0, 0, 0.15))
post.data.transform(Matrix.Translation((0, 0, 0.15 / post.scale.z)))
post.rotation_euler = (math.radians(70), 0, math.radians(30))
place(post, lift=0.02)
print(round(bounds(post)[0].z, 3))
settle([post], on=floor)
low, high = bounds(post)
print(abs(low.z) < 0.005, abs(high.z - 0.1) < 0.005)
shoot([post])
"#;
    fs::write(file("drop.py"), script).unwrap();
    let result = ok_json(&["3d", "render", &file("drop.py"), &file("drop.png"), "--width", "160", "--height", "90", "--draft"]);
    assert_eq!(result["printed"], serde_json::json!(["0.02", "True True"]));
}

#[test]
fn people_walk_where_they_face_and_sit_on_chairs() {
    let needed = ["man_suit", "walk", "sit", "modern_arm_chair_01"];
    if !has_blender() || needed.iter().any(|name| !joedit::core::shared::folder_3d(name).join(".installed").exists()) {
        return skip("Blender or the 3D assets (joedit install 3d) not found");
    }
    let script = r#"
def hips(person_, frame):
    bpy.context.scene.frame_set(frame)
    arm = next(o for o in person_.children_recursive if o.type == "ARMATURE")
    return arm.matrix_world @ arm.pose.bones["Bip01 Pelvis"].head
walker = person("man_suit", "walk", location=(5, 0, 0), facing=90)
a, b = hips(walker, 1), hips(walker, FRAMES)
print(1.0 < b.x - a.x < 1.8, abs(b.y - a.y) < 0.1)
chair = place(asset("modern_arm_chair_01"), turn=90)
sitter = place(person("man_suit", "sit"), on=chair)
seat = hips(sitter, 1)
print(0.45 < seat.z < 0.75, abs(seat.y) < 0.15)
shoot([chair, sitter])
"#;
    fs::write(file("people.py"), script).unwrap();
    let result = ok_json(&["3d", "render", &file("people.py"), &file("people.png"), "--duration", "1", "--width", "160", "--height", "90", "--draft"]);
    assert_eq!(result["printed"], serde_json::json!(["True True", "True True"]));
    assert_eq!(result["assets"].as_array().unwrap().len(), 4);
    // The pose pass draws a face on the one looking at the camera, the right way up, and none on the back of a head.
    let two = "person(\"man_suit\", \"idle\", location=(-0.6, 0, 0))\nperson(\"man_suit\", \"idle\", location=(0.6, 0, 0), facing=180)\ncamera((0, -5, 1.4), (0, 0, 1.2))\n";
    fs::write(file("faces.py"), two).unwrap();
    ok(&["3d", "render", &file("faces.py"), &file("faces.png"), "--passes", "pose", "--width", "640", "--height", "360", "--samples", "4"]);
    let pose = image::open(file("faces-pose.png")).unwrap().to_rgb8();
    let find = |color: [u8; 3]| -> Vec<(u32, u32)> { pose.enumerate_pixels().filter(|(_, _, p)| p.0 == color).map(|(x, y, _)| (x, y)).collect() };
    let (nose, eye) = (find([255, 0, 0]), find([170, 0, 255]));
    assert!(!nose.is_empty() && !eye.is_empty() && nose.iter().chain(&eye).all(|(x, _)| *x < 320), "{nose:?} {eye:?}");
    assert!(nose.iter().map(|p| p.1).max() > eye.iter().map(|p| p.1).max(), "the nose is under the eyes");
}
