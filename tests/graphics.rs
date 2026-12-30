//! Graphics: HTML pages in Chrome (still, render), the Skia templates (title, lower third, counter) and the
//! agent's own canvas draw modules (run in QuickJS). Run with: cargo test --test graphics

mod common;

use common::*;
use joedit::areas::graphics;
use joedit::core::shared::probe;
use std::fs;

// A page with a box that slides right by 100px per second (CSS animation) and a canvas
// that is drawn from window.joedit (time, data and audio).
const PAGE: &str = r##"<!doctype html><html><body style="margin:0;background:#000">
<div id="box" style="position:absolute;top:0;left:0;width:40px;height:40px;background:#fff;animation:go 2s linear forwards"></div>
<canvas id="c" width="160" height="40" style="position:absolute;top:50px;left:0"></canvas>
<style>@keyframes go{from{transform:translateX(0)}to{transform:translateX(200px)}}</style>
<script>
  window.joedit.render = () => {
    const c = document.getElementById("c").getContext("2d");
    const data = window.joedit.data || {};
    const fast = (window.joedit.audio || {}).bpm > 100;
    c.fillStyle = data.color || (fast ? "#0f0" : "#f00");
    c.fillRect(0, 0, 160, 40);
  };
</script></body></html>"##;

// The page, written once, whichever tests ask for it.
fn page() -> String {
    static WRITTEN: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        fs::write(file("page.html"), PAGE).unwrap();
        file("page.html")
    });
    WRITTEN.clone()
}

// Width and height of a video, and its length.
fn video_info(path: &str) -> (u32, u32, f64, bool) {
    let probed = probe(path).unwrap();
    let picture = probed.video().unwrap();
    (picture.width, picture.height, probed.duration(), probed.audio().is_some())
}

#[test]
fn still_is_frozen_in_time_same_time_same_picture() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    let page = page();
    let size = ["--width", "320", "--height", "120"];
    ok(&[&["graphics", "still", &page, &file("t0.png"), "--time", "0"], &size[..]].concat());
    ok(&[&["graphics", "still", &page, &file("t1.png"), "--time", "1"], &size[..]].concat());
    ok(&[&["graphics", "still", &page, &file("t1-again.png"), "--time", "1"], &size[..]].concat());
    // At 1 second the box has moved 100px.
    assert_eq!(pixel(&file("t0.png"), 20, 20), "srgb(255,255,255)");
    assert_eq!(pixel(&file("t1.png"), 20, 20), "srgb(0,0,0)");
    assert_eq!(pixel(&file("t1.png"), 120, 20), "srgb(255,255,255)");
    assert_eq!(region_diff(&file("t1.png"), &file("t1-again.png"), "320x120+0+0"), 0.0);
}

#[test]
fn render_makes_a_video_with_the_right_length_and_frames() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    let result = ok_json(&["graphics", "render", &page(), &file("page.mp4"), "--duration", "1", "--fps", "10", "--width", "320", "--height", "120"]);
    assert_eq!(result["frames"], 10);
    let (width, _, duration, _) = video_info(&file("page.mp4"));
    assert_eq!(width, 320);
    near(duration, 1.0, 0.15);
}

#[test]
fn render_passes_data_to_the_page() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    fs::write(file("data.json"), r##"{"color":"#00f"}"##).unwrap();
    ok(&["graphics", "still", &page(), &file("data.png"), "--time", "0", "--width", "320", "--height", "120", "--data", &file("data.json")]);
    assert_eq!(pixel(&file("data.png"), 80, 70), "srgb(0,0,255)");
}

#[test]
fn render_passes_audio_to_the_page() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    setup();
    // The click track is 120 BPM, so the page draws green, and the sound is in the video.
    ok(&["graphics", "render", &page(), &file("beat.mp4"), "--duration", "1", "--fps", "10", "--width", "320", "--height", "120", "--audio", &file("click120.wav")]);
    assert!(video_info(&file("beat.mp4")).3);
    frame_at(&file("beat.mp4"), 0.5, &file("beat.png"));
    let color = rgba(&file("beat.png"), Some("1x1+80+70"));
    assert!(color[1] > 200 && color[0] < 50, "canvas not green: {color:?}");
}

#[test]
fn title_lower_third_see_through_and_counter_templates() {
    let size = ["--width", "640", "--height", "360"];
    ok(&[&["graphics", "title", &file("title.png"), "--text", "Hello joEdit", "--subtitle", "test"], &size[..]].concat());
    let picture = ok_json(&["picture", "info", &file("title.png")]);
    assert_eq!((picture["width"].clone(), picture["height"].clone(), picture["format"].clone()), (640.into(), 360.into(), "PNG".into()));
    ok(&[&["graphics", "lower-third", &file("lt.mov"), "--text", "Ada Lovelace", "--subtitle", "Engineer", "--duration", "1"], &size[..]].concat());
    let stream = &probe(&file("lt.mov")).unwrap().streams[0];
    assert!(stream.pix_fmt.as_deref().unwrap_or("").contains('a'), "no alpha: {:?}", stream.pix_fmt);
    ok(&[&["graphics", "counter", &file("counter.mp4"), "--to", "100", "--duration", "1"], &size[..]].concat());
    near(video_info(&file("counter.mp4")).2, 1.0, 0.15);
    assert_eq!(cli(&["graphics", "title", &file("x.png")]).code, 1);
}

#[test]
fn canvas_runs_the_agents_draw_code_for_each_frame() {
    // A box that moves 100 px per second and is colored from --data.
    fs::write(
        file("draw.mjs"),
        r##"export default function draw(ctx, t, info) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, info.width, info.height);
      ctx.fillStyle = info.data.color;
      ctx.fillRect(t * 100, 0, 40, 40);
    }"##,
    )
    .unwrap();
    fs::write(file("box.json"), r##"{"color":"#ff0000"}"##).unwrap();
    let size = ["--width", "320", "--height", "120", "--data", &file("box.json")];
    ok(&[&["graphics", "canvas", &file("draw.mjs"), &file("box0.png"), "--time", "0"], &size[..]].concat());
    ok(&[&["graphics", "canvas", &file("draw.mjs"), &file("box1.png"), "--time", "1"], &size[..]].concat());
    assert_eq!(pixel(&file("box0.png"), 20, 20), "srgb(255,0,0)");
    assert_eq!(pixel(&file("box1.png"), 20, 20), "srgb(255,255,255)");
    assert_eq!(pixel(&file("box1.png"), 120, 20), "srgb(255,0,0)");
    let result = ok_json(&[&["graphics", "canvas", &file("draw.mjs"), &file("box.mp4"), "--duration", "1", "--fps", "10"], &size[..]].concat());
    assert_eq!(result["frames"], 10);
    // A draw file with a mistake gives a clear error with its line.
    fs::write(file("bad.mjs"), "export default function draw(ctx) {\n  ctx.nope();\n}").unwrap();
    let stderr = cli(&["graphics", "canvas", &file("bad.mjs"), &file("bad-canvas.png"), "--time", "0"]).stderr;
    assert!(regex::Regex::new(r"nope.*bad\.mjs line 2").unwrap().is_match(&stderr), "{stderr}");
}

// Beyond the TypeScript tests: the Canvas 2D API that draw modules rely on, in QuickJS over Skia.
#[test]
fn canvas_draws_with_the_usual_canvas_2d_api() {
    fs::write(
        file("api.mjs"),
        r##"import { half } from "./api-helper.mjs";
export default async function draw(ctx, t, info) {
  // Transforms, save/restore, paths and arcs.
  ctx.save();
  ctx.translate(50, 50);
  ctx.fillStyle = "rgb(0, 0, 255)";
  ctx.beginPath();
  ctx.arc(0, 0, 30, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  // A gradient from red to red (so the pixel is exact), a Path2D and globalAlpha.
  const gradient = ctx.createLinearGradient(100, 0, 200, 0);
  gradient.addColorStop(0, "#ff0000");
  gradient.addColorStop(1, "#ff0000");
  ctx.fillStyle = gradient;
  ctx.fill(new Path2D("M100 0 H200 V100 H100 Z"));
  ctx.globalAlpha = half(1);
  ctx.fillStyle = "#00ff00";
  ctx.fillRect(200, 0, 100, 100);
  ctx.globalAlpha = 1;
  // Reading pixels back, clipping and text measuring.
  const pixel = ctx.getImageData(50, 50, 1, 1).data;
  if (pixel[2] !== 255 || pixel[3] !== 255) throw new Error("getImageData read " + Array.from(pixel));
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 100, 50, 50);
  ctx.clip();
  ctx.fillStyle = "#ffff00";
  ctx.fillRect(0, 100, 300, 50);
  if (ctx.fillStyle !== "#ffff00") throw new Error("fillStyle does not read back");
  ctx.restore();
  ctx.font = "bold 40px Inter";
  if (!(ctx.measureText("Hello").width > 50)) throw new Error("measureText is too small");
  if (ctx.fillStyle !== "#00ff00" || ctx.lineWidth !== 1) throw new Error("restore did not bring the state back");
  // A picture loaded next to the module, drawn scaled.
  const image = await info.image("api.png");
  ctx.drawImage(image, 250, 100, 50, 50);
  info.text(ctx, "Hi", 0, 0, { size: 10, color: "#ffffff" });
}
"##,
    )
    .unwrap();
    fs::write(file("api-helper.mjs"), "export const half = (x) => x / 2;\n").unwrap();
    paint(&file("api.png"), 4, 4, |_, _| RED);
    ok(&["graphics", "canvas", &file("api.mjs"), &file("api-out.png"), "--width", "300", "--height", "150"]);
    let out = file("api-out.png");
    assert_eq!(pixel(&out, 50, 50), "srgb(0,0,255)"); // the circle, drawn around the translated origin
    assert_eq!(pixel(&out, 50, 5), "srgba(0,0,0,0)"); // outside it the canvas stays see-through
    assert_eq!(pixel(&out, 150, 50), "srgb(255,0,0)"); // gradient through a Path2D
    let half = rgba(&out, Some("1x1+250+50"));
    assert!(half[1] == 255 && (126..=129).contains(&half[3]), "half-transparent green: {half:?}");
    assert_eq!(pixel(&out, 25, 125), "srgb(255,255,0)"); // inside the clip
    assert_eq!(pixel(&out, 150, 125), "srgba(0,0,0,0)"); // outside the clip
    assert_eq!(pixel(&out, 275, 125), "srgb(255,0,0)"); // the picture
}

#[test]
fn canvas_says_when_a_module_does_not_export_a_drawing() {
    fs::write(file("nothing.mjs"), "export const x = 1;\n").unwrap();
    let run = cli(&["graphics", "canvas", &file("nothing.mjs"), &file("nothing.png")]);
    assert_eq!(run.code, 1);
    assert!(run.stderr.contains("must export its drawing"), "{}", run.stderr);
    // A syntax error points at its line too.
    fs::write(file("broken.mjs"), "export default function draw(ctx) {\n\n  ctx.fillRect(0, 0,, 1);\n}\n").unwrap();
    let run = cli(&["graphics", "canvas", &file("broken.mjs"), &file("broken.png")]);
    assert!(run.stderr.contains("broken.mjs line 3"), "{}", run.stderr);
}

#[test]
fn every_canvas_frame_starts_fresh_like_save_and_restore_around_it() {
    // Each frame moves and clips the canvas; the next frame must start with no transform and no clip,
    // and ctx.reset() must undo a transform made in the same frame.
    fs::write(
        file("fresh.mjs"),
        r#"export default function draw(ctx, t, info) {
  if (ctx.getTransform().e !== 0) throw new Error("transform leaked from the frame before: " + ctx.getTransform().e);
  ctx.fillStyle = "red";
  ctx.fillRect(20, 20, 4, 4);
  const p = ctx.getImageData(21, 21, 1, 1).data;
  if (p[0] !== 255 || p[3] !== 255) throw new Error("clip leaked from the frame before: " + Array.from(p));
  ctx.translate(5, 0);
  ctx.reset();
  if (ctx.getTransform().e !== 0) throw new Error("reset left a transform");
  ctx.translate(10, 0);
  ctx.beginPath();
  ctx.rect(0, 0, 5, 5);
  ctx.clip();
}"#,
    )
    .unwrap();
    let result = ok_json(&["graphics", "canvas", &file("fresh.mjs"), &file("fresh.mp4"), "--duration", "0.3", "--fps", "10", "--width", "40", "--height", "40"]);
    assert_eq!(result["frames"], 3);
}

#[test]
fn canvas_modules_can_use_napi_canvas_node_built_ins_and_file_imports() {
    paint(&file("napi-red.png"), 4, 4, |_, _| RED);
    fs::write(file("napi-blue.mjs"), "export const blue = \"#0000ff\";\n").unwrap();
    // A '#' in a name imported as a file: URL is %23 there, not the start of a fragment.
    fs::write(file("napi-green #1.mjs"), "export const green = \"#00ff00\";\n").unwrap();
    let font = lib().join("libs").join("fonts").join("BebasNeue.ttf").to_string_lossy().into_owned();
    fs::write(file("napi-font.json"), serde_json::json!({ "font": font }).to_string()).unwrap();
    let module = r#"import { createCanvas, loadImage, GlobalFonts } from "@napi-rs/canvas";
import { readFileSync, existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { blue } from "BLUE";
import { green } from "GREEN";
const here = path.dirname(fileURLToPath(import.meta.url));
export default async function draw(ctx, t, info) {
  if (!existsSync(path.join(here, "napi-red.png"))) throw new Error("import.meta.url, node:path and node:fs do not agree: " + here);
  const hashed = path.join(here, "napi-green #1.mjs");
  if (!pathToFileURL(hashed).href.endsWith("/napi-green%20%231.mjs") || fileURLToPath(pathToFileURL(hashed)) !== hashed) throw new Error("file: URL of " + hashed + ": " + pathToFileURL(hashed));
  // An offscreen canvas, drawn scaled onto the frame.
  const off = createCanvas(10, 10);
  const o = off.getContext("2d");
  o.fillStyle = blue;
  o.fillRect(0, 0, 10, 10);
  ctx.drawImage(off, 0, 0, 20, 20);
  // Pictures from a URL next to the module, and from bytes.
  ctx.drawImage(await loadImage(new URL("./napi-red.png", import.meta.url)), 20, 0, 20, 20);
  const again = await loadImage(readFileSync(path.join(here, "napi-red.png")));
  if (again.width !== 4) throw new Error("a picture from bytes is " + again.width + " wide");
  ctx.fillStyle = green;
  ctx.fillRect(40, 0, 20, 20);
  // A font from a file, under a name of our own.
  if (!GlobalFonts.registerFromPath(info.data.font, "Brand Font")) throw new Error("the font was not registered");
  if (!GlobalFonts.has("Brand Font")) throw new Error("the font is not there");
  ctx.font = "40px 'Brand Font'";
  const brand = ctx.measureText("ABC").width;
  ctx.font = "40px 'Bebas Neue'";
  const bebas = ctx.measureText("ABC").width;
  ctx.font = "40px Inter";
  const inter = ctx.measureText("ABC").width;
  if (Math.abs(brand - bebas) > 0.5 || Math.abs(brand - inter) < 1) throw new Error(`font widths: brand ${brand}, bebas ${bebas}, inter ${inter}`);
  // toBuffer makes a PNG.
  if (off.toBuffer("image/png")[1] !== 0x50) throw new Error("toBuffer did not make a PNG");
}
"#
    .replace("BLUE", &file("napi-blue.mjs").replace('\\', "\\\\"))
    .replace("GREEN", &joedit::areas::sound::file_url(file("napi-green #1.mjs")).unwrap());
    fs::write(file("napi.mjs"), module).unwrap();
    ok(&["graphics", "canvas", &file("napi.mjs"), &file("napi.png"), "--width", "60", "--height", "20", "--data", &file("napi-font.json")]);
    let out = file("napi.png");
    assert_eq!(pixel(&out, 10, 10), "srgb(0,0,255)"); // the offscreen canvas, scaled
    assert_eq!(pixel(&out, 30, 10), "srgb(255,0,0)"); // the loaded picture
    assert_eq!(pixel(&out, 50, 10), "srgb(0,255,0)"); // the color from the file: URL import
    // Packages that are not there say what a module can import.
    fs::write(file("napi-missing.mjs"), "import sharp from \"sharp\";\nexport default function draw() {}\n").unwrap();
    let run = cli(&["graphics", "canvas", &file("napi-missing.mjs"), &file("napi-missing.png")]);
    assert!(run.code == 1 && run.stderr.contains("@napi-rs/canvas"), "{}", run.stderr);
}

#[test]
fn canvas_draws_svg_pictures() {
    fs::write(file("logo.svg"), r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="20" height="40" fill="#ff0000"/><circle cx="30" cy="20" r="8" fill="#0000ff"/></svg>"##).unwrap();
    fs::write(
        file("svg.mjs"),
        r##"import { loadImage } from "@napi-rs/canvas";
export default async function draw(ctx, t, info) {
  const logo = await info.image("logo.svg");
  if (logo.width !== 40 || logo.height !== 40) throw new Error(`the SVG is ${logo.width}x${logo.height}`);
  ctx.drawImage(logo, 0, 0);
  // An SVG in a data: URL, drawn twice as big.
  const inline = await loadImage('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10" fill="%2300ff00"/></svg>');
  ctx.drawImage(inline, 40, 0, 20, 20);
}"##,
    )
    .unwrap();
    ok(&["graphics", "canvas", &file("svg.mjs"), &file("svg.png"), "--width", "60", "--height", "40"]);
    let out = file("svg.png");
    assert_eq!(pixel(&out, 10, 20), "srgb(255,0,0)");
    assert_eq!(pixel(&out, 30, 20), "srgb(0,0,255)");
    assert_eq!(pixel(&out, 50, 10), "srgb(0,255,0)");
}

#[test]
fn a_pattern_moves_with_its_set_transform() {
    paint(&file("pattern-red.png"), 1, 1, |_, _| RED);
    fs::write(
        file("pattern.mjs"),
        r#"export default async function draw(ctx, t, info) {
  // A 1x1 red picture, not repeated, made 10 times bigger and moved 20 px down.
  const pattern = ctx.createPattern(await info.image("pattern-red.png"), "no-repeat");
  pattern.setTransform({ a: 10, b: 0, c: 0, d: 10, e: 0, f: 20 });
  ctx.fillStyle = pattern;
  ctx.fillRect(0, 0, 40, 40);
}"#,
    )
    .unwrap();
    ok(&["graphics", "canvas", &file("pattern.mjs"), &file("pattern.png"), "--width", "40", "--height", "40"]);
    let out = file("pattern.png");
    let inside = rgba(&out, Some("1x1+5+25"));
    assert!(inside[0] == 255 && inside[3] > 200, "inside the moved pattern: {inside:?}");
    assert_eq!(rgba(&out, Some("1x1+5+5"))[3], 0, "the pattern did not move down");
    assert_eq!(rgba(&out, Some("1x1+15+25"))[3], 0, "the pattern was not made bigger only 10 times");
}

#[test]
fn typography_settings_change_drawing_and_measuring() {
    fs::write(
        file("type.mjs"),
        r#"export default function draw(ctx, t, info) {
  const check = (ok, what) => { if (!ok) throw new Error(what); };
  ctx.font = "40px Inter";
  const base = ctx.measureText("a a").width;
  ctx.wordSpacing = "20px";
  check(Math.abs(ctx.measureText("a a").width - base - 20) < 0.5, "wordSpacing: " + (ctx.measureText("a a").width - base));
  ctx.wordSpacing = "0px";
  ctx.letterSpacing = "10px";
  check(Math.abs(ctx.measureText("a a").width - base - 30) < 0.5, "letterSpacing: " + (ctx.measureText("a a").width - base));
  ctx.letterSpacing = "0px";
  // Kerning pulls A and V together; without it they are further apart.
  const kerned = ctx.measureText("AVAVAV").width;
  ctx.fontKerning = "none";
  check(ctx.measureText("AVAVAV").width > kerned + 1, "fontKerning none did not widen AVAVAV");
  ctx.fontKerning = "normal";
  // Right to left: textAlign "start" is the right edge, so the text is left of x.
  ctx.direction = "rtl";
  check(ctx.measureText("MMM").actualBoundingBoxLeft > 20, "direction rtl with start did not put the text left of x");
  ctx.direction = "ltr";
  // The drawn text has the word spacing too: with 100 px between words, "I" lands at x 100 and up.
  ctx.fillStyle = "white";
  ctx.wordSpacing = "100px";
  ctx.textBaseline = "top";
  ctx.fillText("I I", 0, 0);
}"#,
    )
    .unwrap();
    ok(&["graphics", "canvas", &file("type.mjs"), &file("type.png"), "--width", "160", "--height", "50"]);
    let out = file("type.png");
    let ink_between = mean(&out, Some("80x40+20+5"));
    let ink_after = mean(&out, Some("40x40+110+5"));
    assert!(ink_between < 0.01 && ink_after > 0.02, "word spacing not drawn: between {ink_between}, after {ink_after}");
}

// ---------- v3: speed, text layout, layout options, captions, timeouts ----------

// The box (left, top, right, bottom) around the bright pixels of a picture (text on a dark background, or on
// a see-through one), or None when there are none.
fn ink_box(path: &str, width: u32) -> Option<(u32, u32, u32, u32)> {
    let pixels = rgba(path, None);
    let mut found: Option<(u32, u32, u32, u32)> = None;
    for (i, p) in pixels.chunks(4).enumerate() {
        if p[3] > 128 && p.iter().take(3).any(|c| *c > 100) {
            let (x, y) = (i as u32 % width, i as u32 / width);
            found = Some(found.map_or((x, y, x, y), |(l, t, r, b)| (l.min(x), t.min(y), r.max(x), b.max(y))));
        }
    }
    found
}

#[test]
fn shadows_are_fast_and_still_land_where_they_should() {
    // Twelve shadowed shapes and a shadowed title on a full HD frame: each used to blur the whole frame.
    fs::write(
        file("shadows.mjs"),
        r##"export default function draw(ctx, t, info) {
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, info.width, info.height);
  ctx.shadowColor = "rgba(0,0,0,1)"; ctx.shadowBlur = 20; ctx.shadowOffsetX = 40; ctx.shadowOffsetY = 40;
  ctx.fillStyle = "#ff0000";
  for (let i = 0; i < 12; i++) ctx.fillRect(100 + i * 140, 600, 80, 200);
  ctx.font = "bold 96px Inter"; ctx.fillText("Shadowed title", 100, 200);
  // A shadow with a filter goes through a layer: it must still reach outside the shape.
  ctx.filter = "blur(1px)"; ctx.fillStyle = "#0000ff"; ctx.fillRect(100, 300, 100, 100);
}"##,
    )
    .unwrap();
    let started = std::time::Instant::now();
    let result = ok_json(&["graphics", "canvas", &file("shadows.mjs"), &file("shadows.mp4"), "--duration", "1", "--fps", "10"]);
    assert_eq!(result["frames"], 10);
    assert!(started.elapsed().as_secs_f64() < 20.0, "10 shadowed full HD frames took {:?}", started.elapsed());
    ok(&["graphics", "canvas", &file("shadows.mjs"), &file("shadows.png")]);
    let out = file("shadows.png");
    assert_eq!(pixel(&out, 140, 700), "srgb(255,0,0)"); // the shape
    assert!(mean(&out, Some("10x10+195+815")) < 0.2, "no shadow 40 px down and right of the bar"); // its shadow
    assert!(mean(&out, Some("10x10+215+425")) < 0.3, "no shadow outside the filtered (layered) shape");
    assert!(mean(&out, Some("10x10+600+500")) > 0.95, "shadow where there should be none");
}

#[test]
fn titles_fit_the_frame_wrap_cjk_and_long_words_and_read_right_to_left() {
    // A long title, a long Japanese title and one word longer than a phone frame all stay inside the frame.
    let cases: [(&str, &[&str], u32); 3] = [
        (
            "fit-long.png",
            &[
                "--text",
                "The Quick Brown Fox Jumps Over The Lazy Dog While The Cat Watches From The Windowsill Quietly Tonight",
                "--subtitle",
                "A subtitle that is long enough to need two lines when it is set in the frame",
            ],
            1920,
        ),
        ("fit-cjk.png", &["--text", "新しいビデオへようこそ、今日は編集について話します"], 1920),
        ("fit-word.png", &["--text", "Supercalifragilisticexpialidocious", "--width", "1080", "--height", "1920"], 1080),
    ];
    for (name, args, width) in cases {
        ok(&[&["graphics", "title", &file(name)], args].concat());
        let (left, top, right, bottom) = ink_box(&file(name), width).expect("no text drawn");
        let height = if width == 1080 { 1920 } else { 1080 };
        assert!(left > 20 && right < width - 20 && top > 20 && bottom < height - 20, "{name}: text at {left},{top}..{right},{bottom}");
    }
    // The Japanese title breaks into lines (it used to be one line wider than the frame).
    let (_, top, _, bottom) = ink_box(&file("fit-cjk.png"), 1920).unwrap();
    assert!(bottom - top > 250, "the Japanese title is one line");
    // The still of a long title shows every word: the same as the title without animation.
    let long = "The Quick Brown Fox Jumps Over The Lazy Dog While The Cat Watches";
    ok(&["graphics", "title", &file("still-none.png"), "--text", long, "--animation", "none"]);
    ok(&["graphics", "title", &file("still-rise.png"), "--text", long]);
    assert!(region_diff(&file("still-none.png"), &file("still-rise.png"), "1920x1080+0+0") < 0.01, "the still misses words");
    // Arabic reads right to left: the first word comes in first, at the right end of the title. Measured against the
    // whole title, as each system's Arabic font is its own width (one line on macOS, two with Linux's DejaVu Sans).
    assert!(joedit::areas::graphics::right_to_left("مرحبا بكم") && !joedit::areas::graphics::right_to_left("Hello مرحبا"));
    ok(&["graphics", "title", &file("rtl.mp4"), "--text", "مرحبا بكم في العرض الجديد", "--width", "640", "--height", "360", "--duration", "3"]);
    frame_at(&file("rtl.mp4"), 0.05, &file("rtl-early.png")); // the second word starts at 0.07 s
    frame_at(&file("rtl.mp4"), 2.0, &file("rtl-full.png"));
    let (left, _, right, _) = ink_box(&file("rtl-early.png"), 640).expect("no word in yet");
    let (full_left, _, full_right, _) = ink_box(&file("rtl-full.png"), 640).expect("no title");
    let middle = (full_left + full_right) / 2;
    assert!(left > middle && right + 10 >= full_right, "the first Arabic word is at {left}..{right}, not at the right of the title {full_left}..{full_right}");
}

#[test]
fn templates_scale_for_phones_and_take_layout_options() {
    // On a phone frame the title is as big as on a 1920x1080 frame (it used to be half the size).
    ok(&["graphics", "title", &file("wide.png"), "--text", "Summer"]);
    ok(&["graphics", "title", &file("phone.png"), "--text", "Summer", "--width", "1080", "--height", "1920"]);
    let height = |name: &str, width: u32| ink_box(&file(name), width).map(|(_, t, _, b)| b - t).unwrap();
    let (wide, phone) = (height("wide.png", 1920), height("phone.png", 1080));
    assert!(phone as f64 > wide as f64 * 0.9, "phone title {phone} px tall, wide {wide} px");
    // Align and position move it; size sets it.
    ok(&["graphics", "title", &file("left.png"), "--text", "Left aligned", "--align", "left", "--position", "top", "--size", "100"]);
    ok(&["graphics", "title", &file("left2.png"), "--text", "Left aligned", "--align", "left", "--position", "top", "--size", "200"]);
    let (left, top, right, _) = ink_box(&file("left.png"), 1920).unwrap();
    let (_, _, right2, _) = ink_box(&file("left2.png"), 1920).unwrap();
    assert!(left < 300 && top < 300, "left/top title at {left},{top}");
    assert!(f64::from(right2 - left) > f64::from(right - left) * 1.7, "--size 200 is not twice --size 100: {} and {}", right2 - left, right - left);
    let wrong = cli(&["graphics", "title", &file("x.png"), "--text", "x", "--animation", "spin"]);
    assert!(wrong.code == 1 && wrong.stderr.contains("rise, fade, pop, slide, type, none"), "{}", wrong.stderr);
    // A size that does not fit is made smaller, and says so.
    let big = ok_json(&["graphics", "title", &file("big.png"), "--text", "Far too big", "--size", "900"]);
    assert!(big["warnings"][0].as_str().unwrap().contains("made smaller"), "{big}");
    // Every animation renders.
    for animation in ["rise", "fade", "pop", "slide", "type", "none"] {
        ok(&["graphics", "title", &file("anim.mp4"), "--text", "Two words", "--animation", animation, "--width", "320", "--height", "180", "--duration", "1"]);
    }
    // A lower third with a long name wraps inside the frame; a right-to-left name sits on the right.
    ok(&[
        "graphics",
        "lower-third",
        &file("lt-long.png"),
        "--text",
        "Maximilian Alexander von Habsburg-Lothringen the Third of Austria",
        "--subtitle",
        "Director of International Partnerships and Strategic Initiatives",
    ]);
    let (_, _, right, _) = ink_box(&file("lt-long.png"), 1920).unwrap();
    assert!(right < 1900, "the lower third runs off the frame ({right})");
    ok(&["graphics", "lower-third", &file("lt-rtl.png"), "--text", "داود الأحمد", "--subtitle", "مهندس"]);
    let (left, _, _, _) = ink_box(&file("lt-rtl.png"), 1920).unwrap();
    assert!(left > 960, "the Arabic lower third is not on the right ({left})");
    // An unknown brand font is named in a warning.
    fs::write(file("brand-font.json"), r#"{"fonts": {"heading": "Comic Sansz"}}"#).unwrap();
    let warned = ok_json(&["graphics", "title", &file("x.png"), "--text", "x", "--brand", &file("brand-font.json")]);
    assert!(warned["warnings"][0].as_str().unwrap().contains("Comic Sansz"), "{warned}");
}

#[test]
fn counters_land_on_the_exact_final_value() {
    for (args, shows) in [
        (vec!["--to", "99.95", "--suffix", "%"], "99.95%"),
        (vec!["--to", "1.25", "--prefix", "$"], "$1.25"),
        (vec!["--to", "0.005", "--suffix", " s"], "0.005 s"),
        (vec!["--to", "1234567"], "1,234,567"),
        (vec!["--to", "2", "--decimals", "1"], "2.0"),
    ] {
        let result = ok_json(&[&["graphics", "counter", &file("count.png")], &args[..]].concat());
        assert_eq!(result["shows"], shows, "{args:?}");
    }
}

#[test]
fn see_through_jpgs_are_refused_and_pictures_keep_their_exact_size() {
    let run = cli(&["graphics", "title", &file("t.jpg"), "--text", "x", "--transparent"]);
    assert!(run.code == 1 && run.stderr.contains("cannot be see-through"), "{}", run.stderr);
    let run = cli(&["graphics", "lower-third", &file("lt.jpg"), "--text", "x"]);
    assert!(run.code == 1 && run.stderr.contains(".jpg cannot be"), "{}", run.stderr);
    let made = ok_json(&["graphics", "title", &file("odd.png"), "--text", "Odd", "--width", "641", "--height", "361"]);
    assert_eq!((made["made"]["width"].clone(), made["made"]["height"].clone()), (641.into(), 361.into()));
}

#[test]
fn a_drawing_that_never_finishes_is_stopped_with_its_line() {
    fs::write(file("loop.mjs"), "export default function draw(ctx, t) {\n  if (t > 0.05) {\n    while (true) {}\n  }\n}\n").unwrap();
    let started = std::time::Instant::now();
    let run = cli(&["graphics", "canvas", &file("loop.mjs"), &file("loop.mp4"), "--duration", "1", "--fps", "10", "--timeout", "1"]);
    assert!(run.code == 1 && run.stderr.contains("did not finish within 1 s") && run.stderr.contains("loop.mjs line"), "{}", run.stderr);
    assert!(started.elapsed().as_secs_f64() < 15.0, "took {:?}", started.elapsed());
}

#[test]
fn surround_sound_keeps_its_treble() {
    // A 9 kHz tone in eight channels of noise: with the bits of a stereo sound it is lost.
    let (sound, output) = (file("surround.wav"), file("surround.mp4"));
    let channels: Vec<String> = (0..8).map(|c| format!("0.05*sin(2*PI*{}*t)+0.05*sin(2*PI*9000*t)+0.1*random({c})", 200 + 100 * c)).collect();
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("aevalsrc={}:s=48000:c=7.1:d=2", channels.join("|")), &sound]);
    let level = |path: &str| {
        let output = std::process::Command::new(joedit::core::shared::FFMPEG.as_str())
            .args(["-hide_banner", "-i", path, "-vn", "-af", "pan=mono|c0=c0,bandpass=f=9000:w=50:t=h,volumedetect", "-f", "null", "-"])
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&output.stderr).into_owned();
        regex::Regex::new(r"mean_volume: (\S+)").unwrap().captures(&said).unwrap()[1].parse::<f64>().unwrap()
    };
    fs::write(file("plain.mjs"), "export default function draw(ctx, t, info) { ctx.fillRect(0, 0, info.width, info.height); }").unwrap();
    let size = ["--duration", "2", "--fps", "10", "--width", "320", "--height", "120", "--audio", &sound];
    ok(&[&["graphics", "canvas", &file("plain.mjs"), &output][..], &size].concat());
    assert!((level(&output) - level(&sound)).abs() < 2.0, "canvas: {} against {}", level(&output), level(&sound));
    if has_chrome() {
        ok(&[&["graphics", "render", &page(), &output][..], &size].concat());
        assert!((level(&output) - level(&sound)).abs() < 2.0, "render: {} against {}", level(&output), level(&sound));
    }
}

#[test]
fn canvas_audio_takes_short_sounds_without_a_beat() {
    run_ffmpeg(&["-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=880:duration=1", &file("beep.wav")]);
    fs::write(
        file("beep.mjs"),
        r##"export default function draw(ctx, t, info) {
  if (info.audio.bpm !== null || info.audio.beats.length !== 0 || info.audio.levels.length === 0) throw new Error(JSON.stringify(info.audio).slice(0, 80));
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 10, 10);
}"##,
    )
    .unwrap();
    ok(&["graphics", "canvas", &file("beep.mjs"), &file("beep.mp4"), "--duration", "1", "--fps", "10", "--width", "64", "--height", "64", "--audio", &file("beep.wav")]);
    assert!(video_info(&file("beep.mp4")).3, "the sound is not in the video");
}

// A transcript: words 0.3 s apart, the last one claiming a long silence.
fn caption_words() -> String {
    let text = "so today we are going to talk about how to make a video look great. with simple tools and a little patience";
    let mut words: Vec<serde_json::Value> =
        text.split(' ').enumerate().map(|(i, w)| serde_json::json!({"word": w, "start": 0.3 + i as f64 * 0.3, "end": 0.55 + i as f64 * 0.3})).collect();
    let last = words.len() - 1;
    words[last]["end"] = serde_json::json!(30.0);
    let path = file("caption-words.json");
    fs::write(&path, serde_json::json!({ "words": words }).to_string()).unwrap();
    path
}

#[test]
fn captions_have_layout_options_style_aware_groups_and_never_linger() {
    let words = caption_words();
    // Subtitles (minimal) hold a whole phrase; the word-by-word styles hold a few words, fewer on a phone.
    let groups = |extra: &[&str]| ok_json(&[&["graphics", "captions", &words, &file("cap.png"), "--time", "1"], extra].concat())["groups"].as_u64().unwrap();
    let (minimal, pop, phone) = (groups(&["--style", "minimal"]), groups(&["--style", "pop"]), groups(&["--style", "pop", "--width", "1080", "--height", "1920"]));
    assert!(minimal < pop && pop <= phone, "groups: minimal {minimal}, pop {pop}, phone {phone}");
    // Layout options: a top caption in a box.
    ok(&["graphics", "captions", &words, &file("cap-top.png"), "--time", "1", "--position", "top", "--box", "rgba(0,0,255,1)", "--size", "60", "--highlight", "#00ff00"]);
    let (_, top, _, bottom) = ink_box(&file("cap-top.png"), 1920).unwrap();
    assert!(top < 300 && bottom < 400, "top caption at {top}..{bottom}");
    assert!(rgba(&file("cap-top.png"), None).chunks(4).any(|p| p == [0, 0, 255, 255]), "no box");
    // The last word does not stay on screen through the 30 s it claims.
    ok(&["graphics", "captions", &words, &file("cap-late.png"), "--time", "15"]);
    assert!(ink_box(&file("cap-late.png"), 1920).is_none(), "a caption is still up 8 s after the last word");
    // A video overlay with an entrance animation.
    let made = ok_json(&["graphics", "captions", &words, &file("cap.mov"), "--animation", "pop", "--width", "640", "--height", "360", "--duration", "4"]);
    assert!(made["groups"].as_u64().unwrap() > 1);
    let wrong = cli(&["graphics", "captions", &words, &file("cap.png"), "--animation", "spin"]);
    assert!(wrong.code == 1 && wrong.stderr.contains("none, fade, pop"), "{}", wrong.stderr);
}

#[test]
fn a_page_that_never_finishes_is_stopped_and_page_errors_are_reported() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    fs::write(file("hang.html"), "<!doctype html><body><script>window.joedit.render = (t) => { if (t > 0.5) while (true) {} };</script></body>").unwrap();
    let started = std::time::Instant::now();
    let run = cli(&["graphics", "still", &file("hang.html"), &file("hang.png"), "--time", "1", "--width", "64", "--height", "64", "--timeout", "2"]);
    assert!(run.code == 1 && run.stderr.contains("did not answer within 2 s"), "{}", run.stderr);
    assert!(started.elapsed().as_secs_f64() < 60.0, "took {:?}", started.elapsed());
    fs::write(file("bad.html"), "<!doctype html><body><script>console.error('oops here'); nope();</script></body>").unwrap();
    let result = ok_json(&["graphics", "still", &file("bad.html"), &file("bad.png"), "--time", "0", "--width", "64", "--height", "64"]);
    let warnings = result["warnings"].to_string();
    assert!(warnings.contains("oops here") && warnings.contains("nope"), "{result}");
}

// ---------- Final round: captions in Chinese and Japanese, caption groups, brand names and fonts ----------

// Caption words from (word, start, end).
fn timed(words: &[(&str, f64, f64)]) -> Vec<graphics::CaptionWord> {
    let list: Vec<serde_json::Value> = words.iter().map(|(word, start, end)| serde_json::json!({ "word": word, "start": start, "end": end })).collect();
    serde_json::from_value(serde_json::Value::Array(list)).unwrap()
}

fn texts(groups: &[Vec<graphics::CaptionWord>]) -> Vec<String> {
    groups.iter().map(|g| g.iter().map(|w| w.word.trim()).collect::<Vec<_>>().join(" ")).collect()
}

#[test]
fn captions_break_at_pauses_and_split_long_phrases_into_even_parts() {
    // A pause of 0.3 s ends a caption even with no punctuation.
    let paused = timed(&[("we", 0.0, 0.2), ("start", 0.25, 0.5), ("here", 0.55, 0.8), ("then", 1.1, 1.3), ("go", 1.35, 1.5)]);
    assert_eq!(texts(&graphics::caption_groups(&paused, 40)), ["we start here", "then go"]);
    // A phrase a little too long for one caption becomes two even halves, never a full caption and one word.
    let said = ["seven", "short", "words", "spoken", "without", "any", "break"];
    let words: Vec<(&str, f64, f64)> = said.iter().enumerate().map(|(i, w)| (*w, i as f64 * 0.3, i as f64 * 0.3 + 0.25)).collect();
    let groups = texts(&graphics::caption_groups(&timed(&words), 36));
    assert_eq!(groups.len(), 2, "{groups:?}");
    assert!(groups.iter().all(|g| g.split(' ').count() >= 3), "a word left alone: {groups:?}");
    // Japanese words have no spaces between them, so they count (and fit) without them.
    let japanese = timed(&[("今日", 0.0, 0.3), ("は", 0.35, 0.5), ("とても", 0.55, 0.9), ("いい", 0.95, 1.2), ("天気", 1.25, 1.5)]);
    assert_eq!(graphics::caption_groups(&japanese, 11).len(), 1);
    assert!(graphics::joined_words("今日", "は") && !graphics::joined_words("today", "は") && !graphics::joined_words("안녕", "하세요"));
}

#[test]
fn japanese_captions_have_no_spaces_between_words() {
    // Whisper gives Japanese as words ("今日 / は / とても …"); on screen they are one run of text, as wide as the
    // same sentence given as one word.
    let words = [("今日", 0.0, 0.3), ("は", 0.35, 0.5), ("とても", 0.55, 0.9), ("いい", 0.95, 1.2), ("天気", 1.25, 1.5), ("です", 1.55, 1.8), ("ね。", 1.85, 2.1)];
    let list: Vec<serde_json::Value> = words.iter().map(|(word, start, end)| serde_json::json!({ "word": word, "start": start, "end": end })).collect();
    fs::write(file("ja-words.json"), serde_json::json!({ "words": list }).to_string()).unwrap();
    fs::write(file("ja-one.json"), serde_json::json!({ "words": [{ "word": "今日はとてもいい天気ですね。", "start": 0.0, "end": 2.1 }] }).to_string()).unwrap();
    for name in ["ja-words", "ja-one"] {
        ok(&["graphics", "captions", &file(&format!("{name}.json")), &file(&format!("{name}.png")), "--time", "1.0", "--style", "minimal", "--width", "960", "--height", "540"]);
    }
    let (left, _, right, _) = ink_box(&file("ja-words.png"), 960).unwrap();
    let (one_left, _, one_right, _) = ink_box(&file("ja-one.png"), 960).unwrap();
    assert!((right - left).abs_diff(one_right - one_left) <= 6, "words {} px wide, one run {} px", right - left, one_right - one_left);
}

#[test]
fn canvas_text_takes_brand_font_and_color_names() {
    // info.text with font "heading" and color "primary" draws in the brand's heading font and primary color.
    fs::write(file("brand-text.json"), r##"{"colors": {"primary": "#FF0000"}, "fonts": {"heading": "Playfair Display"}}"##).unwrap();
    for (name, style) in [("named", r#"{ size: 60, font: "heading", color: "primary" }"#), ("direct", r##"{ size: 60, font: "Playfair Display", color: "#FF0000" }"##)] {
        let code = format!("export default function draw(ctx, t, info) {{ ctx.fillStyle = \"#fff\"; ctx.fillRect(0, 0, info.width, info.height); info.text(ctx, \"Quality\", 10, 10, {style}); }}");
        fs::write(file(&format!("brand-{name}.mjs")), code).unwrap();
        let (module, picture) = (file(&format!("brand-{name}.mjs")), file(&format!("brand-{name}.png")));
        ok(&["graphics", "canvas", &module, &picture, "--time", "0", "--width", "320", "--height", "100", "--brand", &file("brand-text.json")]);
    }
    assert!(region_diff(&file("brand-named.png"), &file("brand-direct.png"), "320x100+0+0") < 0.001);
    assert!(rgba(&file("brand-named.png"), None).chunks(4).any(|p| p[0] > 240 && p[1] < 30 && p[2] < 30), "not in the brand's red");
}

#[test]
fn templates_take_a_font_warn_when_much_smaller_and_check_the_brand() {
    let size = ["--width", "640", "--height", "360"];
    ok(&[&["graphics", "title", &file("font-bebas.png"), "--text", "Hello", "--font", "Bebas Neue"], &size[..]].concat());
    ok(&[&["graphics", "title", &file("font-play.png"), "--text", "Hello", "--font", "Playfair Display"], &size[..]].concat());
    assert!(region_diff(&file("font-bebas.png"), &file("font-play.png"), "640x360+0+0") > 0.002, "--font changed nothing");
    let long = "A very long title that cannot fit on one single line of this frame at any readable size";
    let small = ok_json(&[&["graphics", "title", &file("one-line.png"), "--text", long, "--max-lines", "1"], &size[..]].concat());
    assert!(small["warnings"].to_string().contains("much smaller"), "{small}");
    fs::write(file("bad-brand.json"), r##"{"colors": {"primary": "#GGGGGG"}}"##).unwrap();
    let bad = cli(&[&["graphics", "title", &file("x.png"), "--text", "Hi", "--brand", &file("bad-brand.json")], &size[..]].concat());
    assert!(bad.code == 1 && bad.stderr.contains("colors.primary"), "{}", bad.stderr);
    fs::write(file("typo-brand.json"), r##"{"colours": {"primary": "#FF0000"}}"##).unwrap();
    let typo = ok_json(&[&["graphics", "title", &file("x.png"), "--text", "Hi", "--brand", &file("typo-brand.json")], &size[..]].concat());
    assert!(typo["warnings"].to_string().contains("colors"), "{typo}");
}

#[test]
fn a_page_font_used_only_on_a_canvas_is_ready_on_the_first_frame() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    // Inter is used only by the canvas (no text on the page uses it): frame 0 is drawn in Inter, the same as on a
    // page whose text uses Inter too (off screen), not in a fallback font.
    let page = r##"<!doctype html><body style="margin:0;background:#fff"><canvas id="c" width="400" height="100"></canvas>EXTRA<script>
        window.joedit.render = () => { const ctx = document.getElementById("c").getContext("2d"); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 400, 100);
          ctx.fillStyle = "#000"; ctx.font = "bold 56px Inter"; ctx.fillText("Quality", 10, 70); };</script></body>"##;
    fs::write(file("canvas-font.html"), page.replace("EXTRA", "")).unwrap();
    fs::write(file("dom-font.html"), page.replace("EXTRA", r#"<div style="position:absolute;left:-999px;font:bold 56px Inter">Quality</div>"#)).unwrap();
    ok(&["graphics", "still", &file("canvas-font.html"), &file("font-canvas.png"), "--time", "0", "--width", "400", "--height", "100"]);
    ok(&["graphics", "still", &file("dom-font.html"), &file("font-dom.png"), "--time", "0", "--width", "400", "--height", "100"]);
    assert!(region_diff(&file("font-canvas.png"), &file("font-dom.png"), "400x100+0+0") < 0.001, "the first frame is not in Inter");
}

#[test]
fn a_page_with_timers_transitions_and_dates_runs_on_the_virtual_clock() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    // Three boxes: moved by a transition that a timer starts at 0.5 s, by a clock that ticks every 0.1 s, and by an SVG
    // animation. A fourth has the color of the seconds since the page began.
    fs::write(
        file("clock.html"),
        r##"<!doctype html><html><body style="margin:0;background:#000">
<style>div{position:absolute;left:0;width:20px;height:20px;background:#fff} #a{top:0;transition:transform 1s linear} #a.go{transform:translateX(200px)}</style>
<div id="a"></div><div id="b" style="top:30px"></div>
<svg width="320" height="20" style="position:absolute;top:60px;left:0"><rect width="20" height="20" fill="#fff"><animate attributeName="x" from="0" to="200" dur="2s" fill="freeze"/></rect></svg>
<div id="d" style="top:90px"></div>
<script>
  const began = Date.now();
  setTimeout(() => a.classList.add("go"), 500);
  let ticks = 0; setInterval(() => { b.style.left = ++ticks * 10 + "px"; }, 100);
  window.joedit.render = () => { d.style.left = (Date.now() - began) / 10 + "px"; };
</script></body></html>"##,
    )
    .unwrap();
    let size = ["--width", "320", "--height", "120"];
    ok(&[&["graphics", "still", &file("clock.html"), &file("clock.png"), "--time", "1"], &size[..]].concat());
    ok(&[&["graphics", "render", &file("clock.html"), &file("clock.mp4"), "--duration", "1.5", "--fps", "10"], &size[..]].concat());
    frame_at(&file("clock.mp4"), 0.95, &file("clock-frame.png"));
    for picture in ["clock.png", "clock-frame.png"] {
        for (y, what) in [(10, "the transition"), (40, "the interval"), (70, "the SVG animation"), (100, "the date")] {
            // Each box is at 100 px after one second (the last tick may be the one before).
            assert!(mean(&file(picture), Some(&format!("6x6+107+{}", y - 3))) > 0.9, "{picture}: {what} is not at 100 px");
            assert!(mean(&file(picture), Some(&format!("20x6+60+{}", y - 3))) < 0.1, "{picture}: {what} is behind");
        }
    }
}

#[test]
fn a_page_that_stands_still_and_moves_again_keeps_every_frame() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    fs::write(
        file("pause.html"),
        r##"<!doctype html><html><body style="margin:0;background:#000"><script>
window.joedit.render = (t) => { document.body.style.background = t < 1 ? "#f00" : "#00f"; };
</script></body></html>"##,
    )
    .unwrap();
    let result = ok_json(&["graphics", "render", &file("pause.html"), &file("pause.mp4"), "--duration", "2", "--fps", "10", "--width", "160", "--height", "90"]);
    assert_eq!(result["frames"], 20);
    for (time, red) in [(0.05, true), (0.85, true), (1.05, false), (1.85, false)] {
        frame_at(&file("pause.mp4"), time, &file("pause.png"));
        let color = rgba(&file("pause.png"), Some("1x1+80+45"));
        assert_eq!(color[0] > 200 && color[2] < 60, red, "at {time} s: {color:?}");
    }
}

// How far down the brightness of a picture lies on average, in pixels.
fn middle_line(path: &str, width: usize) -> f64 {
    let (mut sum, mut weight) = (0.0, 0.0);
    for (i, pixel) in rgba(path, None).chunks(4).enumerate() {
        let light = f64::from(pixel[0].saturating_sub(20));
        sum += light * (i / width) as f64;
        weight += light;
    }
    sum / weight
}

#[test]
fn text_moves_by_less_than_a_pixel() {
    // Text that sinks a quarter of a pixel each frame does so in every frame, not a whole pixel every fourth.
    fs::write(
        file("glide.mjs"),
        r##"export default function draw(ctx, t, info) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, info.width, info.height);
  ctx.fillStyle = "#fff"; ctx.font = "bold 48px Inter"; ctx.fillText("Glide", 40, 80 + t);
  info.text(ctx, "Glide", 40, 100 + t, { size: 48 });
}"##,
    )
    .unwrap();
    let mut before = None;
    for quarter in 0..5 {
        let out = file("glide.png");
        ok(&["graphics", "canvas", &file("glide.mjs"), &out, "--time", &format!("{}", f64::from(quarter) * 0.25), "--width", "320", "--height", "200"]);
        let now = middle_line(&out, 320);
        if let Some(before) = before {
            near(now - before, 0.25, 0.08);
        }
        before = Some(now);
    }
}

#[test]
fn see_through_edges_have_no_dark_rim() {
    // White text with no shadow, see-through, over white: nothing may show.
    fs::write(file("rim.mjs"), r##"export default function draw(ctx, t, info) { ctx.fillStyle = "#fff"; ctx.font = "bold 90px Inter"; ctx.fillText("Edges", 20, 120); }"##).unwrap();
    for name in ["rim.webm", "rim.mov"] {
        ok(&["graphics", "canvas", &file("rim.mjs"), &file(name), "--duration", "0.2", "--fps", "10", "--width", "320", "--height", "180", "--transparent"]);
        let decoder: &[&str] = if name.ends_with("webm") { &["-c:v", "libvpx-vp9"] } else { &[] };
        let input = file(name);
        let over = [&["-f", "lavfi", "-i", "color=white:s=320x180:r=10:d=0.2"], decoder, &["-i", &input, "-filter_complex", "[0][1]overlay=format=rgb", "-frames:v", "1"]].concat();
        run_ffmpeg(&[&over[..], &[&file("rim.png")]].concat());
        let darkest = rgba(&file("rim.png"), None).chunks(4).map(|pixel| pixel[0]).min().unwrap();
        assert!(darkest > 235, "{name}: a rim of {darkest} on white");
    }
}

#[test]
fn a_captions_movie_holds_each_picture_once_and_plays_in_full() {
    let out = file("once.mov");
    ok(&["graphics", "captions", &caption_words(), &out, "--style", "bold", "--width", "640", "--height", "360", "--fps", "29.97", "--duration", "20"]);
    let probed = probe(&out).unwrap();
    let video = probed.video().unwrap();
    assert!(video.pix_fmt.as_deref().unwrap_or("").contains('a'), "not see-through: {:?}", video.pix_fmt);
    near(probed.duration(), 20.0, 0.05);
    // 20 s of pictures of about 10 KB each: 600 of them would be megabytes.
    assert!(fs::metadata(&out).unwrap().len() < 1_500_000, "{} bytes", fs::metadata(&out).unwrap().len());
    // A frame read by jumping to it is the caption's picture at that moment.
    ok(&["graphics", "captions", &caption_words(), &file("once.png"), "--style", "bold", "--width", "640", "--height", "360", "--time", "0.5"]);
    // (Both as they look over black: clear pixels have no color of their own.)
    run_ffmpeg(&["-ss", "0.5", "-i", &out, "-frames:v", "1", "-vf", "format=rgba,premultiply=inplace=1", &file("once-frame.png")]);
    run_ffmpeg(&["-i", &file("once.png"), "-vf", "format=rgba,premultiply=inplace=1", &file("once-still.png")]);
    let difference = region_diff(&file("once-still.png"), &file("once-frame.png"), "640x360+0+0");
    assert!(difference < 0.002, "the frame differs by {difference}");
}

#[test]
fn right_to_left_captions_end_at_the_left() {
    // The full stop of an Arabic caption is at its left end, and the first word at its right.
    let words = file("rtl-words.json");
    fs::write(&words, r#"{"words": [{"word": "مرحبا", "start": 0, "end": 0.5}, {"word": "بكم", "start": 0.5, "end": 1}, {"word": "جميعا.", "start": 1, "end": 1.5}]}"#).unwrap();
    let colored = |time: &str, name: &str| {
        ok(&["graphics", "captions", &words, &file(name), "--style", "bold", "--highlight", "#FF0000", "--color", "#0000FF", "--time", time]);
        let pixels = rgba(&file(name), None);
        let red = pixels.chunks(4).enumerate().filter(|(_, p)| p[3] > 200 && p[0] > 200 && p[2] < 80).map(|(i, _)| i % 1920);
        let blue = pixels.chunks(4).enumerate().filter(|(_, p)| p[3] > 200 && p[2] > 200 && p[0] < 80).map(|(i, _)| i % 1920);
        (red.clone().min().unwrap(), red.max().unwrap(), blue.clone().min().unwrap(), blue.max().unwrap())
    };
    let (first, _, _, others) = colored("0.3", "rtl-first.png");
    assert!(first > others, "the first word is not at the right");
    let (_, last, others, _) = colored("1.3", "rtl-last.png");
    assert!(last < others, "the last word is not at the left");
}

#[test]
fn outlined_letters_show_no_inner_parts_and_gradients_stay_on_the_canvas() {
    // The t of Inter is made of overlapping parts: its outline must not show where they meet. A gradient from
    // 100 to 300 px is half way at 200 px, wherever the text starts.
    fs::write(
        file("ink.mjs"),
        r##"export default function draw(ctx, t, info) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, info.width, info.height);
  ctx.font = "900 200px Inter"; ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.strokeText("t", 100, 180);
  const g = ctx.createLinearGradient(100, 0, 300, 0); g.addColorStop(0, "#000"); g.addColorStop(1, "#f00");
  ctx.fillStyle = g; ctx.font = "900 100px Inter"; ctx.fillText("\u2588\u2588\u2588", 100, 330);
}"##,
    )
    .unwrap();
    ok(&["graphics", "canvas", &file("ink.mjs"), &file("ink.png"), "--width", "400", "--height", "400"]);
    // Along the middle of the t's crossbar: only its left and right ends are drawn, not the stem crossing it.
    let bar = rgba(&file("ink.png"), Some("120x1+95+82"));
    let lines = bar.chunks(4).map(|p| p[0] > 100).collect::<Vec<_>>().windows(2).filter(|pair| !pair[0] && pair[1]).count();
    assert_eq!(lines, 2, "lines across the crossbar of the t");
    near(f64::from(rgba(&file("ink.png"), Some("1x1+200+300"))[0]), 128.0, 6.0);
}

// Every frame of a video, as RGB bytes.
fn frames(video: &str) -> Vec<Vec<u8>> {
    let (width, height, ..) = video_info(video);
    let raw = format!("{video}.rgb");
    run_ffmpeg(&["-y", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", &raw]);
    fs::read(raw).unwrap().chunks((width * height * 3) as usize).map(<[u8]>::to_vec).collect()
}

// Render a page (its body, 320x180, black, no margin) and answer its frames.
fn rendered(name: &str, body: &str, options: &[&str]) -> Vec<Vec<u8>> {
    let (page, video) = (file(&format!("{name}.html")), file(&format!("{name}.mkv")));
    fs::write(&page, format!(r##"<!doctype html><html><body style="margin:0;background:#000">{body}</body></html>"##)).unwrap();
    ok(&[&["graphics", "render", &page, &video, "--width", "320", "--height", "180", "--timeout", "10"], options].concat());
    frames(&video)
}

// The color at a place of a 320 pixels wide frame.
fn color_at(frame: &[u8], x: usize, y: usize) -> [u8; 3] {
    let at = (y * 320 + x) * 3;
    [frame[at], frame[at + 1], frame[at + 2]]
}

// Where the first white pixel of a row is.
fn left_edge(frame: &[u8], y: usize) -> usize {
    (0..320).find(|x| color_at(frame, *x, y)[0] > 128).unwrap_or(320)
}

#[test]
fn a_resting_page_keeps_its_fine_colors_and_never_flashes() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    // Stripes of red and blue, two pixels wide, that turn around at 0.5 s. Nothing moves before and after (and there is
    // no joedit.render), so most frames are not photographed.
    let page = r##"<div id="a" style="height:180px;background:repeating-linear-gradient(90deg,#f00 0 2px,#00f 2px 4px)"></div>
<script>setTimeout(() => { a.style.background = "repeating-linear-gradient(90deg,#00f 0 2px,#f00 2px 4px)"; }, 490);</script>"##;
    let frames = rendered("stripes", page, &["--duration", "1", "--fps", "20"]);
    assert_eq!(frames.len(), 20);
    for (n, frame) in frames.iter().enumerate() {
        let (red, blue) = if n < 10 { (101, 103) } else { (103, 101) };
        let (red, blue) = (color_at(frame, red, 90), color_at(frame, blue, 90));
        assert!(red[0] > 240 && red[2] < 15, "frame {n}: red is {red:?}");
        assert!(blue[2] > 240 && blue[0] < 15, "frame {n}: blue is {blue:?}");
    }
}

#[test]
fn a_page_may_wait_for_timers_while_it_draws() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    // One started before the drawing, and a new interval in every frame.
    let before = r##"<script>const ready = new Promise((r) => setTimeout(r, 50)); joedit.render = async () => { await ready; document.body.style.background = "#fff"; }</script>"##;
    let within = r##"<script>joedit.render = async () => {
  let count = 0; await new Promise((r) => { const id = setInterval(() => { if (++count === 2) { clearInterval(id); r(); } }, 20); });
  document.body.style.background = "#fff"; }</script>"##;
    for (name, page) in [("wait-before", before), ("wait-within", within)] {
        for (n, frame) in rendered(name, page, &["--duration", "0.3", "--fps", "10"]).iter().enumerate() {
            assert!(color_at(frame, 100, 90)[0] > 240, "{name}: frame {n} was not drawn");
        }
    }
}

#[test]
fn intervals_never_slip_a_frame() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    let page = r##"<div id="a" style="position:absolute;width:20px;height:20px;background:#fff"></div>
<script>let n = 0; setInterval(() => { a.style.left = ++n * 5 + "px"; }, 1000 / 30);</script>"##;
    let places: Vec<usize> = rendered("interval", page, &["--duration", "1"]).iter().map(|frame| left_edge(frame, 10)).collect();
    assert_eq!(places, (0..30).map(|n| n * 5).collect::<Vec<_>>());
}

#[test]
fn an_animation_the_page_moves_itself_is_left_alone() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    // The first is paused and set to half the time; the second is only set. The third runs by itself.
    let page = r##"<style>div{width:20px;height:20px;background:#fff}</style><div id="a"></div><div id="b"></div><div id="c"></div><script>
  const slide = (box) => box.animate([{ transform: "translateX(0)" }, { transform: "translateX(100px)" }], { duration: 1000, fill: "both" });
  const [first, second] = [slide(a), slide(b)]; slide(c); first.pause();
  joedit.render = (t) => { first.currentTime = second.currentTime = t * 500; };
</script>"##;
    let frames = rendered("scrub", page, &["--duration", "1", "--fps", "10"]);
    for (y, place) in [(10, 40), (30, 40), (50, 80)] {
        near(left_edge(&frames[8], y) as f64, f64::from(place), 1.0);
    }
}

#[test]
fn a_video_in_a_page_shows_each_of_its_frames_once_also_when_it_loops() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    steps();
    let light: Vec<u8> = rendered("steps", r#"<video loop muted src="steps.webm"></video>"#, &["--duration", "2"]).iter().map(|frame| color_at(frame, 100, 90)[0]).collect();
    for (n, pair) in light.windows(2).enumerate().filter(|(n, _)| *n != 29) {
        let step = i32::from(pair[1]) - i32::from(pair[0]);
        assert!((4..=12).contains(&step), "frame {} is {step} lighter than the one before: {light:?}", n + 1);
    }
    assert!(light[30].abs_diff(light[0]) < 4, "the second time begins elsewhere: {light:?}");
}

#[test]
fn page_data_may_hold_any_text() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    fs::write(file("any.json"), r#"{"label": "FONTS and INFO, \"quoted\" </script>"}"#).unwrap();
    let page = r##"<script>if (joedit.data.label === 'FONTS and INFO, "quoted" <' + "/script>") document.body.style.background = "#fff";</script>"##;
    assert!(color_at(&rendered("any", page, &["--duration", "0.1", "--data", &file("any.json")])[0], 100, 90)[0] > 240);
}

#[test]
fn a_font_registered_again_is_used_from_then_on() {
    fs::write(file("Bebas.ttf"), fs::read(lib().join("libs/fonts/BebasNeue.ttf")).unwrap()).unwrap();
    // The same text before and after its font is registered under a name that was looked for already.
    fs::write(
        file("again.mjs"),
        r##"import { GlobalFonts } from "@napi-rs/canvas";
export default function draw(ctx, t, info) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, info.width, info.height);
  ctx.fillStyle = "#fff"; ctx.font = "48px AgainBrand";
  const text = (y) => { ctx.fillText("Hello WWW", 10, y + 45); info.text(ctx, "Hello WWW", 10, y + 60, { font: "AgainBrand", size: 48 }); };
  text(0);
  GlobalFonts.registerFromPath(info.data.font, "AgainBrand");
  text(150);
}"##,
    )
    .unwrap();
    fs::write(file("again.json"), serde_json::json!({ "font": file("Bebas.ttf") }).to_string()).unwrap();
    ok(&["graphics", "canvas", &file("again.mjs"), &file("again.png"), "--time", "0", "--width", "400", "--height", "300", "--data", &file("again.json")]);
    let width = |y: u32| ink_width(&file("again.png"), y);
    // (Bebas Neue is much narrower than Inter.)
    for y in [0, 60] {
        assert!(width(y + 150) < width(y) * 3 / 4, "{} px before, {} px after", width(y), width(y + 150));
    }
}

// How wide the light part of 60 rows of a 400 pixels wide picture is.
fn ink_width(path: &str, top: u32) -> usize {
    let light: Vec<usize> = rgba(path, Some(&format!("400x60+0+{top}"))).chunks(4).enumerate().filter(|(_, p)| p[0] > 128).map(|(i, _)| i % 400).collect();
    light.iter().max().unwrap() - light.iter().min().unwrap()
}

// Make a small captions movie of (word, start, end) and answer, for each frame, whether a caption is on screen.
fn caption_frames(name: &str, words: &[(&str, f64, f64)], options: &[&str]) -> Vec<bool> {
    let (list, out) = (file(&format!("{name}.json")), file(&format!("{name}.mov")));
    fs::write(&list, serde_json::to_string(&timed(words)).unwrap()).unwrap();
    ok(&[&["graphics", "captions", &list, &out, "--width", "320", "--height", "180", "--fps", "10"], options].concat());
    let raw = file(&format!("{name}.raw"));
    run_ffmpeg(&["-y", "-i", &out, "-vf", "alphaextract", "-f", "rawvideo", "-pix_fmt", "gray", &raw]);
    fs::read(raw).unwrap().chunks(320 * 180).map(|frame| frame.iter().any(|alpha| *alpha > 100)).collect()
}

#[test]
fn the_last_caption_leaves_and_words_may_come_in_any_order() {
    // Said until 1.2 s: gone at 1.6 s, though the film goes on to 1.8 s.
    let shown = caption_frames("leaves", &[("one", 0.0, 0.4), ("two", 0.4, 1.2)], &["--duration", "1.8"]);
    assert_eq!(shown, (0..18).map(|n| n < 16).collect::<Vec<_>>());
    let words = [("late.", 2.0, 2.3), ("one", 0.0, 0.4), ("two.", 0.4, 0.8)];
    let shown = caption_frames("order", &words, &["--duration", "3"]);
    assert_eq!(shown, (0..30).map(|n| n < 12 || (20..27).contains(&n)).collect::<Vec<_>>());
    assert_eq!(texts(&graphics::caption_groups(&timed(&words), 40)), ["one two.", "late."]);
}

#[test]
fn hours_of_captions_keep_their_length_and_equal_pictures_are_kept_once() {
    let out = file("hours.mov");
    fs::write(file("hours.json"), r#"[{"word": "end", "start": 17999, "end": 18000}]"#).unwrap();
    ok(&["graphics", "captions", &file("hours.json"), &out, "--width", "64", "--height", "36", "--fps", "240", "--duration", "18000"]);
    let probed = probe(&out).unwrap();
    near(probed.duration(), 18000.0, 0.01);
    fs::remove_file(&out).unwrap(); // (50 MB: the list of its 4 million frames)
    // Subtitles look the same whichever word is said: a caption of 20 words is one picture, not 20.
    let words: Vec<(&str, f64, f64)> = (0..20).map(|n| ("a", f64::from(n) * 0.1, f64::from(n) * 0.1 + 0.1)).collect();
    let size = |name: &str, words: &[(&str, f64, f64)]| {
        caption_frames(name, words, &["--duration", "2", "--style", "minimal"]);
        fs::metadata(file(&format!("{name}.mov"))).unwrap().len()
    };
    let text = ["a"; 20].join(" ");
    let (many, one) = (size("many-words", &words), size("one-word", &[(&text, 0.0, 2.0)]));
    assert!(many < one * 3 / 2, "{many} bytes for 20 words, {one} for one");
}

#[test]
fn a_very_long_word_fits_the_frame() {
    let words = file("long-word.json");
    fs::write(&words, r#"[{"word": "Donaudampfschifffahrtselektrizitätenhauptbetriebswerkbauunterbeamtengesellschaft", "start": 0, "end": 1}]"#).unwrap();
    for style in ["karaoke", "pop", "bold", "minimal"] {
        ok(&["graphics", "captions", &words, &file("long-word.png"), "--style", style, "--time", "0.5"]);
        let ink: Vec<usize> = rgba(&file("long-word.png"), None).chunks(4).enumerate().filter(|(_, p)| p[3] > 128).map(|(i, _)| i).collect();
        let (left, right) = (ink.iter().map(|i| i % 1920).min().unwrap(), ink.iter().map(|i| i % 1920).max().unwrap());
        assert!(left > 48 && right < 1872, "{style}: from {left} to {right} of 1920");
        let height = ink.last().unwrap() / 1920 - ink[0] / 1920;
        assert!(height < 68, "{style}: {height} pixels tall: more than one line");
    }
}

// Boxes that move 200 px in a second, and what the page does to each at 0.3 s (and at 0.6 s) while they move.
#[test]
fn an_animation_changed_while_it_plays_goes_on_from_there() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    let page = r##"<style>
  div { width: 10px; height: 10px; background: #fff } @keyframes go { to { transform: translateX(200px) } }
  .go { animation: go 1s linear both } .paused { animation-play-state: paused } .back { animation: go 1s linear both reverse }
</style><script>
  const box = (style) => { const div = document.createElement("div"); div.className = style; document.body.append(div); return div; };
  const move = () => box("").animate([{ transform: "none" }, { transform: "translateX(200px)" }], { duration: 1000, fill: "both" });
  const styled = () => box("go").getAnimations()[0];
  const at = { 0.3: [], 0.6: [] };
  for (const make of [move, styled]) {
    const [reversed, paused, twice, soon, set, finished, cancelled] = Array.from({ length: 7 }, make);
    at[0.3].push(() => { reversed.reverse(); paused.pause(); twice.playbackRate = 2; soon.updatePlaybackRate(2); set.currentTime = 800; finished.finish(); cancelled.cancel(); });
    at[0.6].push(() => paused.play());
  }
  const [held, turned, stopped] = [box("go"), box("go"), box("go")];
  at[0.3].push(() => { held.classList.add("paused"); turned.className = "back"; stopped.className = ""; });
  at[0.6].push(() => held.classList.remove("paused"));
  const begun = box("go");
  begun.onanimationstart = () => { begun.getAnimations()[0].playbackRate = 2; };
  joedit.render = (t) => { for (const change of at[t] ?? []) change(); };
</script>"##;
    let frames = rendered("changed", page, &["--duration", "1", "--fps", "10"]);
    let (reversed, paused) = ([0, 20, 40, 60, 40, 20, 0, 0, 0, 0], [0, 20, 40, 60, 60, 60, 60, 80, 100, 120]);
    let (twice, set) = ([0, 20, 40, 60, 100, 140, 180, 200, 200, 200], [0, 20, 40, 160, 180, 200, 200, 200, 200, 200]);
    let (finished, gone) = ([0, 20, 40, 200, 200, 200, 200, 200, 200, 200], [0, 20, 40, 0, 0, 0, 0, 0, 0, 0]);
    let at_once = [0, 40, 80, 120, 160, 200, 200, 200, 200, 200];
    let turned = [0, 20, 40, 140, 120, 100, 80, 60, 40, 20];
    let seven = [("reversed", reversed), ("paused and played", paused), ("twice as fast", twice), ("updated to twice as fast", twice), ("set to 0.8 s", set), ("finished", finished), ("cancelled", gone)];
    let by_class = [("paused by its class", paused), ("turned by its class", turned), ("stopped by its class", gone), ("twice as fast as it begins", at_once)];
    for (n, (what, places)) in seven.iter().chain(&seven).chain(&by_class).enumerate() {
        let found: Vec<usize> = frames.iter().map(|frame| left_edge(frame, n * 10 + 5)).collect();
        assert!(found.iter().zip(places).all(|(found, place)| found.abs_diff(*place) <= 1), "row {n}, {what}: at {found:?}, not {places:?}");
    }
}

#[test]
fn what_follows_the_end_of_an_animation_begins_there_in_a_still_too() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    fs::write(
        file("follows.html"),
        r##"<!doctype html><body style="margin:0;background:#000"><style>div { width: 20px; height: 20px; background: #fff } @keyframes go { to { transform: translateX(200px) } } #a { animation: go 0.5s linear both }</style>
<div id="a"></div><div id="b"></div><script>a.onanimationend = () => b.animate({ transform: ["none", "translateX(200px)"] }, { duration: 1000, fill: "both" });</script></body>"##,
    )
    .unwrap();
    ok(&["graphics", "still", &file("follows.html"), &file("follows.png"), "--time", "1", "--width", "320", "--height", "180"]);
    let picture: Vec<u8> = rgba(&file("follows.png"), None).chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    near(left_edge(&picture, 30) as f64, 100.0, 1.0);
}

// One second of 30 frames that get lighter and lighter, once for all tests.
fn steps() -> String {
    static STEPS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        run_ffmpeg(&["-y", "-f", "lavfi", "-i", "color=s=320x180:r=30:d=1,format=yuv420p,geq=lum='16+N*7':cb=128:cr=128", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "10", &file("steps.webm")]);
        file("steps.webm")
    });
    STEPS.clone()
}

// Which frame of steps() is on the page.
fn step(frame: &[u8]) -> i32 {
    (f64::from(color_at(frame, 100, 90)[0]) / (7.0 * 255.0 / 219.0)).round() as i32
}

#[test]
fn a_page_may_set_and_move_its_videos_while_it_draws() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    steps();
    let video = r#"<video id="v" muted></video>"#;
    let pages = [
        ("video-set", format!(r#"{video}<script>joedit.render = async (t) => {{ if (t === 0) {{ v.src = "steps.webm"; await new Promise((r) => v.onloadeddata = r); }} }}</script>"#), [0, 3, 6, 9]),
        ("video-set-only", format!(r#"{video}<script>joedit.render = (t) => {{ if (t === 0) v.src = "steps.webm"; }}</script>"#), [0, 3, 6, 9]),
        ("video-moved", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = (t) => { v.currentTime = 0.91 - t; }</script>"#.to_string(), [27, 24, 21, 18]),
        ("video-held", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = async () => { v.currentTime = 0.51; await new Promise((r) => v.onseeked = r); }</script>"#.to_string(), [15; 4]),
        ("video-let-go", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = (t) => { if (t < 0.15) v.currentTime = 0.91 - t; }</script>"#.to_string(), [27, 24, 6, 9]),
        ("video-moved-once", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = (t) => { if (t === 0) v.currentTime = 0.61; }</script>"#.to_string(), [18, 3, 6, 9]),
        ("video-loaded-again", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = (t) => { if (t === 0.2) v.src = "steps.webm"; }</script>"#.to_string(), [0, 3, 6, 9]),
        ("video-taken-away", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = (t) => { if (t === 0.1) { v.removeAttribute("src"); v.load(); } if (t === 0.2) v.src = "steps.webm"; }</script>"#.to_string(), [0, 0, 6, 9]),
        ("video-played", r#"<video id="v" muted src="steps.webm"></video><script>joedit.render = () => { v.play(); }</script>"#.to_string(), [0, 3, 6, 9]),
        ("video-none", r#"<video></video><video src="nowhere.webm"></video>"#.to_string(), [-2; 4]),
    ];
    for (name, page, places) in pages {
        let found: Vec<i32> = rendered(name, &page, &["--duration", "0.4", "--fps", "10"]).iter().map(|frame| step(frame)).collect();
        if name == "video-none" {
            continue; // (there is nothing to see; it only has to end)
        }
        assert_eq!(found, places, "{name}");
    }
}

#[test]
fn stills_show_the_right_frame_of_a_video_on_a_busy_computer() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    steps();
    fs::write(file("busy.html"), r#"<!doctype html><body style="margin:0;background:#000"><video muted src="steps.webm"></video></body>"#).unwrap();
    let still = |n: usize| {
        let picture = file(&format!("busy-{n}.png"));
        ok(&["graphics", "still", &file("busy.html"), &picture, "--time", "0.5", "--width", "320", "--height", "180", "--timeout", "120"]); // (a busy Chrome can stand still for a while)
        step(&rgba(&picture, None).chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect::<Vec<u8>>())
    };
    let found: Vec<i32> = std::thread::scope(|threads| {
        let runs: Vec<_> = (0..4).map(|at| threads.spawn(move || (0..8).map(|n| still(at * 8 + n)).collect::<Vec<_>>())).collect();
        runs.into_iter().flat_map(|run| run.join().unwrap()).collect()
    });
    // On Windows Chrome now and then still gives the picture before (a known limit): 2 of 32 on GitHub's machines.
    let late = found.iter().filter(|step| **step == 0).count();
    let allowed = if cfg!(windows) { 8 } else { 0 };
    assert!(late <= allowed && found.iter().all(|step| [0, 15].contains(step)), "{late} stills are late: {found:?}");
}

#[test]
fn a_page_may_wait_almost_as_long_as_the_timeout() {
    if !has_chrome() {
        return skip("Chrome not found");
    }
    let within = r#"joedit.render = () => new Promise((r) => setTimeout(r, 1850));"#;
    let before = r#"const ready = new Promise((r) => setTimeout(r, 1850)); joedit.render = () => ready;"#;
    for (name, script) in [("nearly-within", within), ("nearly-before", before)] {
        let page = file(&format!("{name}.html"));
        fs::write(&page, format!("<!doctype html><body><script>{script}</script></body>")).unwrap();
        // (50 ms are left: on a very busy computer one try may miss them)
        let in_time = || cli(&["graphics", "still", &page, &file("nearly.png"), "--time", "0", "--width", "64", "--height", "64", "--timeout", "1.9"]).code == 0;
        assert!((0..4).any(|_| in_time()), "{name}");
    }
}

#[test]
#[cfg(unix)]
fn chrome_that_gets_stuck_at_the_start_is_started_again() {
    use std::os::unix::fs::PermissionsExt;
    let Ok(chrome) = graphics::find_chrome() else { return skip("Chrome not found") };
    // The first time, a Chrome that never starts and has started another program.
    let (stuck, once, sleeper) = (file("stuck-chrome"), file("stuck-once"), "76543.21");
    fs::write(&stuck, format!("#!/bin/sh\nif [ ! -e '{once}' ]; then touch '{once}'; sleep {sleeper}; exit 1; fi\nexec '{chrome}' \"$@\"\n")).unwrap();
    fs::set_permissions(&stuck, fs::Permissions::from_mode(0o755)).unwrap();
    let run = cli_with(&["graphics", "still", &page(), &file("stuck.png"), "--time", "0", "--width", "64", "--height", "64"], &[("JOEDIT_CHROME", &stuck)]);
    assert!(run.code == 0, "{}", run.stderr);
    assert!(processes_with(sleeper).is_empty(), "the first one is still running");
}

#[test]
fn a_caption_said_twice_is_kept_once() {
    let size = |name: &str, last: &str| {
        caption_frames(name, &[("Welcome", 0.0, 0.5), (last, 3.0, 3.5)], &["--duration", "4"]);
        fs::metadata(file(&format!("{name}.mov"))).unwrap().len()
    };
    let (same, other) = (size("said-twice", "Welcome"), size("said-once", "Farewell"));
    assert!(same * 5 < other * 4, "{same} bytes for one caption twice, {other} for two");
}
