exec(open('build2.py',encoding='utf-8').read().split("def poster(path):")[0])

def text(slide, x, y, w, h, lines, size, color=DARK, align=PP_ALIGN.LEFT, bold=False, anchor=MSO_ANCHOR.TOP, mark=None):
    tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for n, line in enumerate(lines):
        p = tf.paragraphs[0] if n == 0 else tf.add_paragraph(); p.alignment = align; p.space_after = Pt(size*.35)
        parts = []
        if mark:
            m, col = mark if not isinstance(mark, list) else mark[n]
            parts.append((m+"  ", col, True))
            pPr = p._p.get_or_add_pPr(); ind = int(Pt(size*1.2)); pPr.set("marL", str(ind)); pPr.set("indent", str(-ind))
        for k, t in enumerate(line.split("**")):
            if t: parts.append((t, NAVY if k % 2 else color, bold or k % 2 == 1))
        for t, col, bd in parts:
            r = p.add_run(); r.text = t; f = r.font; f.size = Pt(size); f.bold = bd; f.name = "Arial"; f.color.rgb = rgb(col)

DOT = ("●", BLUE)
ABS = ["**Problem:** AI can mark underground salt, but it does not say when it is wrong.",
       "**Solution:** SaltCheck marks salt, shows its doubt and lists what an expert should check first.",
       "**Data:** 4,000 seismic images (underground “ultrasound” pictures) with salt marked by experts.",
       "**Result:** salt score **0.79**; checking 20% of images found **51 of 95** bad answers."]
BG = ["**Seismic images** are made from sound waves and show underground rock layers.",
      "**Salt matters:** it distorts the picture below it and affects where and how to drill.",
      "**Today:** marking salt takes expert time. I saw geologists doing this by hand.",
      "**Gap:** on new data there is no answer key, so AI mistakes can go unnoticed."]
DATA = "TGS Salt data: **2,400** images to learn, **400** to tune, **600** to train the self-grader, **600** to test"
STEPS = [("1. Compare three models", "Basic U-Net, improved U-Net, Transformer (30 rounds each)"),
         ("2. Find the salt", "SegFormer Transformer: last 2 layers + output part trained"),
         ("3. Map the doubt", "Ask 20 times with small changes; check a mirrored copy"),
         ("4. Grade itself", "A small added network predicts the score of each answer"),
         ("5. Rank for the expert", "Lowest predicted score is checked first")]
RES1 = "**Score (IoU)** = overlap of AI salt and expert salt. 1 is perfect."
RES2 = "**Bad answer** = score below 0.5. Checking 20% means 120 of 600 images."
CON = [(OK, "**Transformer was best:** 0.79 vs 0.75"), (OK, "**Smarter review:** score 0.89 after fixing 20%, vs 0.83 at random (simulated)"),
       (NO, "**Limit:** on deeper images it guessed 0.88 but scored 0.72")]
FUT = ["Train the whole Transformer on more varied images", "Reduce overconfidence in new, deeper areas", "Test on 3D field surveys and build a web tool"]

def steps(s, x, y, w, h, gap, big, small):
    for n, (a, b) in enumerate(STEPS):
        top = y+n*(h+gap)
        box(s, x, top, w, h, GREEN if n == 4 else BLUE)
        text(s, x, top, w, h*.46, [a], big, WHITE, PP_ALIGN.CENTER, True, MSO_ANCHOR.BOTTOM)
        text(s, x, top+h*.46, w, h*.54, [b], small, WHITE, PP_ALIGN.CENTER)
        if n < 4: box(s, x+w/2-gap*.6, top+h+.01, gap*1.2, gap-.02, NAVY, shape=MSO_SHAPE.DOWN_ARROW)

def poster(path):
    p = Presentation(TPL); s = p.slides[0]
    for sh in list(walk(s.shapes)):
        if sh.has_text_frame and sh.text_frame.text.strip().startswith(("Insert", "[Insert")):
            sh._element.getparent().remove(sh._element)
    for part in [s, s.slide_layout, s.slide_layout.slide_master]:
        for el in part._element.iter():
            if el.tag.endswith("}srgbClr"):
                v = el.get("val"); r, g, b = (int(v[i:i+2], 16) for i in (0, 2, 4))
                if r > 140 and g < 80 and b < 100: el.set("val", NAVY)
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = rgb(PALE)
    text(s, 9, .25, 30, 3.2, [TITLE], 68, NAVY, PP_ALIGN.CENTER, True)
    text(s, 9, 3.5, 30, 2.2, [AUTHORS, f"{DEPT}, University of Houston"], 56, DARK, PP_ALIGN.CENTER, True)
    text(s, 39.5, .6, 8, 1.2, [TEAM], 72, GREEN, PP_ALIGN.RIGHT, True)
    text(s, .35, 7.2, 15.6, 13.2, ABS, 68, mark=DOT)
    text(s, .35, 21.75, 15.7, 11, BG, 55, mark=DOT)
    im = Image.open("art/p1.png"); im.crop((0, 0, 826, 823)).save("art/before.png"); im.crop((1700, 0, 2526, 823)).save("art/after.png")
    text(s, .5, 28.5, 6.4, 1, ["Seismic image"], 48, NAVY, PP_ALIGN.CENTER, True)
    text(s, 9.2, 28.5, 6.4, 1, ["Salt marked by AI"], 48, NAVY, PP_ALIGN.CENTER, True)
    pic(s, "before", .5, 29.55, 6.4, 6.2); pic(s, "after", 9.2, 29.55, 6.4, 6.2)
    box(s, 7.2, 32.1, 1.7, 1.1, GREEN, shape=MSO_SHAPE.RIGHT_ARROW)
    text(s, 16.9, 7.05, 15, 1.9, [DATA], 44, align=PP_ALIGN.CENTER)
    steps(s, 17.0, 9.0, 14.8, 2.75, .52, 58, 40)
    text(s, 16.8, 25.35, 15.2, 1.1, ["What a geologist sees"], 52, NAVY, PP_ALIGN.CENTER, True)
    examples(s, 17.7, 26.6, 13.4, 46)
    text(s, 16.8, 34.45, 15.2, 1.5, ["Bright lines = AI is unsure. Check there."], 48, align=PP_ALIGN.CENTER)
    text(s, 32.85, 6.95, 15, 1.6, [RES1], 42, align=PP_ALIGN.CENTER)
    pic(s, "m2", 33, 8.4, 14.6, 4.6)
    text(s, 32.85, 13.05, 15, 1.6, [RES2], 42, align=PP_ALIGN.CENTER)
    pic(s, "r2", 33, 14.6, 14.6, 4.65)
    checks(s, 32.75, 20.75, 15.25, 4.5, CON, 47)
    text(s, 32.85, 26.75, 15, 5, FUT, 56, mark=("➜", BLUE))
    text(s, 32.85, 33.4, 15, 2.4, [ACK], 34)
    p.save(path)

def deck(path):
    p = Presentation(); p.slide_width, p.slide_height = I(13.333), I(7.5)
    def fig(title, file, caption):
        s = new(title)
        im = Image.open(f"v1fig/{file}.png"); iw, ih = im.size; k = min(12.6/iw, 5.0/ih)
        s.shapes.add_picture(f"v1fig/{file}.png", I((13.333-iw*k)/2), I(1.45+(5.0-ih*k)/2), I(iw*k), I(ih*k))
        text(s, .5, 6.55, 12.3, .9, caption, 18, align=PP_ALIGN.CENTER)
    def big(title, file, rows, caption):
        s = new(title); im = Image.open(f"v1fig/{file}.png").convert("RGB")
        ys = [(233, 1060), (1088, 1912), (1940, 2765)] if file.startswith("09") else [(244, 1067), (1119, 1943), (1995, 2818), (2869, 3693)]
        cols = [(137, 963), (1008, 1834), (1877, 2703), (2748, 3573)]
        w = 8.6; h = w*823/3376
        for k, l in enumerate(LAB): text(s, 2.35+k*w/4, 1.45, w/4, .5, [l], 24, NAVY, PP_ALIGN.CENTER, True)
        for n, r in enumerate(rows):
            out = Image.new("RGB", (3376, 823), "white")
            for k, (x0, x1) in enumerate(cols): out.paste(im.crop((x0, ys[r][0], x1, ys[r][1])).resize((826, 823)), (k*850, 0))
            out.save(f"art/{file}_{r}.png"); pic(s, f"{file}_{r}", 2.35, 1.95+n*(h+.15), w, h)
        text(s, .4, 6.55, 12.5, .8, [caption], 21, align=PP_ALIGN.CENTER)
    def new(title):
        s = p.slides.add_slide(p.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(PALE)
        box(s, 0, 0, 13.333, 1.25, NAVY, shape=MSO_SHAPE.RECTANGLE); box(s, 0, 1.25, 13.333, .1, GREEN, shape=MSO_SHAPE.RECTANGLE)
        text(s, .4, .22, 10.4, 1, [title], 38, WHITE, bold=True)
        text(s, 10.6, .35, 2.5, .7, [TEAM], 28, WHITE, PP_ALIGN.RIGHT, True)
        return s
    s = new("SaltCheck")
    text(s, .8, 1.6, 11.7, 1.8, [TITLE.replace("SaltCheck: ", "")], 34, NAVY, PP_ALIGN.CENTER, True)
    text(s, .6, 3.3, 12.1, 1.2, [AUTHORS, f"{DEPT}, University of Houston"], 22, align=PP_ALIGN.CENTER)
    pic(s, "earth", 2.6, 4.5, 8.1, 2.9)
    s = new("Abstract"); text(s, .6, 1.8, 12.1, 5.4, ABS, 30, mark=DOT)
    s = new("Background: why I am doing this"); text(s, .5, 1.65, 7.4, 5.6, BG, 25, mark=DOT); pic(s, "earth", 8.1, 2.2, 4.9, 4)
    fig("The data: real seismic images", "02_data_examples", ["Top: seismic images from the TGS Salt dataset. Bottom: the same images with salt marked by experts."])
    fig("The data: salt amount and depth", "03_data_statistics", ["Left: many images have little or no salt. Right: depth of the images; the red line splits shallow and deep."])
    s = new("Methods: what I did"); text(s, .5, 1.45, 12.3, .5, [DATA], 18, align=PP_ALIGN.CENTER); steps(s, 2.2, 2.05, 8.9, .88, .2, 22, 17)
    s = new("Results 1: which model is best?"); pic(s, "m2", 1.6, 1.55, 10.1, 4.4)
    text(s, .6, 6.05, 12.1, 1.3, [RES1, "Tested on 600 images not used for training. **Transformer: 0.79**"], 22, align=PP_ALIGN.CENTER)
    fig("Results: how the models learned", "04_model_comparison", ["Left: score on tuning images after each training round. Right: final score on 600 test images."])
    s = new("Results 2: does it find its mistakes?"); pic(s, "r2", 1.6, 1.55, 10.1, 4.4)
    text(s, .6, 6.05, 12.1, 1.3, [RES2, "SaltCheck found **51 of 95** bad answers. Random checking: about 19."], 22, align=PP_ALIGN.CENTER)
    fig("Results: self-grading and review order", "05_self_grading_and_review", ["Left: predicted vs actual score, one dot per test image. Right: expert corrections are simulated.", "Dots in the bottom right are confident but wrong answers."])
    s = new("What a geologist sees"); examples(s, 2.35, 1.45, 8.6, 24)
    text(s, .6, 6.5, 12.1, .9, ["Yellow: expert’s salt. Green: AI’s salt. Bright lines: AI is unsure, so check there."], 21, align=PP_ALIGN.CENTER)
    big("More random test images", "07_examples_random", (0, 2), "Randomly chosen. Yellow: expert. Green/blue: AI. Bright: unsure.")
    big("Check first (1): lowest predicted scores", "08_examples_check_first", (0, 1), "Predicted about 0.00. Real scores: 0.00 and 0.04. Correctly flagged.")
    big("Check first (2): one false alarm", "08_examples_check_first", (2, 3), "Predicted 0.01. Real: 1.00 (top, false alarm) and 0.04 (bottom).")
    big("Failures: too confident", "09_examples_failures", (0, 2), "Predicted 1.00, real 0.00. Top: tiny salt corner missed. Bottom: large area missed.")
    s = new("Limit: what happens on deeper data?"); pic(s, "d2", 2.4, 1.55, 8.5, 4.1)
    text(s, .6, 5.8, 12.1, 1.6, ["I trained on shallow images only (shallow score 0.83).", "On deeper images it **scored 0.72 but guessed 0.88**. Experts must still check."], 24, align=PP_ALIGN.CENTER)
    s = new("Conclusion"); checks(s, .7, 1.8, 11.9, 3.8, CON, 30)
    text(s, .7, 5.4, 11.9, 1.8, ["Self-grading error: 0.13 (always guessing the average: 0.25)",
        "Self-grading network was only slightly better than doubt alone (0.895 vs 0.893)", "Research prototype; the expert’s corrections are simulated"], 20, mark=DOT)
    s = new("Future direction"); text(s, .8, 2.2, 11.8, 4.5, FUT, 34, mark=("➜", BLUE))
    s = new("Acknowledgments"); text(s, 1, 2.6, 11.3, 3, [ACK], 30, align=PP_ALIGN.CENTER)
    p.save(path)

poster(str(OUT/"SaltCheck_Poster_final.pptx")); deck(str(OUT/"SaltCheck_Presentation_final.pptx")); print("built")
