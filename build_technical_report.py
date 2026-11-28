#!/usr/bin/env python3
"""Build the five-page BASS reproduction technical report."""

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "docs" / "TECHNICAL_REPORT.pdf"
MAGENTA = colors.HexColor("#DB006D")
BLUE = colors.HexColor("#4C78A8")
ORANGE = colors.HexColor("#F58518")
GREEN = colors.HexColor("#54A24B")
INK = colors.HexColor("#202124")
LIGHT = colors.HexColor("#F3F4F6")


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=21, leading=24, textColor=INK, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="ReportSubtitle", parent=styles["Normal"], fontName="Helvetica",
    fontSize=9.5, leading=12, textColor=colors.HexColor("#555555"), spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=14, leading=16, textColor=MAGENTA, spaceBefore=2, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Subsection", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=10.5, leading=12, textColor=INK, spaceBefore=3, spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="BodySmall", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=8.15, leading=10.25, textColor=INK, spaceAfter=4.2,
))
styles.add(ParagraphStyle(
    name="Abstract", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=8.35, leading=10.6, textColor=INK, backColor=LIGHT,
    borderColor=colors.HexColor("#D7DCE2"), borderWidth=0.5, borderPadding=7,
    spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="Caption", parent=styles["Normal"], fontName="Helvetica-Oblique",
    fontSize=7, leading=8.5, textColor=colors.HexColor("#555555"),
    alignment=TA_CENTER, spaceBefore=2, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="TableText", parent=styles["Normal"], fontName="Helvetica",
    fontSize=7.1, leading=8.4, textColor=INK,
))
styles.add(ParagraphStyle(
    name="TableHead", parent=styles["TableText"], fontName="Helvetica-Bold",
    textColor=colors.white, alignment=TA_CENTER,
))


def p(text: str, style: str = "BodySmall") -> Paragraph:
    return Paragraph(text, styles[style])


def figure(path: str, max_width: float, max_height: float, caption: str):
    image_path = ROOT / path
    with PILImage.open(image_path) as im:
        width, height = im.size
    scale = min(max_width / width, max_height / height)
    return [
        Image(str(image_path), width=width * scale, height=height * scale),
        p(caption, "Caption"),
    ]


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9D9D9"))
    canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(18 * mm, 8.5 * mm, "BASS reproduction — technical report")
    canvas.drawRightString(A4[0] - 18 * mm, 8.5 * mm, f"{doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(
    str(OUTPUT), pagesize=A4,
    leftMargin=17 * mm, rightMargin=17 * mm,
    topMargin=14 * mm, bottomMargin=17 * mm,
    title="BASS Reproduction: Batched Assisted Speculative Decoding in Hugging Face Transformers",
    author="BASS Reproduction Project",
    subject="Implementation and evaluation of BASS-PAD, BASS-SPLIT, and adaptive drafting",
)

story = []

# Page 1 — stack and upstream flow.
story += [
    p("BASS Reproduction: Batched Assisted Speculative Decoding in Hugging Face Transformers", "ReportTitle"),
    p("Technical report · November 2026", "ReportSubtitle"),
    p("<b>Abstract.</b> This project reproduces the core batching mechanisms of <i>BASS: Batched Attention-optimized Speculative Sampling</i> inside Hugging Face Transformers. BASS-PAD lets each request accept and commit a different speculative prefix, then repacks tokens and key/value (KV) state into a rectangular batch. BASS-SPLIT reuses PAD control and cache management but replaces padded scaled dot-product attention (SDPA) with compact per-request calls on CUDA streams. The implementation keeps the upstream assisted-decoding sequence and model infrastructure. Controlled tests validate rejection, EOS, cache synchronization, causal offsets, invalid-tail isolation and row permutation. On one Tesla T4, PAD reaches 1.080× target-only AR throughput at batch size four on similar inputs and 1.049× on mixed lengths; SPLIT is correct but slower because Python row compaction and multiple launches dominate the padding saved.", "Abstract"),
    p("1. System and upstream execution flow", "Section"),
]

stack_data = [
    [p("Component", "TableHead"), p("Configuration", "TableHead")],
    [p("Target / tokenizer", "TableText"), p("Qwen2.5-1.5B-Instruct · revision <font name='Courier'>989aa798…aa306</font>", "TableText")],
    [p("Assistant", "TableText"), p("Qwen2.5-0.5B-Instruct · revision <font name='Courier'>7ae55760…9a775</font>", "TableText")],
    [p("Runtime", "TableText"), p("Tesla T4 · PyTorch 2.11.0+cu130 · Transformers 5.20.2 · BF16 · SDPA", "TableText")],
    [p("Generation", "TableText"), p("Greedy · static batches · seed 1234 · γ=4 unless adaptive · 128-token limit", "TableText")],
]
stack = Table(stack_data, colWidths=[38 * mm, 132 * mm], repeatRows=1)
stack.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), MAGENTA),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9CDD3")),
    ("BACKGROUND", (0, 1), (-1, -1), colors.white),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
story += [
    stack,
    Spacer(1, 4),
    p("<b>Preserved upstream path.</b> <font name='Courier'>GenerationMixin.generate()</font> validates the request, prepares model inputs and cache state, selects assisted decoding, and creates an <font name='Courier'>AssistedCandidateGenerator</font>. Every speculative round retains the same sequence: assistant candidates → target input preparation → target verification → consecutive-match acceptance → commit correction/bonus token → crop rejected cache entries → update state and stop. The upstream scalar match and cache lengths cannot express ragged batches, so the reproduction vectorizes only the state and operations required for per-request advancement."),
]
story += figure("docs/report_assets/pad_execution_flow.png", 176 * mm, 72 * mm,
                "Figure 1. PAD preserves the assisted-decoding loop. Gray: unchanged HF; blue: HF operations generalized per request; green: PAD additions.")
story.append(PageBreak())

# Page 2 — PAD.
story += [
    p("2. BASS-PAD implementation", "Section"),
    p("<b>Per-request state and acceptance.</b> PAD initializes <font name='Courier'>unfinished_sequences[B]</font>, <font name='Courier'>generated_counts[B]</font>, valid lengths and <font name='Courier'>n_matches[B]</font>. A round keeps one common physical draft width, bounded by the largest remaining budget among active rows. Target verification still produces γ+1 logits, but consecutive matches are counted independently. Row <i>i</i> commits its matching drafts plus exactly one target-selected correction after rejection or bonus after full acceptance; EOS and its remaining token budget clip that block."),
    p("<b>Stable token packing.</b> Appending different valid counts leaves right-side holes. <font name='Courier'>_pad_pack_ids()</font> keeps valid token order and moves all invalid slots to the left. The rectangular <font name='Courier'>input_ids[B,W]</font> is paired with a packed attention mask; position IDs are recomputed from cumulative valid tokens, not physical columns. Finished rows stay in the static batch but are masked and cannot advance."),
    p("<b>Target and assistant caches.</b> Target verification temporarily caches every candidate position, including rejected drafts. <font name='Courier'>_pad_pack_dynamic_cache()</font> applies each row's committed-validity mask to every layer's K/V tensors and packs the survivors. The assistant cache is synchronized separately: rejected draft entries and the uncached accepted tail are handled so the next assistant call replays the required accepted tail plus correction/bonus token. A fresh-prefill fallback is available when synchronization cannot be guaranteed."),
    p("<b>Generation state and stopping.</b> PAD replaces HF's temporary uniform mask with the packed mask, updates model kwargs, increments each generated count by its valid committed count, and clears <font name='Courier'>unfinished_sequences[i]</font> only when request <i>i</i> commits EOS or reaches 128 generated tokens. Physical tensor width is never used as a logical stopping count."),
]
story += figure("docs/report_assets/pad_commit_pack.png", 172 * mm, 112 * mm,
                "Figure 2. Four rows commit different token counts. Stable packing moves invalid slots left without changing any request's token order.")
story.append(PageBreak())

# Page 3 — SPLIT and adaptive drafting.
story += [
    p("3. BASS-SPLIT and adaptive drafting", "Section"),
    p("<b>SPLIT changes attention, not decoding.</b> <font name='Courier'>_split_assisted_decoding()</font> registers a Qwen attention implementation and delegates the entire generation loop to PAD. Per-request acceptance, token packing, cache rollback, assistant synchronization, masks, positions and stopping are shared. Q, K and V projections remain batched. For each row, SPLIT selects mask-visible K/V columns, expands grouped-query heads and launches SDPA on a row-specific CUDA stream. After joining streams, outputs are concatenated back into <font name='Courier'>[B,Hq,Q,D]</font>; output projection and feed-forward layers remain batched."),
]
story += figure("docs/report_assets/split_attention_data_transformation.png", 174 * mm, 86 * mm,
                "Figure 3. SPLIT compacts row K/V, launches one SDPA per request, restores a rectangular output, and resumes the ordinary batched transformer forward.")
story += [
    p("<b>Adaptive draft length.</b> The policy update is placed after acceptance and before the next candidate call. A new batch starts at γ=4 and state <i>s</i>=0. Only accepted draft tokens contribute to the update; correction and bonus tokens do not. Full acceptance by at least one active request increases γ by two up to eight and resets <i>s</i>. Otherwise the bounded decrease rule lowers γ without going below the best observed acceptance or one. The update changes only the next candidate budget; current tokens, caches, masks and positions are unchanged."),
]
story += figure("docs/report_assets/adaptive_draft_algorithm.png", 112 * mm, 66 * mm,
                "Figure 4. Batch-level adaptive draft length derived from per-request accepted-draft counts.")
story.append(PageBreak())

# Page 4 — protocol, correctness, main throughput.
story += [
    p("4. Experimental method and correctness", "Section"),
    p("<b>Protocol.</b> Eighty CNN/DailyMail source records are frozen once: 16 development and 64 test records. Every record stores complete chat-template token IDs for two workloads: similar lengths around 512 tokens and mixed lengths cycling through about 128, 256, 640 and 1024 tokens. The main experiment evaluates AR, PAD and SPLIT at batch sizes 1/4/8 for both workloads (18 configurations), with one warmup and three timed repetitions over all 64 test records. Timing begins before target prefill with fresh caches and ends after synchronized batch completion."),
    p("<b>Controlled correctness.</b> Tests force first/middle rejection, full acceptance, accepted-draft/correction/bonus EOS, output limits, full-acceptance catch-up, assistant-cache values and fresh-prefill fallback. Additional oracles cover unequal K/V lengths, single-query drafting, multi-query verification, lower-right causal offsets, poisoned invalid tails, row permutation and mixed outcomes within one batch."),
    p("<b>First-mismatch evidence.</b> Across 32 natural prompts, 47 first mismatches were analyzed (25 PAD, 22 SPLIT). Every case had the same committed prefix and valid token, mask, position, cache-length and causal-offset geometry. All 28 target attention layers were compared at the disputed query with a per-row float64 reference; maximum relative L2 error was 0.002304. All decisions were BF16 near ties: 42 logit gaps were 0.125 and five were 0.25—one or two BF16 ULPs. Fresh full-prefix replay selected AR in 27 cases, the speculative token in 19 and a third tied candidate in one. With all structural oracles passing, these are classified as finite-precision execution-shape argmax changes rather than a demonstrated state-management defect."),
    p("5. Main end-to-end performance", "Section"),
]
main_table_data = [
    [p("Workload", "TableHead"), p("BS", "TableHead"), p("AR", "TableHead"), p("PAD (×AR)", "TableHead"), p("SPLIT (×AR)", "TableHead")],
    [p("Similar", "TableText"), p("1", "TableText"), p("24.091", "TableText"), p("13.032 (0.541×)", "TableText"), p("11.823 (0.491×)", "TableText")],
    [p("Similar", "TableText"), p("4", "TableText"), p("26.501", "TableText"), p("28.615 (1.080×)", "TableText"), p("16.483 (0.622×)", "TableText")],
    [p("Similar", "TableText"), p("8", "TableText"), p("40.750", "TableText"), p("38.819 (0.953×)", "TableText"), p("18.753 (0.460×)", "TableText")],
    [p("Mixed", "TableText"), p("1", "TableText"), p("23.524", "TableText"), p("12.581 (0.535×)", "TableText"), p("11.476 (0.488×)", "TableText")],
    [p("Mixed", "TableText"), p("4", "TableText"), p("18.181", "TableText"), p("19.073 (1.049×)", "TableText"), p("12.781 (0.703×)", "TableText")],
    [p("Mixed", "TableText"), p("8", "TableText"), p("23.688", "TableText"), p("22.512 (0.950×)", "TableText"), p("14.094 (0.595×)", "TableText")],
]
main_table = Table(main_table_data, colWidths=[27 * mm, 14 * mm, 27 * mm, 50 * mm, 50 * mm], repeatRows=1)
main_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), MAGENTA),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9CDD3")),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
]))
story += [main_table, Spacer(1, 4)]
story += figure("results/figures/bass_main_throughput.png", 174 * mm, 63 * mm,
                "Figure 5. Median committed output throughput; error bars show the range across three repetitions.")
story.append(PageBreak())

# Page 5 — bottleneck, adaptive result, conclusion.
story += [
    p("6. Bottleneck analysis and conclusions", "Section"),
    p("<b>Speculation does reduce target steps.</b> In focused batch-eight traces, PAD/SPLIT reduce logical target steps from 128 to 41–43 and produce about 3.0–3.12 tokens per logical target step. Draft acceptance is 52–57%. The performance limit is therefore not an absence of accepted drafts: every speculative round also pays assistant generation, wider verification and cache/mask packing."),
    p("<b>SPLIT dispatch dominates.</b> SPLIT adds Python indexing, one attention launch per row, stream submission/join and concatenation. At batch eight and Q=1, PAD attention takes 974 μs on uniform K/V and 1876 μs on mixed K/V; SPLIT takes 5986 and 5991 μs. Q=5 is similar. SPLIT exactly matches the per-row attention oracle, while PAD's largest microbenchmark relative L2 difference is about 9.2×10⁻⁵; PAD is faster because it uses one fused batched SDPA call."),
]
phase_table_data = [
    [p("Method", "TableHead"), p("Workload", "TableHead"), p("Total", "TableHead"), p("Prefill incl.", "TableHead"), p("Draft", "TableHead"), p("Verify", "TableHead"), p("Accept/sync", "TableHead"), p("Cache+ctrl", "TableHead")],
    [p("PAD", "TableText"), p("Similar", "TableText"), p("9.32 s", "TableText"), p("39.4%", "TableText"), p("18.2%", "TableText"), p("5.3%", "TableText"), p("33.7%", "TableText"), p("3.3%", "TableText")],
    [p("SPLIT", "TableText"), p("Similar", "TableText"), p("21.71 s", "TableText"), p("20.6%", "TableText"), p("47.3%", "TableText"), p("16.3%", "TableText"), p("14.2%", "TableText"), p("1.6%", "TableText")],
    [p("PAD", "TableText"), p("Mixed", "TableText"), p("17.50 s", "TableText"), p("46.5%", "TableText"), p("9.2%", "TableText"), p("2.5%", "TableText"), p("38.5%", "TableText"), p("3.3%", "TableText")],
    [p("SPLIT", "TableText"), p("Mixed", "TableText"), p("26.51 s", "TableText"), p("57.3%", "TableText"), p("28.7%", "TableText"), p("11.5%", "TableText"), p("1.7%", "TableText"), p("0.8%", "TableText")],
]
phase_table = Table(phase_table_data, colWidths=[19 * mm, 22 * mm, 18 * mm, 28 * mm, 20 * mm, 20 * mm, 27 * mm, 25 * mm], repeatRows=1)
phase_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), MAGENTA),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9CDD3")),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ALIGN", (2, 1), (-1, -1), "CENTER"),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story += [phase_table, p("Table 2. Host-side BS8 phase attribution. First-round assistant/target forwards are prefill-inclusive; CUDA synchronization may move queued GPU work into acceptance.", "Caption")]
story += figure("results/figures/bass_attention_microbenchmark.png", 166 * mm, 88 * mm,
                "Figure 6. PAD/SPLIT attention latency and relative error for batch sizes four/eight, Q=1/5 and uniform/mixed K/V lengths.")
story += [
    p("<b>Adaptive result.</b> The development sweep selects fixed γ=1 for similar inputs and γ=2 for mixed inputs. On held-out test data, those fixed policies reach 37.23 and 21.56 tokens/s. Algorithm 1 reaches 28.25 and 18.13 tokens/s (0.759× and 0.841×), so the mechanism is functional but not optimal for this model pair and T4 regime."),
    p("<b>Conclusion.</b> PAD and SPLIT are implemented as surgical extensions of Hugging Face assisted decoding. PAD demonstrates independent advancement, packed target/assistant caches, logical positions and per-request stopping, with a narrow throughput win at batch size four. SPLIT demonstrates correct per-sequence attention semantics but loses to dispatch overhead. The most direct next step is a fused ragged attention kernel that removes Python row slicing and per-row launches, followed by joint retuning of the adaptive draft policy. This reproduction shows that fewer decoder steps are necessary but not sufficient: per-round systems cost determines whether speculation becomes an end-to-end speedup."),
    Spacer(1, 2),
    p("<b>References.</b> [1] Qian et al., <i>BASS: Batched Attention-optimized Speculative Sampling</i>, 2024. [2] Hugging Face Transformers 5.20.2 generation and candidate-generator source. [3] Qwen2.5 model repositories at the pinned revisions. [4] CNN/DailyMail 3.0.0.", "Caption"),
]

doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(OUTPUT)
