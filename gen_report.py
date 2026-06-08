"""Generate report_318280294.pdf (dev-only tool, NOT submitted).

Format spec (enforced, part of the grade): A4, single column, Arial 10, 1.15 line
spacing, 2.54 cm margins all sides, one blank line between paragraphs, fits on ONE page.
2.54 cm == 72 pt exactly; 1.15 spacing at 10 pt -> 11.5 pt leading.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle

AUTHOR_NAME = "Alon Gilad"   # set to the exact name before the final render
SID = "318280294"
OUT = f"report_{SID}.pdf"

pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold")

FONT, SIZE, LEADING = "Arial", 10, 11.5

body = ParagraphStyle("body", fontName=FONT, fontSize=SIZE, leading=LEADING,
                      spaceBefore=0, spaceAfter=LEADING, alignment=TA_LEFT)
title = ParagraphStyle("title", fontName="Arial-Bold", fontSize=12, leading=14,
                       spaceAfter=2, alignment=TA_LEFT)
author = ParagraphStyle("author", fontName=FONT, fontSize=10, leading=LEADING,
                        spaceAfter=LEADING, alignment=TA_LEFT)

P = [
    Paragraph("MEMM Part-of-Speech Tagger &mdash; HW1 Report", title),
    Paragraph(f"{AUTHOR_NAME} &middot; ID {SID}", author),

    Paragraph(
        "<b>Models and features.</b> We train two Maximum-Entropy Markov Models with L-BFGS and "
        "decode each with a second-order (tag-pair state) Viterbi (beam 200, verified <i>lossless</i> "
        "against a full no-beam search on 150 Model&nbsp;1 test sentences, 3,627 tokens). Features "
        "follow Ratnaparkhi (1996): f100 word/tag; f101/f102 prefixes/suffixes "
        "(length &le;4, rare words only); f103&ndash;f105 tag tri/bi/unigram; f106/f107 previous/next "
        "word with the current tag. We add five orthographic <i>signature</i> features (contains-digit, "
        "all-digits, initial-capital, all-caps, internal-hyphen) &mdash; a partial version of the "
        "composite word-signature classes used for unknown words by later taggers (Toutanova et&nbsp;"
        "al., 2003). A single hyperparameter &mdash; the minimum occurrence threshold for keeping a "
        "feature &mdash; controls model size.", body),

    Paragraph(
        "<b>Configuration.</b> Model&nbsp;1 trains on train1 (5,000 sentences) at threshold 10 &rarr; "
        "<b>9,045 features</b> (cap 10,000); Model&nbsp;2 on train2 (250 sentences) at threshold 15 "
        "&rarr; <b>488 features</b> (cap 500), with the seen-tag restriction enabled at decode. L2 "
        "regularization &lambda;=1.0 in both.", body),

    Paragraph(
        "<b>Model&nbsp;2 performance estimate.</b> With no held-out test2 set, the only honest signal "
        "is 5-fold cross-validation on train2. The folds gave [91.9, 93.5, 91.6, 94.2, 93.0]%, mean "
        "92.84% with fold standard deviation &asymp;1.0pp (95% CI on the mean &asymp;&plusmn;0.95pp). "
        "We therefore estimate <b>~92.9% &plusmn; ~1pp</b>, nudged slightly upward because the "
        "submitted model trains on all 250 sentences rather than the 200 per fold (the threshold "
        "learning curve implies a sub-1pp gain) &mdash; in short, roughly 93%. We report the band "
        "rather than a false-precision point because the fold-to-fold variance (~1pp) dominates and "
        "dwarfs the train-size adjustment.", body),

    Paragraph(
        "<b>Two regimes, one lesson.</b> Model&nbsp;1's constraint is <i>what the model lacks</i>; "
        "Model&nbsp;2's is <i>what it can afford</i> in 500 features. One theme held throughout: error "
        "analysis reliably identifies <i>what</i> fails, but guesses about <i>which</i> fix helps are "
        "wrong until measured. (1) Two predicted-helpful features nulled out &mdash; splitting "
        "sentence-initial caps, and an auxiliary+&lsquo;-ed&rsquo; cue &mdash; their signal was already "
        "in existing templates (f103/f104 encode sentence-initial position via the padding tags; f106 "
        "lexicalizes common auxiliaries). (2) A genuinely new-information feature &mdash; an "
        "<i>internal</i> hyphen, invisible to the edge-only affix features &mdash; did help (a small, "
        "coherent gain toward JJ) and was kept. (3) The seen-tag restriction, predicted to <i>hurt</i> "
        "sparse data, helped ~10pp at every threshold. (4) f100, predicted redundant given the "
        "restriction, cost ~1pp when dropped.", body),

    Paragraph(
        "<b>Model&nbsp;1 ceiling and label bias.</b> 64% of Model&nbsp;1's test errors fire 7+ active "
        "features, so the residual mistakes are discrimination failures, not coverage gaps. They are "
        "non-local &mdash; main verb vs. participle in a reduced relative, noun vs. adjective on "
        "ambiguous compounds &mdash; consistent with the label-bias limitation of locally-normalized "
        "models (Lafferty et&nbsp;al., 2001); a globally-normalized CRF would mitigate them. A "
        "next-<i>tag</i> feature would require bidirectional decoding (a different model class), so "
        "its absence is structural, not an omission. Final Model&nbsp;1: test1 = 95.65% overall "
        "(known 96.5%, OOV 86.9%).", body),

    Paragraph(
        "<b>Parameters.</b> The threshold is the decisive knob (lower keeps more features and scores "
        "better, up to the cap). &lambda; was swept on Model&nbsp;2 and proved flat (&lt;0.1pp across "
        "{0.5, 1, 2}): with 488 features the seen-tag restriction and the threshold already cap "
        "capacity, so the model is feature-starved rather than over-parameterized, leaving little for "
        "L2 to do; Model&nbsp;1's &lambda;=1.0 is inherited from that sweep, not independently tuned. "
        "The beam (200) was chosen for safety and verified lossless; the rare-word gate (count &le;5) "
        "is Ratnaparkhi's default, left un-swept &mdash; on 250 sentences nearly every word falls "
        "under it.", body),

    Paragraph(
        "<b>Key improvements.</b> Model&nbsp;1: the internal-hyphen feature (new information, not "
        "redundant). Model&nbsp;2: the seen-tag restriction &mdash; the classic <i>tag-dictionary</i> "
        "technique (Ratnaparkhi, 1996), normally presented as a decode speed-up &mdash; is the "
        "decisive lever; our contribution is <i>why</i> it helps disproportionately under scarcity. "
        "It supplies per-word lexical memory <i>outside</i> the 500-feature budget, restoring for free "
        "the lexical knowledge a high threshold strips from f100 (+~10pp). Training is deterministic "
        "(seeded init, sorted tag order): the committed weights regenerate the competition files "
        "byte-identically, verified cross-machine. Natural next step: full word-signature classes for "
        "the 96.5/86.9 known-vs-OOV gap.", body),
]


def build():
    doc = SimpleDocTemplate(OUT, pagesize=A4,
                            leftMargin=2.54 * cm, rightMargin=2.54 * cm,
                            topMargin=2.54 * cm, bottomMargin=2.54 * cm,
                            title=f"HW1 Report {SID}")
    doc.build(P)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
