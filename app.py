import gradio as gr
import numpy as np
import onnxruntime as ort

WINDOW = 128
B2I = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
THRESHOLD = 0.5  # set to your tuned best-F1 threshold from the notebook

sess = ort.InferenceSession('genome_slm.onnx')  # auto-loads genome_slm.onnx.data alongside

# Sample 128-base reference windows for the Examples panel.
SAMPLES = [
    ['GCTAAAGACAATTACATAACATACACGTCAGCACGAAACTTGTTGGCCCAGTGTGAATCGCTTAAGGGTTAAGTAAGTGTGATGCATACGCCTTTACTTGCTGTGTCCACCCCATCGGACTGGCATTT', 'T'],
    ['TTATTACACTCAGAAACAGAACTCGGGTAATTTTGACAGGTCACGCAGAGGCGCGCCCTCCTGAAGTGCGTGGACACTCGCTATGAATCTCTGATTTACCCACTCTGCCAAACTCCAGCGCGGTCAGT', 'A'],
    ['TCCATCACCCTAAGTAACCGAATAATGCGTTCGCTCTATTGACTACGACGCGCTCATTCCCTTGTCGGAGAGTTATGGAACAAGGACGCTGTCTGAGACTAGAAGACAGATAGTGCACACGACCGGCG', 'G'],
]


def encode(seq):
    return np.array([[B2I.get(b, 4) for b in seq.upper()]], dtype=np.int64)


def predict(ref_seq, alt_base):
    ref_seq = ref_seq.upper().strip()
    if len(ref_seq) != WINDOW:
        return {'⚠️ need exactly {} bases (you gave {})'.format(WINDOW, len(ref_seq)): 1.0}
    c = WINDOW // 2
    alt = list(ref_seq)
    alt[c] = (alt_base.upper().strip() or 'N')[0]
    logits = sess.run(None, {'ref': encode(ref_seq), 'alt': encode(''.join(alt))})[0][0]
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    return {'pathogenic': float(p[1]), 'benign': float(p[0])}


EXPLAINER = """
---
## 🧬 What is this?

This tool predicts whether a single **DNA point mutation** is likely **pathogenic** (disease-causing)
or **benign** (harmless), based on the surrounding genomic sequence. You give it a stretch of reference
DNA and the new base at the center; it scores the change.

## 🔎 Pathogenic vs. benign — what do they mean?

| Term | Meaning |
|------|---------|
| **Pathogenic** | The mutation disrupts how a gene works and is linked to disease. |
| **Benign** | The mutation is tolerated — normal natural variation, no disease link. |

> In real clinical genetics there's also a third bucket, *Variant of Uncertain Significance (VUS)*.
> This model was trained only on confidently-labeled Pathogenic/Benign variants.

## 💡 Why is this useful?

Sequencing a single human genome turns up **millions of variants**, the vast majority harmless.
Finding the handful that might actually cause disease is a huge bottleneck for clinicians and researchers.
Models like this help **triage** — flagging which variants deserve a closer, expert look first.

## ⚙️ How it works (under the hood)

- A small Transformer **encoder**, built **from scratch** — including a **hand-written CUDA attention kernel**
  (custom softmax forward + backward), not PyTorch's built-in attention.
- **Twin-tower design**: it encodes the *reference* window and the *mutated* window separately, then
  classifies on the **difference** between them — because pathogenicity is about what the mutation *changed*.
- Trained on **ClinVar** labels with reference context from **Ensembl**, and evaluated on a
  **gene-disjoint split** (test genes never seen in training) — ROC-AUC ≈ **0.73**.

## ⚠️ Important caveats

- This is a **research / educational demo — not a clinical tool.** Do not use it for medical decisions.
- Fixed **128 bp** window, **single-base** substitutions only.
- It returns **probabilities, not certainties**. At the 0.5 threshold it catches ~50% of pathogenic
  variants, so treat a moderate score as "worth a look," not "harmless."
"""

with gr.Blocks(title='Genome SLM — variant pathogenicity') as demo:
    gr.Markdown('# 🧬 Genome SLM — Variant Pathogenicity Predictor')
    gr.Markdown('Paste a **128-base** reference DNA window and the **alternate base** at the center '
                'position. The model predicts whether that point mutation is pathogenic or benign.')

    with gr.Row():
        with gr.Column(scale=3):
            ref_in = gr.Textbox(label='Reference window (exactly 128 bases: A / C / G / T / N)',
                                lines=3, placeholder='e.g. ACGTACGT...  (128 characters)')
        with gr.Column(scale=1):
            alt_in = gr.Textbox(label='Alternate base (center)', max_lines=1, placeholder='A / C / G / T')
            btn = gr.Button('Predict', variant='primary')

    out = gr.Label(num_top_classes=2, label='Prediction')

    gr.Markdown('### 📋 Try a sample (click a row to load it into the inputs)')
    gr.Examples(examples=SAMPLES, inputs=[ref_in, alt_in], label='Example variants')

    btn.click(predict, inputs=[ref_in, alt_in], outputs=out)
    ref_in.submit(predict, inputs=[ref_in, alt_in], outputs=out)

    gr.Markdown(EXPLAINER)

if __name__ == '__main__':
    demo.launch()
