"""Gradio demo: receipt text to JSON with the 4-bit GGUF build, on CPU.

Run:  pip install gradio llama-cpp-python huggingface_hub
      python demo/app.py
Optional example receipts: python src/publish_model_cards.py --dry-run --examples path/to/cord_test_gold.jsonl
"""
import json, os, re, time
import gradio as gr
from llama_cpp import Llama

REPO = "chandranarvind/qwen3-1.7b-receipt-extractor-GGUF"
llm = Llama.from_pretrained(repo_id=REPO, filename="*Q4_K_M.gguf", n_ctx=4096, n_threads=2, verbose=False)

PROMPT = ('Extract the receipt below into JSON with exactly these keys:\n'
          '{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}\n'
          "Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.\n\n"
          'Receipt:\n{text}')
# Exactly the format tok.apply_chat_template(..., enable_thinking=False) produced in training
TEMPLATE = '<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
EXAMPLES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples.json")
EXAMPLES = json.load(open(EXAMPLES_PATH)) if os.path.exists(EXAMPLES_PATH) else []


def extract(text):
    if not text.strip():
        return {}, "Paste a receipt first."
    t0 = time.time()
    out = llm(TEMPLATE.replace('{p}', PROMPT.replace('{text}', text)), max_tokens=512, temperature=0, stop=['<|im_end|>'])
    reply, sec = out['choices'][0]['text'], time.time() - t0
    m = re.search(r'\{.*\}', reply, re.S)
    try:
        data = json.loads(m.group(0))
    except Exception:
        return {'raw_output': reply}, f'Model did not return valid JSON ({sec:.1f}s).'
    note = f'{sec:.1f}s on CPU (2 threads)'
    s, tx, tot = data.get('subtotal'), data.get('tax'), data.get('total')
    if all(isinstance(v, (int, float)) for v in (s, tx, tot)):
        note += ' | check: subtotal + tax = total' if abs(s + tx - tot) < 1 else ' | note: subtotal + tax != total (service charge or discount?)'
    return data, note


with gr.Blocks(title='Receipt extractor (Qwen3-1.7B fine-tune)') as demo:
    gr.Markdown('# Receipt text to JSON\nA Qwen3-1.7B model fine-tuned on 800 receipts (CORD v2). On 100 held-out receipts the GPU adapter got the total right 97% of the time, '
                'vs 91% for prompted Claude Haiku; this 4-bit GGUF build scored 91% on the same set. '
                '[Model card](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor)')
    with gr.Row():
        inp = gr.Textbox(label='Receipt text (one line per row)', lines=16)
        with gr.Column():
            out = gr.JSON(label='Extracted JSON')
            info = gr.Markdown()
    gr.Button('Extract', variant='primary').click(extract, inp, [out, info])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inp)

demo.launch()
