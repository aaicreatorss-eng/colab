# app_enhanced.py - Compact Gallery + Prompt History Version
import os, random, time, json
import torch
import numpy as np
from PIL import Image
import re, uuid
from datetime import datetime
from nodes import NODE_CLASS_MAPPINGS

# Load ComfyUI nodes
UNETLoader = NODE_CLASS_MAPPINGS["UNETLoader"]()
CLIPLoader = NODE_CLASS_MAPPINGS["CLIPLoader"]()
VAELoader = NODE_CLASS_MAPPINGS["VAELoader"]()
CLIPTextEncode = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
KSampler = NODE_CLASS_MAPPINGS["KSampler"]()
VAEDecode = NODE_CLASS_MAPPINGS["VAEDecode"]()
EmptyLatentImage = NODE_CLASS_MAPPINGS["EmptyLatentImage"]()

print("Loading models...")
with torch.inference_mode():
    unet = UNETLoader.load_unet("z-image-turbo-fp8-e4m3fn.safetensors", "fp8_e4m3fn_fast")[0]
    clip = CLIPLoader.load_clip("qwen_3_4b.safetensors", type="lumina2")[0]
    vae = VAELoader.load_vae("ae.safetensors")[0]

# Setup directories
save_dir = "./results"
history_file = "./prompt_history.json"
os.makedirs(save_dir, exist_ok=True)

# Initialize history
if not os.path.exists(history_file):
    with open(history_file, 'w') as f:
        json.dump([], f)

def load_history():
    try:
        with open(history_file, 'r') as f:
            return json.load(f)
    except:
        return []

def save_history(history):
    with open(history_file, 'w') as f:
        json.dump(history[-50:], f)  # Keep last 50

def add_to_history(pos_prompt, neg_prompt, seed, cfg, steps):
    history = load_history()
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "positive": pos_prompt[:100] + "..." if len(pos_prompt) > 100 else pos_prompt,
        "negative": neg_prompt[:50] + "..." if len(neg_prompt) > 50 else neg_prompt,
        "full_positive": pos_prompt,
        "full_negative": neg_prompt,
        "seed": seed,
        "cfg": cfg,
        "steps": steps,
        "id": str(uuid.uuid4())[:8]
    }
    history.append(entry)
    save_history(history)
    return history

def get_save_path(prompt):
    safe_prompt = re.sub(r'[^a-zA-Z0-9_-]', '_', prompt)[:20]
    uid = uuid.uuid4().hex[:6]
    timestamp = datetime.now().strftime("%H%M%S")
    filename = f"{timestamp}_{safe_prompt}_{uid}.png"
    return os.path.join(save_dir, filename)

def get_recent_images(limit=8):
    """Get recent images for gallery"""
    files = [f for f in os.listdir(save_dir) if f.endswith('.png')]
    files.sort(key=lambda x: os.path.getmtime(os.path.join(save_dir, x)), reverse=True)
    return [os.path.join(save_dir, f) for f in files[:limit]]

@torch.inference_mode()
def generate(positive_prompt, negative_prompt, width, height, seed, steps, cfg, 
             sampler_name="euler", scheduler="simple", denoise=1.0, batch_size=1):
    
    if seed == 0:
        random.seed(int(time.time()))
        seed = random.randint(0, 18446744073709551615)

    positive = CLIPTextEncode.encode(clip, positive_prompt)[0]
    negative = CLIPTextEncode.encode(clip, negative_prompt)[0]
    latent_image = EmptyLatentImage.generate(width, height, batch_size=batch_size)[0]
    
    samples = KSampler.sample(unet, seed, steps, cfg, sampler_name, scheduler, 
                             positive, negative, latent_image, denoise=denoise)[0]
    decoded = VAEDecode.decode(vae, samples)[0].detach()
    
    # Save image
    save_path = get_save_path(positive_prompt)
    img_array = np.array(decoded * 255, dtype=np.uint8)[0]
    Image.fromarray(img_array).save(save_path)
    
    # Save to history
    history = add_to_history(positive_prompt, negative_prompt, seed, cfg, steps)
    
    return save_path, seed, history, get_recent_images()

# Gradio UI
import gradio as gr

DEFAULT_POSITIVE = "A beautiful woman with platinum blond hair, snowy white skin, red lips, wearing white and gold royal gown with intricate details, cinematic lighting, 8k resolution"
DEFAULT_NEGATIVE = "low quality, blurry, unnatural, bad lighting, pixelated, noise, oversharpen, soft focus"

ASPECT_RATIOS = {
    "1:1 Square (1024x1024)": (1024, 1024),
    "4:3 Landscape (1152x864)": (1152, 864),
    "3:4 Portrait (864x1152)": (864, 1152),
    "16:9 Widescreen (1280x720)": (1280, 720),
    "9:16 Mobile (720x1280)": (720, 1280),
    "21:9 Ultrawide (1344x576)": (1344, 576)
}

CUSTOM_CSS = """
.compact-gallery { max-height: 300px; overflow-y: auto; }
.prompt-history { font-size: 0.9em; max-height: 400px; overflow-y: auto; }
.history-item { padding: 8px; margin: 4px 0; background: #f5f5f5; border-radius: 4px; cursor: pointer; }
.history-item:hover { background: #e0e0e0; }
.seed-box { font-family: monospace; }
.main-image { border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
"""

def generate_wrapper(pos, neg, aspect, seed, steps, cfg, denoise):
    width, height = ASPECT_RATIOS[aspect]
    path, used_seed, history, gallery = generate(
        pos, neg, width, height, int(seed), int(steps), 
        float(cfg), denoise=float(denoise)
    )
    return path, used_seed, history, gallery, gallery[0] if gallery else None

def load_prompt_from_history(evt: gr.SelectData, history):
    """Load selected prompt from history"""
    if evt.index < len(history):
        entry = history[evt.index]
        return entry["full_positive"], entry["full_negative"], entry["seed"], entry["cfg"], entry["steps"]
    return DEFAULT_POSITIVE, DEFAULT_NEGATIVE, 0, 1.0, 9

def clear_history():
    save_history([])
    return []

with gr.Blocks(theme=gr.themes.Soft(), css=CUSTOM_CSS) as demo:
    gr.Markdown("# 🎨 Z-Image-Turbo Enhanced\nCompact gallery with prompt history & reuse")
    
    with gr.Row():
        # Left Panel - Controls
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### ✏️ Prompt")
                positive = gr.Textbox(DEFAULT_POSITIVE, label="Positive", lines=3, 
                                    placeholder="Describe what you want...")
                negative = gr.Textbox(DEFAULT_NEGATIVE, label="Negative", lines=2,
                                    placeholder="What to avoid...")
                
                with gr.Row():
                    aspect = gr.Dropdown(list(ASPECT_RATIOS.keys()), 
                                       value="1:1 Square (1024x1024)", label="Aspect")
                    seed = gr.Number(0, label="Seed", precision=0, 
                                   info="0 = random")
                
                with gr.Row():
                    steps = gr.Slider(4, 25, value=9, step=1, label="Steps")
                    cfg = gr.Slider(0.5, 4.0, value=1.0, step=0.1, label="CFG")
                
                with gr.Accordion("Advanced", open=False):
                    denoise = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Denoise")
                
                generate_btn = gr.Button("🚀 Generate", variant="primary", size="lg")
            
            # Prompt History Section
            with gr.Group():
                gr.Markdown("### 📚 Prompt History (Click to reuse)")
                history_list = gr.JSON(value=load_history(), visible=False)
                history_display = gr.Dataframe(
                    headers=["Time", "Preview", "Seed", "CFG"],
                    datatype=["str", "str", "number", "number"],
                    value=[[h["timestamp"], h["positive"][:50]+"...", h["seed"], h["cfg"]] 
                           for h in load_history()],
                    row_count=5,
                    col_count=(4, "fixed"),
                    label="Recent Generations",
                    interactive=True
                )
                clear_hist_btn = gr.Button("🗑️ Clear History", size="sm")
        
        # Right Panel - Output
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 🖼️ Output")
                output_img = gr.Image(label="Generated Image", height=400, 
                                    elem_classes="main-image")
                with gr.Row():
                    download_file = gr.File(label="Download")
                    seed_display = gr.Textbox(label="Seed Used", interactive=False, 
                                            elem_classes="seed-box")
            
            # Compact Gallery
            with gr.Group():
                gr.Markdown("### 🎞️ Recent Gallery (Click to expand)")
                gallery = gr.Gallery(
                    value=get_recent_images(),
                    columns=4,
                    rows=2,
                    height=200,
                    object_fit="cover",
                    allow_preview=True,
                    preview=True,
                    elem_classes="compact-gallery"
                )
    
    # Event Handlers
    generate_btn.click(
        fn=generate_wrapper,
        inputs=[positive, negative, aspect, seed, steps, cfg, denoise],
        outputs=[download_file, seed_display, history_list, gallery, output_img]
    ).then(
        fn=lambda h: [[i["timestamp"], i["positive"][:50]+"...", i["seed"], i["cfg"]] 
                     for i in h],
        inputs=history_list,
        outputs=history_display
    )
    
    # Load from history on select
    history_display.select(
        fn=load_prompt_from_history,
        inputs=history_list,
        outputs=[positive, negative, seed, cfg, steps]
    )
    
    clear_hist_btn.click(fn=clear_history, outputs=history_list).then(
        fn=lambda: [], outputs=history_display
    )

demo.launch(share=True, debug=True, server_name="0.0.0.0")
