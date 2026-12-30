"""Result 5: generate images from COCO captions, and edit COCO photos to match a changed caption.

Usage:
    python scripts/generate.py images flux            # -> data/generated/flux/<COCO test index>.jpg
    python scripts/generate.py images qwen
    python scripts/generate.py edits flux             # -> data/edited/flux/<index>.jpg (+ the 512 px input, data/edited/source/)
    python scripts/generate.py edits qwen --size 448  # Qwen at 512 px does not fit in 8 GB while editing
    python scripts/generate.py images flux --only 1003   # remake one image, e.g. to check it comes out the same
    python scripts/generate.py images flux --scale 1000  # the 1,000 sample; finished images are kept

Prompts and edits: data/samples/{generation,edits}.json from scripts/sample_prompts.py.
Both models and their text encoders are loaded in 4-bit (bitsandbytes NF4) so they fit in 8 GB, and moved to the GPU
one part at a time. One fixed seed per image: its COCO test index. Finished images are skipped, so a run can be
stopped and resumed. An edit's input is the photo centre-cropped to a square, so the edited photo lines up with it.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Qwen's edits need nearly all 8 GB; without this, fragmentation alone makes them run out of memory
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.data.coco import PhotoReader  # noqa: E402

GENERATORS = {  # name -> (Hugging Face repo, pipeline class, sampling settings)
    "flux": ("black-forest-labs/FLUX.2-klein-4B", "Flux2KleinPipeline", dict(num_inference_steps=4, guidance_scale=1.0)),
    "qwen": ("Qwen/Qwen-Image-2.1-Turbo", "QwenImage21Pipeline", dict()),  # its 8-step schedule is saved with it
}
SAMPLES, GENERATED, EDITED = ROOT / "data/samples", ROOT / "data/generated", ROOT / "data/edited"


def load_pipeline(name: str):
    """4-bit transformer and text encoder, each loaded on its own and parked in CPU memory:
    for Qwen-Image both together (about 9 GB in 4-bit) do not fit on an 8 GB card."""
    import diffusers
    import huggingface_hub
    import transformers
    repo, pipeline_class, _ = GENERATORS[name]
    index = json.loads(Path(huggingface_hub.hf_hub_download(repo, "model_index.json")).read_text())
    nf4 = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    parts = {}
    for part, quantization in [("transformer", diffusers.BitsAndBytesConfig(**nf4)),
                               ("text_encoder", transformers.BitsAndBytesConfig(**nf4))]:
        library, part_class = index[part]
        parts[part] = getattr(diffusers if library == "diffusers" else transformers, part_class).from_pretrained(
            repo, subfolder=part, quantization_config=quantization, torch_dtype=torch.bfloat16).to("cpu")
        torch.cuda.empty_cache()
    if name == "qwen":  # the pipeline reads only hidden states; next-word scores over 151k words would not fit
        parts["text_encoder"].lm_head = torch.nn.Identity()
    pipe = getattr(diffusers, pipeline_class).from_pretrained(repo, torch_dtype=torch.bfloat16, **parts)
    pipe.enable_model_cpu_offload()  # one part on the GPU at a time
    if name == "qwen":
        # editing encodes the photo right after the prompt, and the offload order (text encoder -> transformer -> vae)
        # would still hold the text encoder on the GPU then; move it off first
        encode = pipe.vae.encode

        def vae_encode(*args, **kwargs):
            pipe.text_encoder.to("cpu")
            torch.cuda.empty_cache()
            return encode(*args, **kwargs)
        pipe.vae.encode = vae_encode
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["images", "edits"])
    parser.add_argument("generator", choices=GENERATORS)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--only", type=int, nargs="*", help="COCO test indices to (re)make, into <out>/check/")
    parser.add_argument("--scale", type=int, choices=[250, 1000], default=250, help="which sample (scripts/sample_prompts.py)")
    args = parser.parse_args()

    suffix = "" if args.scale == 250 else f"_{args.scale}"  # the 1,000 sample starts with the 250 one: those are skipped
    items = json.loads((SAMPLES / f"{'generation' if args.task == 'images' else 'edits'}{suffix}.json").read_text())["items"]
    out = (GENERATED if args.task == "images" else EDITED) / args.generator
    if args.only:
        items, out = [x for x in items if x["coco_test_index"] in args.only], out / "check"
    out.mkdir(parents=True, exist_ok=True)
    todo = [x for x in items if not (out / f"{x['coco_test_index']}.jpg").exists()]
    print(f"{args.generator} {args.task}: {len(todo)} to make", flush=True)
    pipe, read = load_pipeline(args.generator), PhotoReader()
    for k, x in enumerate(todo):
        i = x["coco_test_index"]
        settings = dict(height=args.size, width=args.size, generator=torch.Generator("cpu").manual_seed(i),
                        **GENERATORS[args.generator][2])
        if args.task == "images":
            image = pipe(prompt=x["prompt"], **settings).images[0]
        else:
            source = ImageOps.fit(read(x["file"]), (args.size, args.size), Image.LANCZOS)
            if not args.only:  # the exact input, for judging
                source_dir = EDITED / ("source" if args.size == 512 else f"source_{args.size}")
                source_dir.mkdir(exist_ok=True)
                source.save(source_dir / f"{i}.jpg", quality=92)
            image = pipe(prompt=x["instruction"], image=source, **settings).images[0]
        image.convert("RGB").save(out / f"{i}.tmp.jpg", quality=92)
        (out / f"{i}.tmp.jpg").rename(out / f"{i}.jpg")  # a file on disk is always complete, even after a stop
        if k % 25 == 0:
            print(f"{k + 1}/{len(todo)}  {x.get('prompt') or x['new_caption']}", flush=True)


if __name__ == "__main__":
    main()
